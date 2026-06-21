import torch
import torch.nn as nn
import torch.nn.functional as F

class EfficientGATLayer(nn.Module):
    """
    Optimized GAT layer O(N) spatial attention over channels.
    Avoids building N x N x Feature intermediate matrices.
    """
    def __init__(self, in_features, out_features, num_heads=4,
                 attn_dropout=0.197, residual=True):
        super().__init__()
        self.H = num_heads
        self.d = out_features // num_heads
        self.out_dim  = out_features
        self.residual = residual
        self.W     = nn.Linear(in_features, self.out_dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(1, 1, self.H, self.d))
        self.a_dst = nn.Parameter(torch.empty(1, 1, self.H, self.d))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.leaky     = nn.LeakyReLU(0.2)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.bn        = nn.BatchNorm1d(self.out_dim)
        if residual:
            self.res_proj = (nn.Linear(in_features, self.out_dim, bias=False)
                             if in_features != self.out_dim else nn.Identity())

    def forward(self, x):
        B, N, _ = x.shape
        h     = self.W(x).view(B, N, self.H, self.d)
        e_src = (h * self.a_src).sum(dim=-1)           # (B, N, H)
        e_dst = (h * self.a_dst).sum(dim=-1)           # (B, N, H)
        e     = self.leaky(e_src.unsqueeze(2) + e_dst.unsqueeze(1))  # (B, N, N, H)
        alpha = self.attn_drop(F.softmax(e, dim=2))
        out   = torch.einsum('bnqh,bqhd->bnhd', alpha, h).reshape(B, N, self.out_dim)
        out   = self.bn(out.view(B * N, self.out_dim)).view(B, N, self.out_dim)
        out   = F.elu(out)
        if self.residual:
            out = out + self.res_proj(x)
        return out, alpha.permute(0, 3, 1, 2)


class MultiTaskHead(nn.Module):
    """Classification head for a single regression task (Valence/Arousal logits)."""
    def __init__(self, in_dim, dense_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, dense_dim),
            nn.LayerNorm(dense_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dense_dim, 1)
        )
    def forward(self, x):
        return self.net(x)


class OptimizedDeepGAT(nn.Module):
    """
    Complete Graph Attention Network for EEG emotion prediction.
    Features: Input projection -> Channel spatial embedding -> GAT x 3 -> Global Mean Pooling -> Multi-Task Head.
    """
    def __init__(self, n_ch=16, in_feats=10, d_model=96,
                 n_heads=4, attn_drop=0.197, head_dense=64, head_drop=0.377):
        super().__init__()
        self.input_proj = nn.Linear(in_feats, d_model)
        self.ch_embed   = nn.Parameter(torch.randn(1, n_ch, d_model) * 0.02)
        self.gat1 = EfficientGATLayer(d_model, d_model, n_heads, attn_drop)
        self.gat2 = EfficientGATLayer(d_model, d_model, n_heads, attn_drop)
        self.gat3 = EfficientGATLayer(d_model, d_model, n_heads, attn_drop)
        self.head_arousal = MultiTaskHead(d_model, head_dense, head_drop)
        self.head_valence = MultiTaskHead(d_model, head_dense, head_drop)

    def forward(self, x, return_attn=False):
        x = F.gelu(self.input_proj(x)) + self.ch_embed
        x, a1 = self.gat1(x)
        x, a2 = self.gat2(x)
        x, a3 = self.gat3(x)
        xp = x.mean(dim=1)
        out = torch.cat([self.head_arousal(xp), self.head_valence(xp)], dim=1)
        if return_attn:
            return out, [a1, a2, a3]
        return out
