import os
import sys
import pickle
import numpy as np
import scipy.signal as sig_proc
import torch
import torch.nn as nn
import threading
from sklearn.preprocessing import StandardScaler
from app.backend.model import OptimizedDeepGAT

# Cross-numpy-version pickle compatibility shims
if not hasattr(np, '_core'):
    try:
        sys.modules['numpy._core'] = np.core
        np._core = np.core
    except AttributeError:
        pass
elif not hasattr(np, 'core'):
    try:
        sys.modules['numpy.core'] = np._core
        np.core = np._core
    except AttributeError:
        pass

# Configuration Constants
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CH = 16
N_FEATS = 10  # 5 BP + 5 DE per channel
WINDOW_SIZE = 250  # 2 seconds at 125 Hz
BANDS = [(4, 8), (8, 12), (12, 16), (16, 25), (25, 45)]
_N_BANDS = len(BANDS)

# Precompute FFT Hann window variables for efficiency
_BAND_IDX = [
    (int(np.floor(lo * WINDOW_SIZE / 125.0)), int(np.floor(hi * WINDOW_SIZE / 125.0)))
    for lo, hi in BANDS
]
_HANN_WIN = sig_proc.get_window('hann', WINDOW_SIZE)
_HANN_ENERGY = float(np.sum(_HANN_WIN ** 2))

# Fixed (arousal, valence) output for each emotion class.
# Clearly separated from 0.5 so quadrant mapping is unambiguous.
_CLASS_OUTPUT = {
    0: (0.20, 0.80),  # calm:     low arousal, high valence
    1: (0.80, 0.80),  # happy:    high arousal, high valence
    2: (0.20, 0.20),  # sad:      low arousal,  low valence
    3: (0.80, 0.20),  # stressed: high arousal, low valence
}

# Global Engine State
_model = None
# Per-user active scalers, models, centroids, and CORAL alignment matrices: user_id -> object
_active_scalers = {}
_user_models = {}
_feature_centroids_dict = {}
_coral_transforms = {}
_source_cov = None  # Loaded from results_deepgat_optimized/source_cov.npy

# Thread lock to secure concurrent access to scaler, centroids, and model state
_state_lock = threading.Lock()

# Paths
SCALER_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "db", "scalers"))


def get_adapted_model_path(user_id):
    """Gets the path to the adapted model for a specific user ID."""
    return os.path.join(SCALER_DIR, f"user_{user_id}_model.pth")


def get_coral_path(user_id):
    """Gets the path to the CORAL alignment matrix file for a specific user ID."""
    return os.path.join(SCALER_DIR, f"user_{user_id}_coral.npy")


def init_engine(model_path):
    """Loads and warms up the OptimizedDeepGAT model."""
    global _model, _source_cov
    with _state_lock:
        if os.path.exists(model_path):
            _model = OptimizedDeepGAT(n_ch=N_CH, in_feats=N_FEATS).to(DEVICE)
            _model.load_state_dict(torch.load(model_path, map_location=DEVICE))
            _model.eval()
            print(f"  [Engine] Loaded DeepGAT model from: {model_path}")
            # Warm up forward pass
            with torch.no_grad():
                _model(torch.zeros(1, N_CH, N_FEATS, device=DEVICE))
            print("  [Engine] Model warmed up successfully.")
        else:
            _model = None
            print(f"  [Engine] [Warning] Model file not found at: {model_path}. Falling back to nearest-centroid classification.")

        # Load source covariance matrix
        cov_path = os.path.join(os.path.dirname(model_path), "source_cov.npy")
        if os.path.exists(cov_path):
            try:
                _source_cov = np.load(cov_path)
                print(f"  [Engine] Loaded source covariance matrix from {cov_path}")
            except Exception as e:
                print(f"  [Engine] [Warning] Failed to load source covariance matrix: {e}")
                _source_cov = None


def extract_features(window: np.ndarray) -> np.ndarray:
    """
    Extracts 10 features per channel (5 Band Power + 5 Differential Entropy)
    from a 250-sample sliding EEG window.
    """
    # 1. Band Power (BP)
    C_win = np.fft.rfft(window * _HANN_WIN[np.newaxis, :], axis=1)
    psd = (C_win.real ** 2 + C_win.imag ** 2) / (125.0 * _HANN_ENERGY)
    
    bp = np.empty((N_CH, _N_BANDS), dtype=np.float32)
    for i, (s, e) in enumerate(_BAND_IDX):
        bp[:, i] = np.log1p(psd[:, s:e].sum(axis=1))
        
    # 2. Differential Entropy (DE)
    C = np.fft.rfft(window, axis=1)
    nfft = C.shape[1]
    f_bands = np.zeros((N_CH, _N_BANDS, nfft), dtype=C.dtype)
    for i, (s, e) in enumerate(_BAND_IDX):
        f_bands[:, i, s:e] = C[:, s:e]
        
    de = np.empty((N_CH, _N_BANDS), dtype=np.float32)
    for i in range(_N_BANDS):
        band_t = np.fft.irfft(f_bands[:, i, :], n=WINDOW_SIZE, axis=1)
        var = band_t.var(axis=1) + 1e-10
        de[:, i] = (0.5 * np.log(2.0 * np.pi * np.e * var)).astype(np.float32)
        
    return np.concatenate([bp, de], axis=1).astype(np.float32)


def run_inference(window: np.ndarray, user_id=None):
    """Returns (arousal, valence) in [0,1]. Uses OptimizedDeepGAT model if available,
    otherwise falls back to nearest-centroid classification or (0.5, 0.5)."""
    feats = extract_features(window)
    
    with _state_lock:
        active_scaler = _active_scalers.get(user_id) if user_id is not None else None
        model = _user_models.get(user_id) if user_id is not None else None
        if model is None:
            model = _model
        feature_centroids = _feature_centroids_dict.get(user_id) if user_id is not None else None
        coral_transform = _coral_transforms.get(user_id) if user_id is not None else None

    if active_scaler is not None:
        feats = active_scaler.transform(feats)
        feats = np.clip(feats, -5.0, 5.0)
        if coral_transform is not None:
            fv = feats.reshape(-1)
            fv = fv @ coral_transform
            feats = fv.reshape(N_CH, N_FEATS)
            feats = np.clip(feats, -5.0, 5.0)

    if model is not None:
        # Format for PyTorch: (Batch=1, Channels=16, Features=10)
        feats_tensor = torch.tensor(feats, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad():
            logits = model(feats_tensor)
            arousal, valence = torch.sigmoid(logits[0]).cpu().numpy()
        return float(arousal), float(valence)

    if feature_centroids:
        fv = feats.reshape(-1).astype(np.float32)
        norm = np.linalg.norm(fv)
        if norm > 1e-8:
            fv = fv / norm
        best = max(feature_centroids,
                   key=lambda c: float(np.dot(fv, feature_centroids[c])))
        return _CLASS_OUTPUT[best]

    return (0.5, 0.5)


def get_scaler_path(user_id):
    """Gets the standard scaler path for a specific user ID."""
    return os.path.join(SCALER_DIR, f"user_{user_id}_scaler.pkl")


def load_user_scaler(user_id) -> bool:
    """Loads a user's fitted calibration scaler into the active state."""
    global _active_scalers
    scaler_path = get_scaler_path(user_id)
    if os.path.exists(scaler_path):
        try:
            with open(scaler_path, 'rb') as fh:
                scaler_loaded = pickle.load(fh)
            with _state_lock:
                _active_scalers[user_id] = scaler_loaded
            print(f"  [Engine] Loaded scaler for user {user_id} ({scaler_loaded.n_samples_seen_} calibration samples)")
            return True
        except Exception as e:
            print(f"  [Engine] [Warning] Error loading scaler: {e}")
            with _state_lock:
                _active_scalers.pop(user_id, None)
            return False
    else:
        print(f"  [Engine] No scaler found for user {user_id}.")
        with _state_lock:
            _active_scalers.pop(user_id, None)
        return False


def fit_and_save_scaler(user_id, calibration_features_list):
    """
    Fits a StandardScaler on collected calibration features and saves it.
    Sets this scaler as the active scaler.
    """
    global _active_scalers
    if not calibration_features_list:
        raise ValueError("Cannot fit scaler on empty calibration features.")
        
    # Stack all features (each of shape (N_CH, N_FEATS))
    all_feats = np.vstack([f.reshape(-1, N_FEATS) for f in calibration_features_list])
    
    scaler = StandardScaler()
    scaler.fit(all_feats)
    
    with _state_lock:
        _active_scalers[user_id] = scaler
    
    # Save to disk
    os.makedirs(SCALER_DIR, exist_ok=True)
    scaler_path = get_scaler_path(user_id)
    with open(scaler_path, 'wb') as fh:
        pickle.dump(scaler, fh)
        
    print(f"  [Engine] Scaler fitted on {len(all_feats)} samples and saved to {scaler_path}")
    return scaler_path


def clear_active_scaler(user_id=None):
    """Unloads the active scaler, adapted model, centroids, and CORAL matrix for a user or clears all if user_id is None."""
    global _active_scalers, _user_models, _feature_centroids_dict, _coral_transforms
    with _state_lock:
        if user_id is not None:
            _active_scalers.pop(user_id, None)
            _user_models.pop(user_id, None)
            _feature_centroids_dict.pop(user_id, None)
            _coral_transforms.pop(user_id, None)
        else:
            _active_scalers.clear()
            _user_models.clear()
            _feature_centroids_dict.clear()
            _coral_transforms.clear()


def get_coral_transform(C_source, C_target):
    """Computes CORAL whitening/coloring alignment matrix A = C_T^(-1/2) * C_S^(1/2)."""
    # 1. Compute C_target^(-1/2)
    evals_T, evecs_T = np.linalg.eigh(C_target)
    evals_T = np.maximum(evals_T, 1e-5)
    C_T_inv_sqrt = evecs_T @ np.diag(evals_T ** -0.5) @ evecs_T.T

    # 2. Compute C_source^(1/2)
    evals_S, evecs_S = np.linalg.eigh(C_source)
    evals_S = np.maximum(evals_S, 1e-5)
    C_S_sqrt = evecs_S @ np.diag(evals_S ** 0.5) @ evecs_S.T

    # 3. A = C_T^(-1/2) * C_S^(1/2)
    return C_T_inv_sqrt @ C_S_sqrt


# ─────────────────────────────────────────────────────────────────────────────
# ADAPTIVE BATCH NORMALIZATION (AdaBN)
# ─────────────────────────────────────────────────────────────────────────────
def adapt_model_to_user(user_id, feats_list):
    """
    Applies Adaptive Batch Normalization (AdaBN) to align model running statistics 
    with the target user's calibration data, and saves the adapted model.
    """
    global _model, _user_models
    if _model is None or not feats_list:
        return
        
    with _state_lock:
        # Clone the base model parameters so we don't pollute the global model
        adapted_model = OptimizedDeepGAT(n_ch=N_CH, in_feats=N_FEATS).to(DEVICE)
        adapted_model.load_state_dict(_model.state_dict())
        active_scaler = _active_scalers.get(user_id)
        coral_transform = _coral_transforms.get(user_id)

    # Scale and align calibration features
    scaled_feats = []
    for f in feats_list:
        f_val = f.copy()
        if active_scaler is not None:
            f_val = active_scaler.transform(f_val)
            f_val = np.clip(f_val, -5.0, 5.0)
            if coral_transform is not None:
                fv = f_val.reshape(-1) @ coral_transform
                f_val = fv.reshape(N_CH, N_FEATS)
                f_val = np.clip(f_val, -5.0, 5.0)
        scaled_feats.append(f_val)
        
    # Shape of inputs: (N_windows, N_CH, N_FEATS)
    X = np.stack(scaled_feats).astype(np.float32)
    
    adapted_model.train()
    # Reset running stats and set momentum to None so it does a simple running average over all windows
    for m in adapted_model.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.momentum = None
            m.reset_running_stats()
            
    X_tensor = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        if len(X_tensor) > 1:
            _ = adapted_model(X_tensor)
            
    # Set the model to eval mode (freezing the computed BN statistics)
    adapted_model.eval()

    # Save to disk
    adapted_path = get_adapted_model_path(user_id)
    os.makedirs(os.path.dirname(adapted_path), exist_ok=True)
    torch.save(adapted_model.state_dict(), adapted_path)
    
    with _state_lock:
        _user_models[user_id] = adapted_model
        
    print(f"  [Engine] AdaBN model adaptation complete for user {user_id}. Saved to {adapted_path}")


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE-SPACE CALIBRATION (nearest centroid)
# ─────────────────────────────────────────────────────────────────────────────

def run_calibration(feats_list, labels_list, user_id):
    """
    Computes CORAL covariance alignment and per-class feature centroids from
    the calibration windows, then saves them. Called once after calibration completes.

    feats_list  : list of (N_CH, N_FEATS) arrays, one per inference window
    labels_list : parallel list of int class indices (0=calm,1=happy,2=sad,3=stressed)
    """
    global _feature_centroids_dict, _coral_transforms
    if not feats_list:
        return

    with _state_lock:
        active_scaler = _active_scalers.get(user_id)

    class_vecs_all = []
    for feat, lbl in zip(feats_list, labels_list):
        if lbl not in (0, 1, 2, 3):
            continue
        f = feat.copy()
        if active_scaler is not None:
            f = active_scaler.transform(f)
            f = np.clip(f, -5.0, 5.0)
        class_vecs_all.append(f.reshape(-1).astype(np.float32))

    if not class_vecs_all:
        return

    X_calib = np.stack(class_vecs_all).astype(np.float32)

    # 1. Compute and apply CORAL covariance alignment projection
    coral_transform = None
    if _source_cov is not None:
        try:
            C_T = np.cov(X_calib, rowvar=False) + 1e-5 * np.eye(N_CH * N_FEATS)
            A = get_coral_transform(_source_cov, C_T)
            with _state_lock:
                _coral_transforms[user_id] = A
                coral_transform = A
            # Save A to disk
            coral_path = get_coral_path(user_id)
            os.makedirs(os.path.dirname(coral_path), exist_ok=True)
            np.save(coral_path, A)
            print(f"  [Engine] CORAL domain adaptation matrix calculated and saved for user {user_id}")
        except Exception as e:
            print(f"  [Engine] [Warning] Failed to calculate CORAL matrix: {e}")

    # 2. Compute centroids (on CORAL-aligned scaled features)
    class_vecs = {0: [], 1: [], 2: [], 3: []}
    for f_vec, lbl in zip(class_vecs_all, labels_list):
        if lbl not in class_vecs:
            continue
        f_aligned = f_vec.copy()
        if coral_transform is not None:
            f_aligned = f_aligned @ coral_transform
            f_aligned = np.clip(f_aligned, -5.0, 5.0)
        class_vecs[lbl].append(f_aligned)

    centroids = {}
    for cls, vecs in class_vecs.items():
        if vecs:
            c = np.mean(vecs, axis=0).astype(np.float32)
            norm = np.linalg.norm(c)
            if norm > 1e-8:
                c = c / norm
            centroids[cls] = c

    with _state_lock:
        _feature_centroids_dict[user_id] = centroids

    path = os.path.join(SCALER_DIR, f"user_{user_id}_feature_centroids.pkl")
    os.makedirs(SCALER_DIR, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(centroids, fh)
    print(f"  [Engine] Feature centroids saved ({len(centroids)} classes).")


def load_user_calibration(user_id) -> bool:
    """Loads per-user feature centroids, adapted model, and CORAL matrix; returns True if successful."""
    global _feature_centroids_dict, _user_models, _coral_transforms
    
    # 1. Load adapted model if it exists
    adapted_path = get_adapted_model_path(user_id)
    model_loaded = False
    if os.path.exists(adapted_path):
        try:
            with _state_lock:
                if _model is not None:
                    adapted_model = OptimizedDeepGAT(n_ch=N_CH, in_feats=N_FEATS).to(DEVICE)
                    adapted_model.load_state_dict(torch.load(adapted_path, map_location=DEVICE))
                    adapted_model.eval()
                    _user_models[user_id] = adapted_model
                    model_loaded = True
            print(f"  [Engine] Loaded adapted DeepGAT model for user {user_id}")
        except Exception as e:
            print(f"  [Engine] [Warning] Could not load adapted model for user {user_id}: {e}")
            
    # 2. Load CORAL matrix if it exists
    coral_path = get_coral_path(user_id)
    coral_loaded = False
    if os.path.exists(coral_path):
        try:
            A = np.load(coral_path)
            with _state_lock:
                _coral_transforms[user_id] = A
            coral_loaded = True
            print(f"  [Engine] Loaded CORAL domain adaptation matrix for user {user_id}")
        except Exception as e:
            print(f"  [Engine] [Warning] Could not load CORAL matrix for user {user_id}: {e}")
            with _state_lock:
                _coral_transforms.pop(user_id, None)
    else:
        with _state_lock:
            _coral_transforms.pop(user_id, None)

    # 3. Load centroids
    centroids_path = os.path.join(SCALER_DIR, f"user_{user_id}_feature_centroids.pkl")
    centroids_loaded = False
    if os.path.exists(centroids_path):
        try:
            with open(centroids_path, "rb") as fh:
                loaded_dict = pickle.load(fh)
            with _state_lock:
                _feature_centroids_dict[user_id] = loaded_dict
            centroids_loaded = True
            print(f"  [Engine] Loaded feature centroids for user {user_id} ({len(loaded_dict)} classes)")
        except Exception as e:
            print(f"  [Engine] [Warning] Could not load feature centroids: {e}")
            with _state_lock:
                _feature_centroids_dict.pop(user_id, None)
    else:
        with _state_lock:
            _feature_centroids_dict.pop(user_id, None)
            
    return model_loaded or coral_loaded or centroids_loaded
