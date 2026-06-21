import asyncio
import json
import os
import time
import threading
import http.server
import socketserver
import concurrent.futures
from collections import deque
import numpy as np
import scipy.signal as sig_proc
import websockets

from app.backend.database import (
    init_db, register_user, login_user, create_session, 
    end_session, log_prediction, get_user_history, get_session_details,
    update_user, delete_user, update_session, delete_session, get_session_user_id
)
from app.backend.inference_engine import (
    init_engine, run_inference, load_user_scaler, fit_and_save_scaler, clear_active_scaler,
    run_calibration, load_user_calibration, get_adapted_model_path, adapt_model_to_user,
    get_coral_path
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION & STATE
# ─────────────────────────────────────────────────────────────────────────────
HTTP_PORT = 8001
WS_PORT = 65432
N_CH = 16
WINDOW_SIZE = 250  # 2s at 125Hz
INFERENCE_STEP = 16  # ~7.8Hz inference rate
EMA_ALPHA = 0.04         # α=0.04 → ~17-window half-life ≈ 2.2s of effective memory
EMOTION_HOLD_REQUIRED = 10  # consecutive EMA windows before the label is allowed to switch

# Filters (4–45 Hz bandpass at 125 Hz sample rate)
SOS_FILTER = sig_proc.butter(4, [4, 45], btype='bandpass', fs=125, output='sos')

# Calibration Phases
CALIB_PHASES_CONFIG = [
    ("calm", "Sit quietly, relax, and breathe normally.", 20),
    ("happy", "Recall a joyful memory or imagine something exciting!", 20),
    ("sad", "Think of something sad or melancholic.", 20),
    ("stressed", "Think of an upcoming deadline or a stressful situation.", 20),
]
CALIB_BROADCAST_INTERVAL = 0.5  # Sync UI progress updates every 500ms

# WARNING: The following global variables assume a single-tenant architecture
# (exactly one active user and session at a time on localhost). If multiple clients
# attempt to stream or calibrate concurrently, they will stomp on each other's state.
# Server Global States
connected_clients = set()
_streamer_clients = set()
_streamer_is_simulator = False
_app_state = "idle"  # idle, calibrating, streaming
_paused = False

# Active user and session tracking
active_session_id = None
current_user_id = None

# Active session tokens mapping for authentication: token -> user_id
_active_tokens = {}
_tokens_lock = threading.Lock()

# Calibration worker state
_calib_active = False
_calib_user_id = None
_calib_phase_idx = 0
_calib_phase_elapsed = 0.0  # accumulated active time in seconds for the current phase
_calib_last_tick = 0.0      # monotonic timestamp of the last timer tick
_calib_feats = []   # list of (N_CH, N_FEATS) feature arrays
_calib_labels = []  # parallel phase index (0=calm,1=happy,2=sad,3=stressed)
_last_calib_bcast = 0.0
_last_received_data_time = 0.0
_calib_timer_task = None

# EMA smoothing state (reset at session start; None = not yet bootstrapped)
_ema_aro: float = None
_ema_val: float = None
# Hysteresis state — prevents the displayed emotion from flickering
_stable_emotion: str = None   # last confirmed, displayed emotion
_pending_emotion: str = None  # candidate that is accumulating streak
_emotion_streak: int = 0      # consecutive windows with _pending_emotion
_inference_pending = False
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 4))

# Stream state rings (avoiding garbage collection allocations in hot loop)
_stream_data_ring = np.zeros((N_CH, WINDOW_SIZE), dtype=np.float32)
_stream_ring_ptr = 0
_stream_ring_full = False
_stream_samples_acc = 0
_stream_zi_state = None

# Paths setup
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, "..", ".."))
FRONTEND_DIR = os.path.abspath(os.path.join(BACKEND_DIR, "..", "frontend"))
GAT_MODEL_PATH = os.path.join(PROJECT_ROOT, "results_deepgat_optimized", "best_model.pth")

# ─────────────────────────────────────────────────────────────────────────────
# HTTP REST API SERVER (Threaded)
# ─────────────────────────────────────────────────────────────────────────────
class AppHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """
    HTTP handler serving static files from app/frontend/
    and handling user authentication/session CRUD API calls.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=FRONTEND_DIR, **kwargs)
        
    def log_message(self, *args):
        # Mute logging to stdout to keep it clean for BCI logs
        pass

    def _get_authenticated_user_id(self):
        auth_header = self.headers.get('Authorization')
        if not auth_header or not auth_header.startswith('Bearer '):
            return None
        token = auth_header[len('Bearer '):].strip()
        with _tokens_lock:
            return _active_tokens.get(token)

    def do_POST(self):
        global active_session_id, current_user_id
        if self.path.startswith("/api/"):
            content_length = int(self.headers.get('Content-Length', 0))
            if content_length > 1048576: # 1 MB limit
                self._send_json(413, {"success": False, "error": "Payload too large"})
                return
            post_data = self.rfile.read(content_length).decode('utf-8')
            try:
                payload = json.loads(post_data) if post_data else {}
            except Exception:
                self._send_json(400, {"success": False, "error": "Invalid JSON"})
                return

            response = {"success": False, "error": "Endpoint not found"}
            
            # API Endpoints Router
            if self.path == "/api/register":
                response = register_user(payload.get("username"), payload.get("password"))
                if response.get("success"):
                    token = os.urandom(24).hex()
                    u_id = response.get("user_id")
                    with _tokens_lock:
                        _active_tokens[token] = u_id
                    response["token"] = token
            elif self.path == "/api/login":
                response = login_user(payload.get("username"), payload.get("password"))
                if response.get("success"):
                    token = os.urandom(24).hex()
                    u_id = response.get("user_id")
                    with _tokens_lock:
                        _active_tokens[token] = u_id
                    response["token"] = token
            elif self.path == "/api/session/start":
                u_id = payload.get("user_id")
                authed_uid = self._get_authenticated_user_id()
                if authed_uid is None or authed_uid != u_id:
                    self._send_json(401, {"success": False, "error": "Unauthorized"})
                    return
                s_name = payload.get("name")
                has_scaler = load_user_scaler(u_id)
                load_user_calibration(u_id)    # no-op if no calibration saved yet

                # Reset EMA and hysteresis so stale state doesn't bleed into the new session
                global _ema_aro, _ema_val, _stable_emotion, _pending_emotion, _emotion_streak
                _ema_aro = None
                _ema_val = None
                _stable_emotion = None
                _pending_emotion = None
                _emotion_streak = 0

                # Create session in db
                scaler_path = os.path.abspath(os.path.join(BACKEND_DIR, "..", "db", "scalers", f"user_{u_id}_scaler.pkl"))
                s_id = create_session(
                    user_id=u_id, 
                    name=s_name, 
                    calibration_file=scaler_path if has_scaler else None
                )
                
                # Bind session to active state
                active_session_id = s_id
                current_user_id = u_id
                
                response = {"success": True, "session_id": s_id, "has_scaler": has_scaler}
                
            elif self.path == "/api/session/stop":
                s_id = payload.get("session_id")
                authed_uid = self._get_authenticated_user_id()
                session_uid = get_session_user_id(s_id)
                if authed_uid is None or session_uid is None or authed_uid != session_uid:
                    self._send_json(401, {"success": False, "error": "Unauthorized"})
                    return
                end_session(s_id)
                
                active_session_id = None
                response = {"success": True}
                
            elif self.path == "/api/user/update":
                u_id = payload.get("user_id")
                authed_uid = self._get_authenticated_user_id()
                if authed_uid is None or authed_uid != u_id:
                    self._send_json(401, {"success": False, "error": "Unauthorized"})
                    return
                response = update_user(
                    user_id=u_id,
                    new_username=payload.get("new_username"),
                    new_password=payload.get("new_password")
                )
            elif self.path == "/api/user/delete":
                u_id = payload.get("user_id")
                authed_uid = self._get_authenticated_user_id()
                if authed_uid is None or authed_uid != u_id:
                    self._send_json(401, {"success": False, "error": "Unauthorized"})
                    return
                response = delete_user(user_id=u_id)
            elif self.path == "/api/session/update":
                s_id = payload.get("session_id")
                authed_uid = self._get_authenticated_user_id()
                session_uid = get_session_user_id(s_id)
                if authed_uid is None or session_uid is None or authed_uid != session_uid:
                    self._send_json(401, {"success": False, "error": "Unauthorized"})
                    return
                response = update_session(
                    session_id=s_id,
                    name=payload.get("name")
                )
            elif self.path == "/api/session/delete":
                s_id = payload.get("session_id")
                authed_uid = self._get_authenticated_user_id()
                session_uid = get_session_user_id(s_id)
                if authed_uid is None or session_uid is None or authed_uid != session_uid:
                    self._send_json(401, {"success": False, "error": "Unauthorized"})
                    return
                response = delete_session(session_id=s_id)
                
            self._send_json(200, response)
        else:
            super().do_POST()

    def do_GET(self):
        if self.path.startswith("/api/"):
            from urllib.parse import urlparse, parse_qs
            parsed_url = urlparse(self.path)
            query_params = parse_qs(parsed_url.query)
            endpoint = parsed_url.path

            response = {"success": False, "error": "Endpoint not found"}

            if endpoint == "/api/history":
                u_id = int(query_params.get("user_id", [0])[0])
                authed_uid = self._get_authenticated_user_id()
                if authed_uid is None or authed_uid != u_id:
                    self._send_json(401, {"success": False, "error": "Unauthorized"})
                    return
                response = get_user_history(u_id)
            elif endpoint == "/api/session":
                s_id = int(query_params.get("session_id", [0])[0])
                authed_uid = self._get_authenticated_user_id()
                session_uid = get_session_user_id(s_id)
                if authed_uid is None or session_uid is None or authed_uid != session_uid:
                    self._send_json(401, {"success": False, "error": "Unauthorized"})
                    return
                response = get_session_details(s_id) or {"success": False, "error": "Session not found"}

            self._send_json(200, response)
        else:
            # SPA fallback: redirect root request to login.html
            if self.path in ('', '/', '/index.html'):
                self.send_response(302)
                self.send_header('Location', '/login.html')
                self.end_headers()
                return
            super().do_GET()

    def _send_json(self, status, data):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode('utf-8'))


class ThreadingHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_http_server():
    with ThreadingHTTPServer(("", HTTP_PORT), AppHTTPRequestHandler) as server:
        print(f"  [Server] HTTP Services running on http://localhost:{HTTP_PORT}")
        server.serve_forever()


# ─────────────────────────────────────────────────────────────────────────────
# WEBSOCKET STREAMING & BROADCAST SERVICES
# ─────────────────────────────────────────────────────────────────────────────
async def _send_safe(ws, payload):
    """Sends payload over websocket with safety timeout."""
    try:
        await asyncio.wait_for(ws.send(payload), timeout=0.08)
    except Exception:
        pass


async def broadcast_to_ui(payload):
    """Broadcasts a payload to all connected UI clients (excludes hardware streamer)."""
    ui_clients = connected_clients - _streamer_clients
    if not ui_clients:
        return
    
    # Pre-encode JSON if it's a dictionary
    data = json.dumps(payload) if isinstance(payload, dict) else payload
    
    # Fire and forget safely
    for client in ui_clients:
        asyncio.create_task(_send_safe(client, data))


async def broadcast_all(payload):
    """Broadcasts a payload to all connected clients."""
    if not connected_clients:
        return
    data = json.dumps(payload) if isinstance(payload, dict) else payload
    # Fire and forget safely
    for client in connected_clients:
        asyncio.create_task(_send_safe(client, data))


def _async_inference_callback(future, loop):
    """ThreadPool callback run on inference thread completion."""
    global _inference_pending
    try:
        result = future.result()
        if result is None:
            _inference_pending = False
            return
        arousal, valence = result
        asyncio.run_coroutine_threadsafe(_process_prediction_result(arousal, valence), loop)
    except Exception as e:
        print(f"\n  [Server] [Warning] Inference error: {e}")
        _inference_pending = False


async def _process_prediction_result(aro, val):
    """Maps the GAT/centroid output to a smoothed emotion coordinate and broadcasts it."""
    global _inference_pending, active_session_id
    global _ema_aro, _ema_val, _stable_emotion, _pending_emotion, _emotion_streak

    # Apply Exponential Moving Average (EMA) smoothing to continuous coordinates
    if _ema_aro is None:
        _ema_aro = float(aro)
    else:
        _ema_aro = float(EMA_ALPHA * aro + (1.0 - EMA_ALPHA) * _ema_aro)

    if _ema_val is None:
        _ema_val = float(val)
    else:
        _ema_val = float(EMA_ALPHA * val + (1.0 - EMA_ALPHA) * _ema_val)

    avg_aro, avg_val = _ema_aro, _ema_val

    # Map smoothed coordinates to quadrants
    if avg_aro >= 0.5 and avg_val >= 0.5:
        raw_emotion = "HAPPY"
    elif avg_aro >= 0.5 and avg_val < 0.5:
        raw_emotion = "STRESSED"
    elif avg_aro < 0.5 and avg_val >= 0.5:
        raw_emotion = "CALM"
    else:
        raw_emotion = "SAD"

    # Hysteresis state machine to prevent flickering of the textual emotion display
    if _stable_emotion is None:
        _stable_emotion = raw_emotion
        _pending_emotion = raw_emotion
        _emotion_streak = 0

    if raw_emotion == _stable_emotion:
        _pending_emotion = raw_emotion
        _emotion_streak = 0
    else:
        if raw_emotion == _pending_emotion:
            _emotion_streak += 1
            if _emotion_streak >= EMOTION_HOLD_REQUIRED:
                _stable_emotion = raw_emotion
                _emotion_streak = 0
        else:
            _pending_emotion = raw_emotion
            _emotion_streak = 1

    emotion = _stable_emotion
    print(f"  [Prediction] Arousal={avg_aro:.2f}, Valence={avg_val:.2f} (raw A={aro:.2f}, V={val:.2f}) -> {emotion}")

    # Broadcast prediction to UI
    await broadcast_to_ui({
        "type": "prediction",
        "arousal": float(avg_aro),
        "valence": float(avg_val),
        "raw_arousal": float(aro),
        "raw_valence": float(val),
        "emotion": emotion
    })

    # Log to SQLite persistent storage if inside active session
    if active_session_id is not None:
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, log_prediction, active_session_id, float(avg_aro), float(avg_val), emotion)
        except Exception as e:
            print(f"\n  [Server] [Warning] DB log error: {e}")

    _inference_pending = False


async def calibration_timer_loop():
    global _calib_active, _calib_phase_idx, _calib_phase_elapsed, _calib_last_tick, _last_calib_bcast, _app_state
    global _calib_feats, _calib_user_id, _last_received_data_time
    
    while _calib_active:
        now = time.monotonic()
        delta = now - _calib_last_tick
        _calib_last_tick = now
        
        # Check if we have received data within the last 3.0 seconds
        data_active = (now - _last_received_data_time) < 3.0
        
        if not data_active:
            # Send warning to UI that streamer is not sending data
            await broadcast_to_ui({
                "type": "calib_phase",
                "phase": CALIB_PHASES_CONFIG[_calib_phase_idx][0],
                "description": "⚠️ Connection lost or headset is off. Please turn on your headset.",
                "duration": CALIB_PHASES_CONFIG[_calib_phase_idx][2],
                "remaining": max(0.0, CALIB_PHASES_CONFIG[_calib_phase_idx][2] - _calib_phase_elapsed),
                "step": _calib_phase_idx + 1,
                "total_steps": len(CALIB_PHASES_CONFIG),
                "warning": "no_data"
            })
            await asyncio.sleep(0.5)
            continue
            
        p_name, p_desc, p_dur = CALIB_PHASES_CONFIG[_calib_phase_idx]
        _calib_phase_elapsed += delta
        remaining = max(0.0, p_dur - _calib_phase_elapsed)
        
        if now - _last_calib_bcast >= CALIB_BROADCAST_INTERVAL:
            _last_calib_bcast = now
            await broadcast_to_ui({
                "type": "calib_phase",
                "phase": p_name,
                "description": p_desc,
                "duration": p_dur,
                "remaining": remaining,
                "step": _calib_phase_idx + 1,
                "total_steps": len(CALIB_PHASES_CONFIG)
            })
            
        if _calib_phase_elapsed >= p_dur:
            _calib_phase_idx += 1
            _calib_phase_elapsed = 0.0
            if _calib_phase_idx >= len(CALIB_PHASES_CONFIG):
                _calib_active = False
                _app_state = "idle"
                try:
                    if _calib_feats:
                        # Step 1: fit per-user feature scaler (z-score normalization)
                        loop = asyncio.get_running_loop()
                        await loop.run_in_executor(None, fit_and_save_scaler, _calib_user_id, _calib_feats)

                        # Steps 2+3: adaptive BN then linear probe, run sequentially
                        # in a background thread so the event loop stays responsive.
                        # BN must finish before linear probe extracts backbone embeddings.
                        _feats_snap  = list(_calib_feats)
                        _labels_snap = list(_calib_labels)
                        _uid_snap    = _calib_user_id

                        def _build_centroids():
                            run_calibration(_feats_snap, _labels_snap, _uid_snap)
                            adapt_model_to_user(_uid_snap, _feats_snap)

                        asyncio.get_running_loop().run_in_executor(_executor, _build_centroids)

                        await broadcast_to_ui({"type": "calib_done", "has_scaler": True})
                        print(f"\n  [Calibration] Scaler saved. Domain adaptation running in background.")
                    else:
                        print(f"\n  [Calibration] Error: No calibration features collected.")
                        await broadcast_to_ui({"type": "calib_error", "error": "No data collected. Calibration failed."})
                except Exception as e:
                    print(f"\n  [Calibration] Error fitting scaler: {e}")
                    await broadcast_to_ui({"type": "calib_error", "error": str(e)})
                break
            else:
                p_name, p_desc, p_dur = CALIB_PHASES_CONFIG[_calib_phase_idx]
                _last_calib_bcast = 0.0
                await broadcast_to_ui({
                    "type": "calib_phase",
                    "phase": p_name,
                    "description": p_desc,
                    "duration": p_dur,
                    "remaining": p_dur,
                    "step": _calib_phase_idx + 1,
                    "total_steps": len(CALIB_PHASES_CONFIG)
                })
                print(f"  [Calibration] Phase {_calib_phase_idx+1}/{len(CALIB_PHASES_CONFIG)}: {p_name}")
                
        await asyncio.sleep(0.1)


async def process_eeg_chunk(chunk_np, loop):
    global _stream_zi_state, _stream_ring_ptr, _stream_ring_full, _stream_samples_acc
    global _calib_active, _calib_feats, _calib_labels, _calib_phase_idx
    global _app_state, _inference_pending, _executor
    
    # Some websocket paths hand us read-only NumPy views; make the chunk writable
    # before applying any in-place preprocessing.
    chunk_np = np.array(chunk_np, dtype=np.float32, copy=True)

    # Demean chunk to remove relative DC offset
    chunk_np -= chunk_np.mean(axis=0, keepdims=True)

    # Apply infinite impulse response filter (Butterworth)
    if _stream_zi_state is None:
        _stream_zi_state = (sig_proc.sosfilt_zi(SOS_FILTER)[:, np.newaxis, :]
                            * chunk_np[:, 0][np.newaxis, :, np.newaxis])
    
    chunk_filt, _stream_zi_state = sig_proc.sosfilt(
        SOS_FILTER, chunk_np, axis=-1, zi=_stream_zi_state
    )

    # Real-time oscilloscope broadcast: send filtered signal immediately
    # Sends flat float32 bytes for O(1) rendering efficiency
    await broadcast_to_ui(
        np.clip(chunk_filt, -250.0, 250.0)
        .astype(np.float32, copy=False).tobytes()
    )

    n = chunk_filt.shape[1]
    end_idx = _stream_ring_ptr + n
    
    # Accumulate in sliding buffer ring
    if end_idx <= WINDOW_SIZE:
        _stream_data_ring[:, _stream_ring_ptr:end_idx] = chunk_filt
    else:
        first_part = WINDOW_SIZE - _stream_ring_ptr
        _stream_data_ring[:, _stream_ring_ptr:] = chunk_filt[:, :first_part]
        _stream_data_ring[:, :n - first_part] = chunk_filt[:, first_part:]
        
    _stream_ring_ptr = end_idx % WINDOW_SIZE
    if not _stream_ring_full and end_idx >= WINDOW_SIZE:
        _stream_ring_full = True
    
    _stream_samples_acc += n

    # Trigger feature extraction when step samples accumulate
    if _stream_ring_full and _stream_samples_acc >= INFERENCE_STEP:
        _stream_samples_acc = 0
        
        # Reconstruct ordered window from ring buffer
        if _stream_ring_ptr == 0:
            win = _stream_data_ring.copy()
        else:
            win = np.empty_like(_stream_data_ring)
            win[:, :WINDOW_SIZE - _stream_ring_ptr] = _stream_data_ring[:, _stream_ring_ptr:]
            win[:, WINDOW_SIZE - _stream_ring_ptr:] = _stream_data_ring[:, :_stream_ring_ptr]

        # ────────── CALIBRATION PIPELINE ──────────
        if _calib_active:
            from app.backend.inference_engine import extract_features
            _phase_now = _calib_phase_idx  # capture before thread runs
            def _extract_and_append(w, phase=_phase_now):
                try:
                    feats = extract_features(w).copy()
                    _calib_feats.append(feats)
                    _calib_labels.append(phase)
                except Exception as ex:
                    print(f"  [Calibration] Error in _extract_and_append: {ex}")
            _executor.submit(_extract_and_append, win)

        # ────────── STREAMING INFERENCE PIPELINE ──────────
        elif _app_state == "streaming" and not _inference_pending:
            _inference_pending = True
            fut = _executor.submit(run_inference, win, current_user_id)
            fut.add_done_callback(lambda f, l=loop: _async_inference_callback(f, l))


async def handler(websocket):
    """Handles single websocket client stream lifecycle."""
    global _app_state, _paused, _calib_active, _calib_phase_idx, _calib_phase_elapsed, _calib_last_tick
    global _calib_feats, _last_calib_bcast, _calib_user_id, _inference_pending, _streamer_is_simulator
    global _stream_data_ring, _stream_ring_ptr, _stream_ring_full, _stream_samples_acc, _stream_zi_state
    global active_session_id, current_user_id, _last_received_data_time, _calib_timer_task
    
    print("  [WebSocket] Client connected.")
    connected_clients.add(websocket)
    
    is_streamer = False
    is_authenticated_ui = False
    loop = asyncio.get_running_loop()

    # Send current state sync to UI on load
    has_scaler = await loop.run_in_executor(None, load_user_scaler, _calib_user_id or 1)
    await _send_safe(websocket, json.dumps({
        "type": "state_sync",
        "state": _app_state,
        "has_scaler": has_scaler,
        "streamer_connected": len(_streamer_clients) > 0,
        "is_simulator": _streamer_is_simulator
    }))
  
    try:
        async for message in websocket:
            # 1. Text Message Handler (Control Commands & Stream Chunks)
            if isinstance(message, str):
                try:
                    msg = json.loads(message)
                except Exception:
                    continue
  
                if isinstance(msg, dict):
                    t = msg.get("type")
  
                    if t == "ui_identify":
                        u_id = msg.get("user_id")
                        token = msg.get("token")
                        with _tokens_lock:
                            token_uid = _active_tokens.get(token)
                        if token_uid is not None and token_uid == u_id:
                            is_authenticated_ui = True
                            print(f"  [WebSocket] UI Client identified and authenticated for user: {u_id}")
                            await _send_safe(websocket, json.dumps({"type": "auth_success"}))
                        else:
                            await _send_safe(websocket, json.dumps({"type": "error", "msg": "Unauthorized UI connection"}))
                        continue

                    elif t == "streamer_identify":
                        _streamer_is_simulator = msg.get("is_simulator", False)
                        is_streamer = True
                        _streamer_clients.add(websocket)
                        print(f"  [WebSocket] Client identified as Streamer (Simulator={_streamer_is_simulator}).")
                        has_scaler = await loop.run_in_executor(None, load_user_scaler, current_user_id or _calib_user_id or 1)
                        await broadcast_to_ui({
                            "type": "state_sync",
                            "state": _app_state,
                            "has_scaler": has_scaler,
                            "streamer_connected": True,
                            "is_simulator": _streamer_is_simulator
                        })
                        continue
  
                    elif t == "streamer_warning":
                        await broadcast_to_ui({
                            "type": "streamer_warning",
                            "message": msg.get("message")
                        })
                        continue

                    # Calibration trigger command
                    elif t == "cmd_start_calibration":
                        u_id = msg.get("user_id")
                        token = msg.get("token")
                        with _tokens_lock:
                            token_uid = _active_tokens.get(token)
                        if token_uid is None or token_uid != u_id:
                            await _send_safe(websocket, json.dumps({"type": "error", "msg": "Unauthorized"}))
                            continue
                        
                        _calib_user_id = u_id
                        _calib_active = True
                        _calib_phase_idx = 0
                        _calib_feats.clear()
                        _calib_labels.clear()
                        _last_received_data_time = time.monotonic()
                        _calib_phase_elapsed = 0.0
                        _calib_last_tick = time.monotonic()
                        _last_calib_bcast = 0.0
                        _app_state = "calibrating"
                        
                        p_name, p_desc, p_dur = CALIB_PHASES_CONFIG[0]
                        await broadcast_to_ui({
                            "type": "calib_phase",
                            "phase": p_name,
                            "description": p_desc,
                            "duration": p_dur,
                            "remaining": p_dur,
                            "step": 1,
                            "total_steps": len(CALIB_PHASES_CONFIG),
                        })
                        print(f"\n  [Calibration] Started for user {u_id} | Phase 1/{len(CALIB_PHASES_CONFIG)}: {p_name}")
                        
                        if _calib_timer_task is not None and not _calib_timer_task.done():
                            _calib_timer_task.cancel()
                        _calib_timer_task = asyncio.create_task(calibration_timer_loop())
                        continue

                    # Reset calibration / clear scaler command
                    elif t == "cmd_reset_calibration":
                        u_id = msg.get("user_id")
                        token = msg.get("token")
                        with _tokens_lock:
                            token_uid = _active_tokens.get(token)
                        if token_uid is None or token_uid != u_id:
                            await _send_safe(websocket, json.dumps({"type": "error", "msg": "Unauthorized"}))
                            continue
                        
                        _calib_active = False
                        _calib_phase_idx = 0
                        _calib_phase_elapsed = 0.0
                        _calib_feats.clear()
                        _calib_labels.clear()
                        await loop.run_in_executor(None, clear_active_scaler, u_id)

                        scaler_path = os.path.join(BACKEND_DIR, "..", "db", "scalers", f"user_{u_id}_scaler.pkl")
                        if os.path.exists(scaler_path):
                            await loop.run_in_executor(None, os.remove, scaler_path)

                        adapted_path = get_adapted_model_path(u_id)
                        if os.path.exists(adapted_path):
                            await loop.run_in_executor(None, os.remove, adapted_path)

                        # Also delete feature centroids if they exist
                        centroids_path = os.path.join(BACKEND_DIR, "..", "db", "scalers", f"user_{u_id}_feature_centroids.pkl")
                        if os.path.exists(centroids_path):
                            await loop.run_in_executor(None, os.remove, centroids_path)

                        # Also delete CORAL matrix file if it exists
                        coral_path = get_coral_path(u_id)
                        if os.path.exists(coral_path):
                            await loop.run_in_executor(None, os.remove, coral_path)

                        print(f"\n  [Calibration] Reset calibration for user {u_id}.")
                        await broadcast_to_ui({"type": "calib_reset"})
                        continue

                    # Stream states controls
                    elif t == "cmd_start_stream":
                        u_id = msg.get("user_id")
                        s_id = msg.get("session_id")
                        token = msg.get("token")
                        with _tokens_lock:
                            token_uid = _active_tokens.get(token)
                        if token_uid is None or token_uid != u_id:
                            await _send_safe(websocket, json.dumps({"type": "error", "msg": "Unauthorized"}))
                            continue
                        
                        active_session_id = s_id
                        current_user_id = u_id
                        
                        await loop.run_in_executor(None, load_user_scaler, u_id)
                        await loop.run_in_executor(None, load_user_calibration, u_id)

                        # Reset stream rings
                        _stream_data_ring[:] = 0
                        _stream_ring_ptr = 0
                        _stream_ring_full = False
                        _stream_samples_acc = 0
                        _stream_zi_state = None
                        
                        _paused = False
                        _app_state = "streaming"
                        _ema_aro = None   # reset EMA so new session starts fresh
                        _ema_val = None
                        
                        await broadcast_all(msg)
                        print(f"\n  [Stream] Started streaming session {s_id} for user {u_id}")
                        continue

                    elif t == "cmd_pause_stream":
                        _paused = True
                        await broadcast_all(msg)
                        continue

                    elif t == "cmd_resume_stream":
                        _paused = False
                        await broadcast_all(msg)
                        continue

                    elif t == "cmd_stop_stream":
                        _paused = False
                        _app_state = "idle"
                        await broadcast_all({"type": "cmd_stop_stream"})
                        print("\n  [Stream] Stopped streaming.")
                        continue

                # ── EEG CHUNK PATH (JSON List) ──────────────────────────────────────────────
                elif isinstance(msg, list) and (_app_state in ("calibrating", "streaming")) and not _paused:
                    if not is_streamer:
                        continue
                    _last_received_data_time = time.monotonic()
                    chunk = np.array(msg, dtype=np.float32)
                    if chunk.ndim < 2 or chunk.shape[1] == 0:
                        continue

                    await process_eeg_chunk(chunk, loop)

            # 2. Binary Message Handler (Raw Float32 Bytes from Streamer)
            elif isinstance(message, bytes) and (_app_state in ("calibrating", "streaming")) and not _paused:
                if not is_streamer:
                    continue
                _last_received_data_time = time.monotonic()

                try:
                    chunk = np.frombuffer(message, dtype=np.float32).reshape(N_CH, -1).copy()
                    if chunk.ndim < 2 or chunk.shape[1] == 0:
                        continue
                    await process_eeg_chunk(chunk, loop)
                except Exception as e:
                    print(f"  [WebSocket] Error processing binary chunk: {e}")

    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        print("  [WebSocket] Client disconnected.")
        connected_clients.discard(websocket)
        _streamer_clients.discard(websocket)
        
        if not _streamer_clients:
            _streamer_is_simulator = False
            has_scaler = await loop.run_in_executor(None, load_user_scaler, current_user_id or _calib_user_id or 1)
            await broadcast_to_ui({
                "type": "state_sync",
                "state": _app_state,
                "has_scaler": has_scaler,
                "streamer_connected": False,
                "is_simulator": False
            })


async def start_ws_server():
    async with websockets.serve(
        handler, "0.0.0.0", WS_PORT,
        ping_interval=None, compression=None, max_size=2**22,
        reuse_address=True
    ):
        print(f"  [Server] WebSocket Services running on ws://localhost:{WS_PORT}")
        await asyncio.Future()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("Starting BCI App Server...")
    
    # 1. Init SQLite Schema
    init_db()
    
    # 2. Warm up model
    init_engine(GAT_MODEL_PATH)
    
    # 3. Start Threaded HTTP Server
    threading.Thread(target=start_http_server, daemon=True).start()
    
    # 4. Start asyncio WebSocket server on Main Loop
    try:
        asyncio.run(start_ws_server())
    except KeyboardInterrupt:
        print("\nStopping BCI App Server. Goodbye.")


if __name__ == "__main__":
    main()
