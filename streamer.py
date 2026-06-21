import sys
import argparse
import json
import socket
import time
import websocket
import numpy as np
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds

# DEFAULT RUNNING PARAMETERS
DEFAULT_COM_PORT = "COM10"
DEFAULT_SERVER_URI = "ws://127.0.0.1:65432"
CHUNK_SIZE = 16       # 16 samples per chunk (~128ms packets at 125Hz)
SEND_INTERVAL = 0.040 # 25Hz loop pace (stabilizes serial reads in BrainFlow)

def main():
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            print("  [Streamer] Enabled 1ms Windows timer resolution.")
        except Exception as e:
            print(f"  [Streamer] [Warning] Failed to set Windows timer resolution: {e}")

    parser = argparse.ArgumentParser(description="Hypercortex BCI - OpenBCI Streaming Client")
    parser.add_argument("--simulator", action="store_true", help="Run with BrainFlow synthetic board simulator")
    parser.add_argument("--port", type=str, default=DEFAULT_COM_PORT, help="Serial COM port for Cyton+Daisy (e.g. COM10)")
    parser.add_argument("--server", type=str, default=DEFAULT_SERVER_URI, help="Target backend WebSocket server URI")
    args = parser.parse_args()

    # 1. Initialize BrainFlow Board Settings
    BoardShim.enable_dev_board_logger()
    params = BrainFlowInputParams()
    
    if args.simulator:
        board_id = BoardIds.SYNTHETIC_BOARD
        print("  [Streamer] Running in SIMULATOR mode (Synthetic Board).")
    else:
        board_id = BoardIds.CYTON_DAISY_BOARD
        params.serial_port = args.port
        print(f"  [Streamer] Hardware mode (Cyton+Daisy) on serial port: {args.port}")

    board = BoardShim(board_id, params)
    ws = None

    try:
        # Clear any dangling sessions from interrupted previous runs
        try:
            if board.is_prepared():
                board.release_session()
                print("  [Streamer] Released leftover hardware session.")
        except Exception:
            pass

        # Prepare and start hardware/synthetic stream
        board.prepare_session()
        if not args.simulator:
            print("  [Streamer] Resetting lead-off registers to default (clean EEG) before starting stream.")
            for ch in ['1', '2', '3', '4', '5', '6', '7', '8', 'q', 'w', 'e', 'r', 't', 'y', 'u', 'i']:
                try:
                    board.config_board(f"z{ch}00Z")
                except Exception:
                    pass
        board.start_stream(4500) # Ring buffer capacity: 36 seconds of data
        print("  [Streamer] BrainFlow streaming session active.")
        print("  [Streamer] Waiting 3 seconds for signal stabilization...")
        time.sleep(3)

        eeg_channels = BoardShim.get_eeg_channels(board_id)[:16]
        sample_rate = BoardShim.get_sampling_rate(board_id)
        print(f"  [Streamer] Channels: {len(eeg_channels)} | Sample Rate: {sample_rate} Hz")

        # 2. Establish WebSocket connection to backend
        ws = websocket.WebSocket()
        ws.settimeout(5)
        print(f"  [Streamer] Connecting to backend server: {args.server}")
        ws.connect(args.server, timeout=10)
        print("  [Streamer] Connected to server successfully.")
        
        # Identify stream type (hardware vs simulation)
        ws.send(json.dumps({
            "type": "streamer_identify",
            "is_simulator": args.simulator
        }))

        # Fixed-size send buffer accumulation
        accum_buffer = np.zeros((16, 0))
        chunks_sent = 0
        last_data_time = time.time()
        last_warning_time = 0.0

        while True:
            # Check if session remains prepared (handles hot-unplug crashes)
            if not board.is_prepared():
                print("\n  [Streamer] [Warning] Hardware session lost. Board disconnected?")
                break

            # Fetch whatever samples the board accumulated since the last check
            data = board.get_board_data()
            if data.shape[1] > 0:
                eeg_data = data[eeg_channels, :]
                accum_buffer = np.concatenate((accum_buffer, eeg_data), axis=1)
                last_data_time = time.time()
            else:
                # Warning if no data received for 5 seconds (only for physical board)
                if board_id != BoardIds.SYNTHETIC_BOARD and (time.time() - last_data_time > 5.0):
                    if time.time() - last_warning_time > 5.0:
                        print("\n  [Streamer] [Warning] No data received from headset for 5s. Make sure the headset switch is set to 'PC', turned on, and within range.")
                        last_warning_time = time.time()

            # Drain accumulated buffer in chunk packets
            now = time.perf_counter()
            while accum_buffer.shape[1] >= CHUNK_SIZE:
                chunk = accum_buffer[:, :CHUNK_SIZE]
                accum_buffer = accum_buffer[:, CHUNK_SIZE:]

                try:
                    # Send raw float32 bytes for performance and bandwidth optimization
                    ws.send(chunk.astype(np.float32).tobytes(), opcode=websocket.ABNF.OPCODE_BINARY)
                    chunks_sent += 1
                except Exception as e:
                    print(f"\n  [Streamer] [Warning] Send error: {e}. Attempting reconnect...")
                    try:
                        ws.close()
                        time.sleep(1)
                        ws = websocket.WebSocket()
                        ws.settimeout(5)
                        ws.connect(args.server, timeout=10)
                        # Re-send streamer identify message
                        ws.send(json.dumps({
                            "type": "streamer_identify",
                            "is_simulator": args.simulator
                        }))
                        print("  [Streamer] WebSocket reconnected and identified successfully!")
                    except Exception as re_err:
                        print(f"  [Streamer] Reconnection failed: {re_err}")
                    break

            # Drain any server keep-alives / messages non-blockingly
            try:
                if ws.sock:
                    ws.sock.settimeout(0)
                    msg_raw = ws.recv()
                    if msg_raw:
                        try:
                            msg = json.loads(msg_raw)
                            pass
                        except Exception:
                            pass
            except Exception:
                pass

            # Log status counters
            if chunks_sent % 100 == 0 and chunks_sent > 0:
                print(f"   >>> Packets Streamed: {chunks_sent} | Queue size: {accum_buffer.shape[1]} samples   ", end="\r")

            # Throttle loop to avoid CPU resource spin
            elapsed = time.perf_counter() - now
            sleep_time = max(0, SEND_INTERVAL - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n  [Streamer] Streaming stopped by keyboard interrupt.")
    finally:
        if ws:
            try:
                ws.close()
            except Exception:
                pass
        if board.is_prepared():
            board.release_session()
            print("  [Streamer] Hardware session released. Goodbye.")
        if sys.platform == "win32":
            try:
                import ctypes
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass

if __name__ == "__main__":
    main()
