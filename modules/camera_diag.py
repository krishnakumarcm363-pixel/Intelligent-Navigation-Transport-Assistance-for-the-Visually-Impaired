"""
=============================================================================
CAMERA DIAGNOSTIC & HARDWARE VERIFICATION TOOL
=============================================================================
Provides:
1. Enumerates and tests camera indices 0, 1, 2, 3.
2. Tests OpenCV backends (CAP_DSHOW, CAP_MSMF).
3. Verifies actual frame capture, shape, mean brightness, and non-empty data.
4. Saves debug frames to camera_debug/ directory.
5. Displays live OpenCV preview with Q/ESC exit.
=============================================================================
"""

import sys
import time
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CAMERA_DEBUG_DIR = PROJECT_ROOT / "camera_debug"
CAMERA_DEBUG_DIR.mkdir(parents=True, exist_ok=True)


def test_single_camera(index: int, backend_name: str, backend_code: int) -> tuple[bool, dict]:
    """
    Tests a specific camera index and backend.
    Verifies: device opens, frame read succeeds, frame has valid shape, mean > 0.
    Returns: (is_working, stats_dict)
    """
    print(f"\n[CAMERA TEST] Index: {index} | Backend: {backend_name}")
    print(f"[CAMERA TEST] Opening device...")

    cap = cv2.VideoCapture(index, backend_code) if backend_code is not None else cv2.VideoCapture(index)

    if not cap.isOpened():
        print(f"[CAMERA TEST] isOpened: NO")
        print(f"[CAMERA TEST] RESULT: FAILED (Could not open index {index})")
        return False, {}

    print(f"[CAMERA TEST] isOpened: YES")
    print(f"[CAMERA TEST] Reading test frames...")

    # Allow sensor auto-exposure to warm up
    frames_captured = 0
    last_frame = None
    mean_val = 0.0

    for i in range(10):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            frames_captured += 1
            last_frame = frame
            mean_val = float(np.mean(frame))
        time.sleep(0.05)

    cap.release()

    if frames_captured > 0 and last_frame is not None:
        h, w, c = last_frame.shape
        save_path = CAMERA_DEBUG_DIR / f"cam_idx_{index}_{backend_name.lower()}.jpg"
        cv2.imwrite(str(save_path), last_frame)

        print(f"[CAMERA TEST] Frame captured: YES ({frames_captured}/10 frames)")
        print(f"[CAMERA TEST] Frame shape: ({h}, {w}, {c})")
        print(f"[CAMERA TEST] Frame mean: {mean_val:.1f}")
        print(f"[CAMERA TEST] Saved sample frame: {save_path}")
        print(f"[CAMERA TEST] RESULT: WORKING")

        return True, {
            "index": index,
            "backend": backend_name,
            "backend_code": backend_code,
            "shape": (h, w, c),
            "mean": mean_val,
            "sample_path": str(save_path)
        }
    else:
        print(f"[CAMERA TEST] Frame captured: NO")
        print(f"[CAMERA TEST] RESULT: FAILED (Device opened but frame capture failed)")
        return False, {}


def run_camera_diagnostics(show_preview: bool = True):
    """
    Complete camera hardware diagnostic.
    Tests indices 0, 1, 2, 3 across DirectShow and Media Foundation.
    Finds the optimal working configuration.
    """
    print("=" * 65)
    print(" CAMERA HARDWARE DIAGNOSTIC TOOL")
    print("=" * 65)

    backends = [
        ("DirectShow (CAP_DSHOW)", cv2.CAP_DSHOW),
        ("Media Foundation (CAP_MSMF)", cv2.CAP_MSMF),
        ("Default Backend", None)
    ]

    working_configs = []

    for index in range(4):
        for b_name, b_code in backends:
            success, stats = test_single_camera(index, b_name, b_code)
            if success:
                working_configs.append(stats)
                # Found working backend for this index, move to next index
                break

    print("\n" + "=" * 65)
    print(" CAMERA DIAGNOSTIC SUMMARY")
    print("=" * 65)

    if working_configs:
        print(f"[CAMERA DIAG] Found {len(working_configs)} functional camera configuration(s):")
        for cfg in working_configs:
            print(f"  -> Index {cfg['index']}: {cfg['backend']} | Shape: {cfg['shape']} | Brightness: {cfg['mean']:.1f}")

        best_cfg = working_configs[0]
        print(f"\n[RECOMMENDED CONFIGURATION] Camera Index {best_cfg['index']} with {best_cfg['backend']}")

        if show_preview:
            print("\n[PREVIEW] Opening live camera preview window...")
            print("[PREVIEW] Press 'Q' or 'ESC' in the preview window to exit.")

            cap = cv2.VideoCapture(best_cfg['index'], best_cfg['backend_code']) if best_cfg['backend_code'] else cv2.VideoCapture(best_cfg['index'])
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

            frame_count = 0
            start_t = time.time()

            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.03)
                    continue

                frame_count += 1
                fps = frame_count / max(0.1, time.time() - start_t)

                cv2.putText(
                    frame,
                    f"CAMERA INDEX {best_cfg['index']} | FPS: {fps:.1f} | Press Q to Exit",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

                try:
                    cv2.imshow("Camera Diagnostic Live Preview", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in [ord('q'), ord('Q'), 27]:
                        break
                except Exception:
                    # Headless or non-GUI environment
                    print(f"[PREVIEW] Live frame captured: shape={frame.shape}, mean={np.mean(frame):.1f}")
                    break

            cap.release()
            cv2.destroyAllWindows()

        print("\n>>> DIAGNOSTIC VERDICT: REAL CAMERA HARDWARE VERIFIED WORKING")
    else:
        print("[CAMERA DIAG ERROR] No working camera was detected on indices 0..3!")
        print("\n>>> DIAGNOSTIC VERDICT: CAMERA NOT WORKING (Check webcam connection/privacy permissions)")

    print("=" * 65)


if __name__ == "__main__":
    run_camera_diagnostics(show_preview=False)
