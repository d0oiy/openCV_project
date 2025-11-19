import cv2
import numpy as np
import os
import time

# -------------------------
# Config
# -------------------------
INPUT_PATH = "input/input.mp4"
OUTPUT_PATH = "output/hasil.mp4"
LOGO_PATH = "assets/logo.png"  # pastikan ada jika ingin overlay logo
WATERMARK_TEXT = "SEHATKUY"    # ubah sesuai kebutuhan
WATERMARK_POS = (20, 40)
LOGO_POS = (10, 10)            # top-left anchor for logo
LOGO_SCALE = 0.15              # skala relatif terhadap lebar frame (adjustable)
REC_TEXT = "REC"
REC_BLINK_FREQ = 1.0           # Hz (blinking frequency)

# -------------------------
# Utility & Effects
# -------------------------
def safe_imread(path):
    if not os.path.exists(path):
        return None
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return img

def preserve_bgr_for_write(frame):
    """Pastikan frame 3-channel BGR sebelum menulis ke VideoWriter."""
    if frame is None:
        return None
    if len(frame.shape) == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame

def to_gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

def to_blur(frame, k=(15,15)):
    return cv2.GaussianBlur(frame, k, 0)

def to_flip(frame):
    return cv2.flip(frame, 1)

def apply_text_watermark(frame, text=WATERMARK_TEXT, pos=WATERMARK_POS, font_scale=1.0, thickness=2):
    overlay = frame.copy()
    cv2.putText(overlay, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255,255,255), thickness, cv2.LINE_AA)
    return overlay

def overlay_logo(frame, logo, pos=LOGO_POS, scale=LOGO_SCALE):
    """Overlay logo (may have alpha) at pos (x,y). Scales logo relative to frame width."""
    if logo is None:
        return frame
    fh, fw = frame.shape[:2]

    # Resize logo
    logo_w = int(fw * scale)
    if logo_w <= 0:
        return frame
    aspect = logo.shape[0] / logo.shape[1]
    logo_h = int(logo_w * aspect)
    logo_resized = cv2.resize(logo, (logo_w, logo_h), interpolation=cv2.INTER_AREA)

    x, y = pos
    if x + logo_w > fw:
        x = max(0, fw - logo_w)
    if y + logo_h > fh:
        y = max(0, fh - logo_h)

    # If logo has alpha channel
    if logo_resized.shape[2] == 4:
        alpha = logo_resized[:, :, 3] / 255.0
        for c in range(3):
            frame[y:y+logo_h, x:x+logo_w, c] = (alpha * logo_resized[:, :, c] +
                                               (1 - alpha) * frame[y:y+logo_h, x:x+logo_w, c])
    else:
        # simple overlay without alpha
        frame[y:y+logo_h, x:x+logo_w] = logo_resized[:, :, :3]

    return frame

def draw_record_indicator(frame, is_recording, start_time=None):
    if not is_recording:
        return frame

    overlay = frame.copy()
    h, w = frame.shape[:2]

    # Red circle
    cv2.circle(overlay, (30, 30), 12, (0, 0, 255), -1)

    # Text REC
    cv2.putText(
        overlay, "REC", (55, 37),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0, (0, 0, 255), 2, cv2.LINE_AA
    )

    return overlay


# -------------------------
# Main
# -------------------------
def main():
    # Ensure folders exist
    os.makedirs("input", exist_ok=True)
    os.makedirs("assets", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    cap = cv2.VideoCapture(INPUT_PATH)
    if not cap.isOpened():
        print(f"[ERROR] Gagal membuka video: {INPUT_PATH}")
        return

    # Metadata
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps is None or fps == 0:
        fps = 30.0
    delay = int(1000 / fps)

    # Prepare logo
    logo_img = safe_imread(LOGO_PATH)

    # VideoWriter setup (create on demand)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = None
    is_recording = False
    record_start_time = None

    # Effects state
    effect_gray = False
    effect_blur = False
    effect_flip = False
    effect_text = False
    effect_logo = False

    print(f"INFO: input={INPUT_PATH}, fps={fps:.2f}, size=({width}x{height}), frames={frame_count}")
    print("""
=== MENU ===
(klik jendela video lalu tekan tombol)
[1] Toggle Grayscale
[2] Toggle Blur
[3] Toggle Flip Horizontal
[4] Toggle Text Watermark
[5] Toggle Logo Overlay
[0] Reset Semua Efek
[s] Start Recording (simpan ke output/hasil.mp4)
[x] Stop Recording & Save
[q] Quit
    """)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        processed = frame.copy()

        # apply effects by state
        if effect_gray:
            processed = to_gray(processed)
        if effect_blur:
            # if grayscale present then processed may be single-channel
            if len(processed.shape) == 2:
                # convert to BGR, blur, convert back if required
                tmp = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
                tmp = to_blur(tmp)
                processed = cv2.cvtColor(tmp, cv2.COLOR_BGR2GRAY)
            else:
                processed = to_blur(processed)
        if effect_flip:
            processed = to_flip(processed)
        # ensure BGR for overlays/writer
        if len(processed.shape) == 2:
            processed_bgr = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        else:
            processed_bgr = processed

        if effect_text:
            processed_bgr = apply_text_watermark(processed_bgr, text=WATERMARK_TEXT)

        if effect_logo:
            processed_bgr = overlay_logo(processed_bgr, logo_img, pos=LOGO_POS, scale=LOGO_SCALE)

        # draw recording indicator overlay (on display only)
        display_frame = processed_bgr.copy()
        display_frame = draw_record_indicator(display_frame, is_recording, record_start_time)

        cv2.imshow("TPM - Preview", display_frame)

        # start writer lazily when recording starts
        if is_recording:
            if writer is None:
                writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps, (width, height))
            # write processed frames (BGR)
            writer.write(processed_bgr)

        key = cv2.waitKey(delay) & 0xFF

        if key == ord("1"):
            effect_gray = not effect_gray
            print(f"[STATE] Grayscale = {effect_gray}")
        elif key == ord("2"):
            effect_blur = not effect_blur
            print(f"[STATE] Blur = {effect_blur}")
        elif key == ord("3"):
            effect_flip = not effect_flip
            print(f"[STATE] Flip = {effect_flip}")
        elif key == ord("4"):
            effect_text = not effect_text
            print(f"[STATE] Watermark Text = {effect_text}")
        elif key == ord("5"):
            effect_logo = not effect_logo
            print(f"[STATE] Logo Overlay = {effect_logo}")
        elif key == ord("0"):
            effect_gray = effect_blur = effect_flip = effect_text = effect_logo = False
            print("[STATE] Semua efek di-reset.")
        elif key == ord("s"):
            if not is_recording:
                is_recording = True
                record_start_time = time.time()
                print("[REC] Mulai merekam ke:", OUTPUT_PATH)
            else:
                print("[REC] Sudah merekam.")
        elif key == ord("x"):
            if is_recording:
                is_recording = False
                record_start_time = None
                if writer is not None:
                    writer.release()
                    writer = None
                print("[REC] Perekaman dihentikan. File tersimpan:", OUTPUT_PATH)
            else:
                print("[REC] Tidak sedang merekam.")
        elif key == ord("q"):
            print("Keluar program.")
            break
        # else: ignore

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
