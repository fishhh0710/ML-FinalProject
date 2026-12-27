import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

OUT_PATH = r"G:\My Drive\school\ML\FinalProject\report_neurips\figures\fig0_teaser.png"
HEIC_PATH = r"G:\My Drive\Ml\IMG_0767.HEIC"
FALLBACK_VID = r"G:\My Drive\Ml\clips_雙視角\01_正常玩.mp4"
DEMO_VID = r"G:\My Drive\Ml\demo剪輯\04_情境3_一直翻同一張.mp4"


def load_panel_a():
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
        img = Image.open(HEIC_PATH).convert("RGB")
        arr = np.array(img)
        h, w = arr.shape[:2]
        # Crop out excess upper pegboard; keep overhead camera mount, 4x4 cards, and live laptop
        y0, y1 = int(h * 0.20), int(h * 0.99)
        x0, x1 = int(w * 0.01), int(w * 0.99)
        return arr[y0:y1, x0:x1]
    except Exception as e:
        print("HEIC fallback:", e)
        cap = cv2.VideoCapture(FALLBACK_VID)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * 0.5))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError("Could not load Panel A")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def load_panel_b():
    cap = cv2.VideoCapture(DEMO_VID)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    best_frame = None
    best_score = -1.0
    # Scan 55% to 92% of the clip for the frame where the yellow Scenario 3 hint banner is active
    for frac in np.linspace(0.55, 0.92, 25):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
        ret, frame = cap.read()
        if not ret:
            continue
        h, w = frame.shape[:2]
        # Bottom-left region where the yellow prompt card appears
        roi = frame[int(h * 0.72):int(h * 0.95), int(w * 0.02):int(w * 0.62)]
        b, g, r = roi[:, :, 0].astype(float), roi[:, :, 1].astype(float), roi[:, :, 2].astype(float)
        yellow_mask = (r > 190) & (g > 165) & (b < 110)
        score = float(yellow_mask.mean())
        if score > best_score:
            best_score = score
            best_frame = frame
    cap.release()
    if best_frame is None:
        raise RuntimeError("Could not load Panel B")
    return cv2.cvtColor(best_frame, cv2.COLOR_BGR2RGB)


def main():
    panel_a = load_panel_a()
    panel_b = load_panel_b()

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=300)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.03, wspace=0.035)

    titles = [
        "(a) Physical Tabletop Rig & 16-Card Duplex Deck",
        "(b) Real-Time Vision Overlay & Scaffolding Hint",
    ]
    for ax, img, title in zip(axes, [panel_a, panel_b], titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8, color="#1a1a1a")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(1.0)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
