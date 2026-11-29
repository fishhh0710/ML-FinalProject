"""把卡牌 PDF 切成一張張 PNG，給電腦版模擬遊戲用。

用法：
  python sim_game/extract_cards.py "C:/path/卡牌.pdf"
輸出到 sim_game/assets/cards/<card_id>.png 和 cards.json（牌號、中文名、類別）。
PDF 每一列是一對牌（左 _1、右 _2），版面順序寫在 PAGES。
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf

# 每頁由上到下的牌名（英文 id, 中文, 類別）；None = 空白牌
PAGES = [
    [("car", "汽車", "vehicle"), ("bus", "公車", "vehicle"),
     ("train", "火車", "vehicle"), ("airplane", "飛機", "vehicle")],
    [("bicycle", "腳踏車", "vehicle"), ("boat", "船", "vehicle"),
     ("helicopter", "直升機", "vehicle"), None],
    [("kangaroo", "袋鼠", "animal"), ("koala", "無尾熊", "animal"),
     ("frog", "青蛙", "animal"), ("monkey", "猴子", "animal")],
    [("pig", "豬", "animal"), ("elephant", "大象", "animal"),
     ("lion", "獅子", "animal"), ("zebra", "斑馬", "animal")],
    [("lemon", "檸檬", "fruit"), ("grape", "葡萄", "fruit"),
     ("watermelon", "西瓜", "fruit"), ("banana", "香蕉", "fruit")],
    [("pomegranate", "石榴", "fruit"), ("melon", "香瓜", "fruit"),
     ("orange", "橘子", "fruit"), ("berry", "莓果", "fruit")],
    [("kiwi", "奇異果", "fruit")],
]
OUT_DIR = Path(__file__).resolve().parent / "assets" / "cards"


def find_cards(img):
    """回傳頁面上卡片外框 (x, y, w, h)，依列、再依左右排序。"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    page_area = img.shape[0] * img.shape[1]
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 0.03 * page_area < w * h < 0.2 * page_area and 1.3 < w / h < 2.0:
            boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: (b[1], b[0]))
    rows = []
    for b in boxes:
        if rows and abs(rows[-1][0][1] - b[1]) < b[3] * 0.5:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b[0]) for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = []
    doc = pymupdf.open(args.pdf)
    for page_no, names in enumerate(PAGES):
        pix = doc[page_no].get_pixmap(dpi=args.dpi)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
        rows = find_cards(img)
        for row_boxes, entry in zip(rows, names):
            if entry is None:
                continue
            if len(row_boxes) != 2:
                raise SystemExit(f"第 {page_no + 1} 頁 {entry[0]} 找到 {len(row_boxes)} 張，預期 2 張")
            for i, (x, y, w, h) in enumerate(row_boxes, start=1):
                card_id = f"{entry[0]}_{i}"
                crop = img[y + 3:y + h - 3, x + 3:x + w - 3]
                ok, buf = cv2.imencode(".png", crop)  # imencode 避開非 ASCII 路徑問題
                (OUT_DIR / f"{card_id}.png").write_bytes(buf.tobytes())
                catalog.append({"card_id": card_id, "kind": entry[0],
                                "name_zh": entry[1], "category": entry[2]})
    (OUT_DIR / "cards.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"輸出 {len(catalog)} 張牌到 {OUT_DIR}")


if __name__ == "__main__":
    main()
