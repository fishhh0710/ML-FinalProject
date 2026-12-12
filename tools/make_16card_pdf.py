"""Generate a 4-page A4 duplex-aligned 16-card PDF with front & back AprilTags.

Selected 8 cross-category pairs (16 cards) from 卡牌.pdf:
  Page 1 (cards 0..7):  car (vehicle), bus (vehicle), airplane (vehicle), frog (animal)
  Page 2 (cards 8..15): elephant (animal), lion (animal), orange (fruit), kiwi (fruit)

Front tag IDs: 24-27, 32-35, 36-43, 48-51, 72-75, 84-91 (zero overlap with 0-15)
Back  tag IDs: 100-131 (two unique tag36h11 markers per card: top-left & bottom-right)

Duplex layout (Flip on Long Edge / 長邊翻轉):
  Page 1: Front 1   -> Page 2: Back 1 (columns mirrored: left <-> right)
  Page 3: Front 2   -> Page 4: Back 2 (columns mirrored: left <-> right)

Usage:
  python tools/make_16card_pdf.py
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SRC = REPO_ROOT.parent / "卡牌.pdf"
DEFAULT_OUT_PDF = REPO_ROOT.parent / "卡牌_16張雙面含背面AprilTag.pdf"
DEFAULT_OUT_DECK = REPO_ROOT / "decks" / "deck16_mixed.json"

# (src_page_0idx, src_row_0idx, kind, name_zh, category)
SELECTED_PAIRS = [
    # Front Page 1
    (0, 0, "car", "汽車", "vehicle"),
    (0, 1, "bus", "公車", "vehicle"),
    (0, 3, "airplane", "飛機", "vehicle"),
    (2, 2, "frog", "青蛙", "animal"),
    # Front Page 2
    (3, 1, "elephant", "大象", "animal"),
    (3, 2, "lion", "獅子", "animal"),
    (5, 2, "orange", "橘子", "fruit"),
    (6, 0, "kiwi", "奇異果", "fruit"),
]

# A4 geometry in PDF points (72 pt = 1 inch)
PAGE_W = 595.28
PAGE_H = 841.89
CARD_W = 252.0
CARD_H = 154.0
MARGIN_X = 34.0
MARGIN_Y = 58.0
COL_X = (MARGIN_X, PAGE_W - MARGIN_X - CARD_W)  # [34.0, 309.28] -> symmetric!
ROW_GAP = (PAGE_H - 2 * MARGIN_Y - 4 * CARD_H) / 3.0
ROW_Y = tuple(MARGIN_Y + r * (CARD_H + ROW_GAP) for r in range(4))

BACK_TAG_START_ID = 100
BACK_TAG_BOX_PT = 42.0  # 200px marker + 25px quiet zone on each side -> ~33.6pt marker
BACK_TAG_MARGIN_X = 12.0
BACK_TAG_MARGIN_Y = 10.0


def find_card_rows(bgr: np.ndarray):
    """Locate card bounding boxes on a rendered source PDF page, grouped by row."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = bgr.shape[0] * bgr.shape[1]
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if 0.03 * area < w * h < 0.20 * area and 1.3 < w / h < 2.0:
            boxes.append((x, y, w, h))
    boxes.sort(key=lambda b: (b[1], b[0]))
    rows = []
    for b in boxes:
        if rows and abs(rows[-1][0][1] - b[1]) < b[3] * 0.5:
            rows[-1].append(b)
        else:
            rows.append([b])
    return [sorted(r, key=lambda b: b[0]) for r in rows]


def encode_png(bgr_or_gray: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr_or_gray)
    if not ok:
        raise RuntimeError("Failed to encode PNG image.")
    return buf.tobytes()


def make_back_tag_png(dictionary, tag_id: int, marker_px: int = 200, pad_px: int = 25) -> bytes:
    """Render a crisp binary AprilTag with white quiet zone."""
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, marker_px)
    padded = cv2.copyMakeBorder(marker, pad_px, pad_px, pad_px, pad_px,
                                cv2.BORDER_CONSTANT, value=255)
    return encode_png(padded)


def extract_selected_cards(src_pdf: Path, dpi: int = 300):
    """Extract the 16 selected card front images from source PDF."""
    doc = pymupdf.open(str(src_pdf))
    page_cache = {}
    cards = []
    try:
        for pair_idx, (src_page, src_row, kind, name_zh, category) in enumerate(SELECTED_PAIRS):
            if src_page not in page_cache:
                pix = doc[src_page].get_pixmap(dpi=dpi)
                arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
                page_cache[src_page] = (bgr, find_card_rows(bgr))
            bgr, rows = page_cache[src_page]
            if src_row >= len(rows) or len(rows[src_row]) != 2:
                raise RuntimeError(f"Page {src_page + 1} row {src_row + 1} ({kind}) expected 2 cards.")
            for col_idx, (x, y, w, h) in enumerate(rows[src_row]):
                trim = max(2, round(dpi / 75))
                crop = bgr[y + trim:y + h - trim, x + trim:x + w - trim]
                card_idx = pair_idx * 2 + col_idx
                cards.append({
                    "index": card_idx,
                    "card_id": f"{kind}_{col_idx + 1}",
                    "kind": kind,
                    "name_zh": name_zh,
                    "category": category,
                    "front_png": encode_png(crop),
                    "back_tag_ids": [BACK_TAG_START_ID + 2 * card_idx,
                                     BACK_TAG_START_ID + 2 * card_idx + 1],
                })
    finally:
        doc.close()
    return cards


def build_duplex_pdf(cards, out_pdf: Path):
    """Build 4-page A4 duplex-aligned PDF: Front1, Back1, Front2, Back2."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    out_doc = pymupdf.open()

    for half in range(2):
        chunk = cards[half * 8:(half + 1) * 8]

        # Front page
        front_page = out_doc.new_page(width=PAGE_W, height=PAGE_H)
        for i, card in enumerate(chunk):
            r, c = divmod(i, 2)
            rect = pymupdf.Rect(COL_X[c], ROW_Y[r], COL_X[c] + CARD_W, ROW_Y[r] + CARD_H)
            front_page.insert_image(rect, stream=card["front_png"], keep_proportion=False)
            front_page.draw_rect(rect, color=(0.15, 0.15, 0.15), width=0.8)

        # Back page (mirrored horizontally for long-edge duplex printing: col -> 1 - col)
        back_page = out_doc.new_page(width=PAGE_W, height=PAGE_H)
        for i, card in enumerate(chunk):
            r, c = divmod(i, 2)
            mc = 1 - c
            x0, y0 = COL_X[mc], ROW_Y[r]
            rect = pymupdf.Rect(x0, y0, x0 + CARD_W, y0 + CARD_H)
            back_page.draw_rect(rect, color=(0.25, 0.25, 0.25), fill=(1, 1, 1), width=0.75)

            tl_id, br_id = card["back_tag_ids"]
            tl_rect = pymupdf.Rect(
                x0 + BACK_TAG_MARGIN_X,
                y0 + BACK_TAG_MARGIN_Y,
                x0 + BACK_TAG_MARGIN_X + BACK_TAG_BOX_PT,
                y0 + BACK_TAG_MARGIN_Y + BACK_TAG_BOX_PT,
            )
            br_rect = pymupdf.Rect(
                x0 + CARD_W - BACK_TAG_MARGIN_X - BACK_TAG_BOX_PT,
                y0 + CARD_H - BACK_TAG_MARGIN_Y - BACK_TAG_BOX_PT,
                x0 + CARD_W - BACK_TAG_MARGIN_X,
                y0 + CARD_H - BACK_TAG_MARGIN_Y,
            )
            back_page.insert_image(tl_rect, stream=make_back_tag_png(dictionary, tl_id), keep_proportion=True)
            back_page.insert_image(br_rect, stream=make_back_tag_png(dictionary, br_id), keep_proportion=True)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_doc.save(str(out_pdf), deflate=True)
    out_doc.close()


def verify_and_extract_templates(cards, pdf_path: Path, verify_dpi: int = 150) -> dict:
    """Re-open generated PDF, verify all front/back tags, and extract reference templates."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
    doc = pymupdf.open(str(pdf_path))
    scale = verify_dpi / 72.0
    w_px = round(CARD_W * scale, 2)
    h_px = round(CARD_H * scale, 2)
    outline = [[0.0, 0.0], [w_px, 0.0], [w_px, h_px], [0.0, h_px]]

    seen_front_ids = set()
    seen_back_ids = set()
    deck_entries = []

    try:
        if len(doc) != 4:
            raise RuntimeError(f"Expected 4 pages in {pdf_path}, got {len(doc)}")

        for half in range(2):
            front_pix = doc[half * 2].get_pixmap(dpi=verify_dpi)
            front_arr = np.frombuffer(front_pix.samples, np.uint8).reshape(
                front_pix.height, front_pix.width, front_pix.n)
            front_gray = cv2.cvtColor(front_arr, cv2.COLOR_RGB2GRAY)

            back_pix = doc[half * 2 + 1].get_pixmap(dpi=verify_dpi)
            back_arr = np.frombuffer(back_pix.samples, np.uint8).reshape(
                back_pix.height, back_pix.width, back_pix.n)
            back_gray = cv2.cvtColor(back_arr, cv2.COLOR_RGB2GRAY)

            f_corners, f_ids, _ = detector.detectMarkers(front_gray)
            b_corners, b_ids, _ = detector.detectMarkers(back_gray)
            if f_ids is None or b_ids is None:
                raise RuntimeError(f"Tag detection failed on half {half + 1}")

            f_list = [(int(tid), c[0]) for tid, c in zip(f_ids.flatten(), f_corners)]
            b_list = [(int(tid), c[0]) for tid, c in zip(b_ids.flatten(), b_corners)]

            chunk = cards[half * 8:(half + 1) * 8]
            for i, card in enumerate(chunk):
                r, c = divmod(i, 2)
                mc = 1 - c
                fx0, fy0 = COL_X[c] * scale, ROW_Y[r] * scale
                bx0, by0 = COL_X[mc] * scale, ROW_Y[r] * scale

                front_templates = {}
                for tid, pts in f_list:
                    cx, cy = pts.mean(axis=0)
                    if fx0 <= cx <= fx0 + w_px and fy0 <= cy <= fy0 + h_px:
                        if tid in seen_front_ids:
                            raise RuntimeError(f"Duplicate front tag {tid}")
                        seen_front_ids.add(tid)
                        local_pts = (pts - [fx0, fy0]).round(2).tolist()
                        front_templates[str(tid)] = local_pts

                back_templates = {}
                for tid, pts in b_list:
                    cx, cy = pts.mean(axis=0)
                    if bx0 <= cx <= bx0 + w_px and by0 <= cy <= by0 + h_px:
                        if tid in seen_back_ids:
                            raise RuntimeError(f"Duplicate back tag {tid}")
                        seen_back_ids.add(tid)
                        local_pts = (pts - [bx0, by0]).round(2).tolist()
                        back_templates[str(tid)] = local_pts

                if len(front_templates) != 2:
                    raise RuntimeError(
                        f"{card['card_id']} front expected 2 tags, got {list(front_templates)}")
                if sorted(int(k) for k in back_templates) != sorted(card["back_tag_ids"]):
                    raise RuntimeError(
                        f"{card['card_id']} back expected {card['back_tag_ids']}, got {list(back_templates)}")
                if any(0 <= int(k) <= 15 for k in front_templates):
                    raise RuntimeError(f"{card['card_id']} collides with legacy tag IDs 0-15")

                deck_entries.append({
                    "card_id": card["card_id"],
                    "kind": card["kind"],
                    "name_zh": card["name_zh"],
                    "category": card["category"],
                    "outline_px": outline,
                    "front_tags": front_templates,
                    "back_tags": back_templates,
                    "print_page_front": half * 2 + 1,
                    "print_page_back": half * 2 + 2,
                    "print_row": r + 1,
                    "print_col_front": c + 1,
                    "print_col_back": mc + 1,
                })
    finally:
        doc.close()

    if len(seen_front_ids) != 32 or len(seen_back_ids) != 32:
        raise RuntimeError(
            f"Expected 32 front + 32 back unique tags, got {len(seen_front_ids)} + {len(seen_back_ids)}")

    return {
        "name": "deck16_mixed",
        "tag_family": "tag36h11",
        "reference_dpi": verify_dpi,
        "card_size_pt": [CARD_W, CARD_H],
        "cards": deck_entries,
    }


def main():
    ap = argparse.ArgumentParser(description="Generate 16-card duplex PDF with back AprilTags.")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC, help="Source 卡牌.pdf path")
    ap.add_argument("--out-pdf", type=Path, default=DEFAULT_OUT_PDF, help="Output duplex PDF path")
    ap.add_argument("--out-deck", type=Path, default=DEFAULT_OUT_DECK, help="Output deck JSON path")
    ap.add_argument("--dpi", type=int, default=300, help="Extraction DPI from source PDF")
    args = ap.parse_args()

    cards = extract_selected_cards(args.src, dpi=args.dpi)
    build_duplex_pdf(cards, args.out_pdf)
    deck_data = verify_and_extract_templates(cards, args.out_pdf)

    args.out_deck.parent.mkdir(parents=True, exist_ok=True)
    args.out_deck.write_text(json.dumps(deck_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Generated duplex PDF: {args.out_pdf}")
    print(f"Saved deck config:    {args.out_deck}")
    print("Card & AprilTag mapping (16 cards, 32 front tags + 32 back tags):")
    for c in deck_data["cards"]:
        f_ids = sorted(int(k) for k in c["front_tags"])
        b_ids = sorted(int(k) for k in c["back_tags"])
        print(f"  {c['card_id']:<12} ({c['name_zh']})  front={f_ids}  back={b_ids}  "
              f"P{c['print_page_front']} R{c['print_row']}C{c['print_col_front']} -> "
              f"P{c['print_page_back']} R{c['print_row']}C{c['print_col_back']}")


if __name__ == "__main__":
    main()
