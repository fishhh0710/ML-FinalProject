"""Real-time two-card memory game scoreboard for the physical board."""

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


CARD_LABELS = {
    # Fruits
    "banana": ("香蕉", "Banana", "#c88a18"),
    "grape": ("葡萄", "Grape", "#7149a8"),
    "lemon": ("檸檬", "Lemon", "#9c8d14"),
    "watermelon": ("西瓜", "Watermelon", "#267d53"),
    "pomegranate": ("石榴", "Pomegranate", "#b93d47"),
    "melon": ("香瓜", "Melon", "#b8861e"),
    "orange": ("橘子", "Orange", "#cb611c"),
    "berry": ("莓果", "Berry", "#b53663"),
    "kiwi": ("奇異果", "Kiwi", "#548c2c"),
    # Vehicles
    "car": ("汽車", "Car", "#c24136"),
    "bus": ("公車", "Bus", "#b88212"),
    "train": ("火車", "Train", "#b85525"),
    "airplane": ("飛機", "Airplane", "#2f66ad"),
    "bicycle": ("腳踏車", "Bicycle", "#2c7d4b"),
    "boat": ("船", "Boat", "#217b8e"),
    "helicopter": ("直升機", "Helicopter", "#a63d69"),
    # Animals
    "kangaroo": ("袋鼠", "Kangaroo", "#a85c2b"),
    "koala": ("無尾熊", "Koala", "#566a7f"),
    "frog": ("青蛙", "Frog", "#2e7f48"),
    "monkey": ("猴子", "Monkey", "#8f592c"),
    "pig": ("豬", "Pig", "#b85478"),
    "elephant": ("大象", "Elephant", "#376ca6"),
    "lion": ("獅子", "Lion", "#b67418"),
    "zebra": ("斑馬", "Zebra", "#4c5561"),
}
FRUIT_LABELS = CARD_LABELS
PANEL_WIDTH, PANEL_HEIGHT = 494, 682


@dataclass
class CardFace:
    slot: str
    card_id: str
    thumbnail: Image.Image | None

    @property
    def fruit(self):
        return self.card_id.rsplit("_", 1)[0]


@dataclass
class Turn:
    number: int
    first: CardFace
    second: CardFace
    matched: bool
    time_ms: int


class MemoryGame:
    def __init__(self, slots):
        self.goal = slots // 2
        self.matched_slots = set()
        self.awaiting_face_down = set()
        self.selection = []
        self.completed = deque(maxlen=4)
        self.turns = 0
        self.revision = 0
        self.active_prompt = ""
        self.prompt_reason = ""
        self.prompt_until_turn = 0

    def set_prompt(self, text, reason="", hold_turns=2):
        self.active_prompt = text
        self.prompt_reason = reason
        self.prompt_until_turn = self.turns + hold_turns
        self.revision += 1

    def clear_prompt(self):
        if self.active_prompt:
            self.active_prompt = ""
            self.prompt_reason = ""
            self.revision += 1

    @property
    def pairs(self):
        return len(self.matched_slots) // 2

    @property
    def finished(self):
        return self.pairs >= self.goal

    def update(self, events, ms, frame, visible_cards):
        for event, slot, card_id, _ in events:
            if self.finished:
                break
            if event == "flip_down":
                if slot in self.awaiting_face_down:
                    self.awaiting_face_down.remove(slot)
                    if not self.awaiting_face_down:
                        self.selection.clear()
                    self.revision += 1
                elif len(self.selection) == 1 and self.selection[0].slot == slot:
                    self.selection.clear()
                    self.revision += 1
                continue
            if event != "flip_up" or slot in self.matched_slots:
                continue
            if self.awaiting_face_down:
                self.awaiting_face_down.add(slot)
                continue
            if any(face.slot == slot for face in self.selection):
                continue
            if len(self.selection) == 2:
                self.selection.clear()
            face = CardFace(slot, card_id, card_thumbnail(frame, card_id, visible_cards))
            self.selection.append(face)
            self.revision += 1
            if len(self.selection) == 1:
                continue
            first, second = self.selection
            self.turns += 1
            if self.active_prompt and self.turns >= self.prompt_until_turn:
                self.active_prompt = ""
                self.prompt_reason = ""
            matched = first.fruit == second.fruit
            self.completed.appendleft(Turn(self.turns, first, second, matched, ms))
            if matched:
                self.matched_slots.update((first.slot, second.slot))
                if self.active_prompt:
                    self.active_prompt = ""
                    self.prompt_reason = ""
            else:
                self.awaiting_face_down.update((first.slot, second.slot))


def card_thumbnail(frame, card_id, visible_cards):
    card = next((item for item in visible_cards if item["card_id"] == card_id), None)
    if card is None:
        return None
    corners = np.float32(card["corners_px"])
    if (not np.isfinite(corners).all() or np.any(corners < 0)
            or np.any(corners >= [frame.shape[1], frame.shape[0]])):
        return None
    target = np.float32([[0, 0], [131, 0], [131, 181], [0, 181]])
    transform = cv2.getPerspectiveTransform(corners, target)
    crop = cv2.warpPerspective(frame, transform, (132, 182))
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


class GamePanel:
    def __init__(self, game):
        self.game = game
        font_root = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        self.regular = font_root / "msjh.ttc"
        self.bold = font_root / "msjhbd.ttc"
        self.zh = self.regular.is_file()
        self.cached_revision = -1
        self.panel = None

    def text(self, zh, en):
        return zh if self.zh else en

    @lru_cache(maxsize=32)
    def font(self, size, strong):
        if self.zh:
            path = self.bold if strong and self.bold.is_file() else self.regular
        else:
            path = "DejaVuSans-Bold.ttf" if strong else "DejaVuSans.ttf"
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            return ImageFont.load_default(size=size)

    def render(self, frame):
        if self.cached_revision != self.game.revision:
            self.panel = self.build_panel()
            self.cached_revision = self.game.revision
        height, width = frame.shape[:2]
        ratio = min(1.0, 860 / width, PANEL_HEIGHT / height)
        camera = cv2.resize(frame, (round(width * ratio), round(height * ratio)))
        canvas = np.full((PANEL_HEIGHT, camera.shape[1] + PANEL_WIDTH, 3), (32, 32, 32), dtype=np.uint8)
        top = (PANEL_HEIGHT - camera.shape[0]) // 2
        canvas[top:top + camera.shape[0], :camera.shape[1]] = camera
        canvas[:, camera.shape[1]:] = self.panel
        cv2.line(canvas, (camera.shape[1], 0), (camera.shape[1], PANEL_HEIGHT - 1), (200, 196, 188), 1)
        return canvas

    def build_panel(self):
        game = self.game
        panel = Image.new("RGB", (PANEL_WIDTH, PANEL_HEIGHT), "#f5f4f0")
        draw = ImageDraw.Draw(panel)

        def label(x, y, text, size=16, color="#1f2328", strong=False):
            draw.text((x, y), text, font=self.font(size, strong), fill=color)

        def fruit_name(face):
            zh, en, color = CARD_LABELS.get(face.fruit, (face.fruit, face.fruit, "#3b434d"))
            return self.text(zh, en), color

        def wrap_text(text, font, max_width):
            lines, current = [], ""
            for ch in text:
                candidate = current + ch
                if draw.textlength(candidate, font=font) <= max_width or not current:
                    current = candidate
                else:
                    lines.append(current)
                    current = ch
            if current:
                lines.append(current)
            return lines

        # Header
        label(24, 24, self.text("記憶配對", "Memory Match"), 28, "#1f2328", True)
        score_text = f"{game.pairs} / {game.goal} " + self.text("對", "pairs")
        score_font = self.font(20, True)
        score_w = draw.textlength(score_text, font=score_font)
        draw.text((469 - score_w, 30), score_text, font=score_font, fill="#2d7a56")

        draw.rectangle((24, 72, 469, 77), fill="#e2dfd8")
        if game.pairs:
            draw.rectangle((24, 72, 24 + round(445 * game.pairs / game.goal), 77), fill="#2d7a56")

        if game.finished:
            status = self.text("全部配對完成", "All pairs matched")
            round_number = game.turns
        elif game.awaiting_face_down:
            status = self.text("配對未成功，請把牌蓋回去", "No match. Turn the open cards back.")
            round_number = game.turns
        elif len(game.selection) == 2:
            status = self.text("配對成功，可翻下一組", "Match! Ready for the next turn.")
            round_number = game.turns
        elif game.selection:
            status = self.text("等待翻第二張牌", "Waiting for the second card")
            round_number = game.turns + 1
        else:
            status = self.text("等待翻第一張牌", "Waiting for the first card")
            round_number = game.turns + 1
        label(24, 94, self.text(f"第 {round_number:02} 回合", f"Turn {round_number:02}"), 20, "#1f2328", True)
        label(24, 126, status, 15, "#5c646d")

        # Current 2 cards
        for i, left in enumerate((24, 252)):
            right = left + 217
            face = game.selection[i] if i < len(game.selection) else None
            draw.rounded_rectangle((left, 160, right, 376), radius=6, fill="#ffffff",
                                   outline="#d6d2c9", width=1)
            label(left + 14, 172, self.text(f"第 {i + 1} 張", f"Card {i + 1}"), 13, "#6e7680")
            if face:
                name, accent = fruit_name(face)
                slot_font = self.font(13, False)
                slot_w = draw.textlength(face.slot, font=slot_font)
                draw.text((right - 14 - slot_w, 172), face.slot, font=slot_font, fill="#6e7680")
                if face.thumbnail:
                    thumb = ImageOps.contain(face.thumbnail, (116, 134))
                    panel.paste(thumb, (left + (217 - thumb.width) // 2, 200))
                else:
                    draw.rounded_rectangle((left + 76, 224, left + 141, 289), radius=8, fill=accent)
                label(left + 14, 342, name, 19, "#1f2328", True)
            else:
                draw.rounded_rectangle((left + 68, 206, left + 149, 318), radius=4,
                                       fill="#eceae4", outline="#dad6cd", width=1)
                label(left + 101, 242, "?", 28, "#8e96a0", True)
                label(left + 14, 342, self.text("未翻開", "Face down"), 16, "#858d96")

        # Optional Scenario 3 hint callout (clean paper callout with left bar)
        if game.active_prompt:
            draw.rounded_rectangle((24, 392, 469, 488), radius=5, fill="#fff8e7",
                                   outline="#e6d2a4", width=1)
            draw.rectangle((24, 392, 29, 488), fill="#c97a16")
            label(40, 400, self.text("提示", "Hint"), 14, "#9c5c0c", True)
            prompt_font = self.font(15, False)
            lines = wrap_text(game.active_prompt, prompt_font, 412)
            for idx, line in enumerate(lines[:3]):
                draw.text((40, 423 + idx * 20), line, font=prompt_font, fill="#2f2414")
            turns_title_y = 504
            turns_start_y = 540
            max_turns_shown = 2
        else:
            turns_title_y = 398
            turns_start_y = 434
            max_turns_shown = 4

        label(24, turns_title_y, self.text("回合紀錄", "Recent turns"), 19, "#1f2328", True)
        if not game.completed:
            label(24, turns_start_y + 10, self.text("翻開兩張牌後會顯示紀錄", "Results appear after two flips."), 14, "#747c85")
        for i, turn in enumerate(list(game.completed)[:max_turns_shown]):
            y = turns_start_y + i * 44
            a, _ = fruit_name(turn.first)
            b, _ = fruit_name(turn.second)
            draw.rounded_rectangle((24, y, 469, y + 38), radius=4, fill="#ffffff",
                                   outline="#e2dfd8", width=1)
            label(34, y + 8, f"{turn.number:02}", 14, "#6e7680", True)
            label(66, y + 8, f"{a} {turn.first.slot}  /  {b} {turn.second.slot}", 15, "#1f2328")
            verdict = self.text("配對成功", "Match") if turn.matched else self.text("未配對", "No match")
            v_color = "#246b48" if turn.matched else "#b84434"
            v_font = self.font(14, True)
            v_w = draw.textlength(verdict, font=v_font)
            draw.text((406 - v_w, y + 9), verdict, font=v_font, fill=v_color)
            time_text = f"{turn.time_ms / 1000:.1f}s"
            t_font = self.font(13, False)
            t_w = draw.textlength(time_text, font=t_font)
            draw.text((458 - t_w, y + 10), time_text, font=t_font, fill="#6e7680")

        draw.line((24, 642, 469, 642), fill="#dedad1", width=1)
        label(24, 652, self.text("D 切換事件除錯　 Q / Esc 結束", "D  Event debug   /   Q or Esc  Quit"), 13, "#6e7680")
        return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)
