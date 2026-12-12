"""電腦版翻牌模擬。開始畫面選模式：

  自行遊玩：單純玩，不存任何資料。
  模擬情境：先選要演的情境，整局照那個情境玩，結束時存到
            data/sim/<情境>/<玩家>_<時間>/（timeline.csv、labels.csv、meta.json）。

操作：點白背翻牌，一回合兩張；失配要把兩張點回去蓋好才能繼續。
      滑鼠停在牌上 ≥ 0.4 秒 = 手指指著那張（記成 point_start / point_end）。
      Esc 或關視窗 = 提早結束這局（模擬情境至少翻完一回合才存檔）。

即時提示（開始畫面勾選，預設開）：情境①②③ 在本機判斷（live_prompts.py），情境④ 由語音模組
      判斷；成立時狀態列下方跳出黃色提示。提示也記進 timeline.csv（event = prompt_<情境>）。
語音（開始畫面勾選）：遊戲自己開麥克風、跑 Whisper（local_speech.py），不用另外開伺服器。
      聽到的牌名會顯示在狀態列，模擬情境另存 speech.csv。
      想改用另外開的語音伺服器（例如用它的網頁打字代替說話）就加 --speech-url。

用法（在專案根目錄）：
  python sim_game/app.py
  python sim_game/app.py --out D:/our_data --zoom 0.9
  python sim_game/app.py --speech-url http://127.0.0.1:8000   # 改用另外開的語音伺服器
"""
import argparse
import random
import re
import sys
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageTk

import game
import storage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 根目錄的共用模組
from live_prompts import LivePrompter, timeline_row  # noqa: E402
from local_speech import open_speech, preload  # noqa: E402

BG, BAR, FONT = "#3b3b3b", "#222", "Microsoft JhengHei"
CARD_W, CARD_H = 210, 128  # 牌的基準大小（100% 縮放時的像素），牌多時自動縮小
DECK_NAMES = {"all": "全部 48 張", "fruit": "水果 18 張", "animal": "動物 16 張",
              "vehicle": "交通工具 14 張", "physical": "實體版 8 張（2×4）",
              "random8": "8 張（2×4，隨機挑 4 組圖）",
              "random16": "16 張（4×4，隨機挑 8 組圖）"}
SCENARIO_COLORS = {"normal": "#2e7d32", "fast": "#c62828", "jumpy": "#6a1b9a",
                   "repeat": "#ef6c00", "no_strategy": "#455a64"}
PROMPT_SHOW_MS = 8000
METER_W, METER_FULL = 120, 0.1  # 音量條寬度（像素）、RMS 到多少算滿格
HEARD_FRESH_S = 3.0  # 剛聽到的句子亮顯幾秒


@dataclass
class Settings:
    player: str = ""
    deck: str = "all"
    record: bool = False
    scenario: str = "normal"
    seed: int = 0
    speech: bool = False
    prompts: bool = True


class StartMenu(tk.Frame):
    def __init__(self, master, settings, on_start, message=""):
        super().__init__(master, bg=BG, padx=40, pady=30)
        self.on_start = on_start
        self.player = tk.StringVar(value=settings.player)
        self.deck = tk.StringVar(value=settings.deck)
        self.record = tk.BooleanVar(value=settings.record)
        self.scenario = tk.StringVar(value=settings.scenario)
        self.speech = tk.BooleanVar(value=settings.speech)
        self.prompts = tk.BooleanVar(value=settings.prompts)

        self._title("翻牌模擬", 20).pack(anchor="w", pady=(0, 16))
        self._title("玩家代號").pack(anchor="w")
        entry = tk.Entry(self, textvariable=self.player, font=(FONT, 13), width=16)
        entry.pack(anchor="w", pady=(2, 14))
        entry.focus_set()

        self._title("牌組").pack(anchor="w")
        for key, name in DECK_NAMES.items():
            self._radio(name, self.deck, key).pack(anchor="w")

        self._title("模式").pack(anchor="w", pady=(14, 0))
        self._radio("自行遊玩（不存資料）", self.record, False, self._sync).pack(anchor="w")
        self._radio("模擬情境（存到資料夾）", self.record, True, self._sync).pack(anchor="w")
        self.scenario_buttons = [self._radio(name, self.scenario, key, indent=28)
                                 for key, name in storage.SCENARIOS.items()]
        for b in self.scenario_buttons:
            b.pack(anchor="w")

        self._title("提示與語音").pack(anchor="w", pady=(14, 0))
        self._check("遊戲中即時提示（情境①②③；情境④要接語音）", self.prompts).pack(anchor="w")
        self._check("開麥克風聽牌名（情境④；第一次要載入語音模型）", self.speech,
                    self._preload).pack(anchor="w")

        self.error = tk.Label(self, text=message, bg=BG, fg="#ffd54f", font=(FONT, 10),
                              justify="left", wraplength=520)
        self.error.pack(anchor="w", pady=(14, 6))
        tk.Button(self, text="開始", font=(FONT, 13, "bold"), width=10,
                  command=self._start).pack(anchor="w")
        master.bind("<Return>", lambda e: self._start())
        self._sync()

    def _title(self, text, size=12):
        return tk.Label(self, text=text, bg=BG, fg="white", font=(FONT, size, "bold"))

    def _check(self, text, var, command=None):
        return tk.Checkbutton(self, text=text, variable=var, command=command, bg=BG, fg="#eee",
                              selectcolor="#555", activebackground=BG, activeforeground="white",
                              font=(FONT, 11))

    def _preload(self):
        if self.speech.get():
            preload()  # 勾的時候就先在背景載 Whisper，開局不用等

    def _radio(self, text, var, value, command=None, indent=0):
        return tk.Radiobutton(self, text=text, variable=var, value=value, command=command,
                              bg=BG, fg="#eee", selectcolor="#555", activebackground=BG,
                              activeforeground="white", font=(FONT, 11), padx=indent)

    def _sync(self):
        state = "normal" if self.record.get() else "disabled"
        for b in self.scenario_buttons:
            b.configure(state=state)

    def _start(self):
        player = re.sub(r"[^\w-]", "", self.player.get().strip())
        if self.record.get() and not player:
            self.error.configure(text="模擬情境要填玩家代號（用在資料夾名稱）")
            return
        self.master.unbind("<Return>")
        self.on_start(Settings(player or "guest", self.deck.get(), self.record.get(),
                               self.scenario.get(), random.randrange(10 ** 6),
                               self.speech.get(), self.prompts.get()))


class BoardView(tk.Frame):
    def __init__(self, master, settings, zoom, on_done, speech_url=None):
        super().__init__(master, bg=BG)
        self.settings, self.on_done = settings, on_done
        self.game = game.MemoryGame(game.Board.deal(settings.deck, settings.seed))
        self.jobs = {}  # 名稱 → after() 排程，結束時取消
        self.closed = False
        self.names = {c["kind"]: c["name_zh"] for c in game.load_catalog()}
        self.link = open_speech(speech_url, clock=self.now) if settings.speech else None
        self.speech_log = []  # 語音模組的事件（不含遊戲自己送出的）
        self.last_heard = ""
        self.sent = 0  # game.events 已處理（送語音、餵即時提示）的數量
        board = self.game.board
        self.prompter = (LivePrompter(board.rows, board.cols, source="sim_game",
                                      speech=settings.speech)
                         if settings.prompts else None)

        size = self._card_size(zoom)
        self.back = ImageTk.PhotoImage(Image.new("RGB", size, "white"))
        self.faces = {card: ImageTk.PhotoImage(Image.open(game.ASSETS / f"{card}.png")
                                               .convert("RGB").resize(size, Image.LANCZOS))
                      for card in self.game.board.layout.values()}
        self._build_board()
        self._build_status_bar()
        master.bind("<Escape>", lambda e: self.close())
        self.t0 = time.perf_counter()
        if self.link:
            board = self.game.board
            self.link.start({"rows": board.rows, "cols": board.cols, "source": "sim_game",
                             "player": settings.player})
        self.refresh()
        self._tick()

    def now(self):
        return time.perf_counter() - self.t0

    # ── 畫面 ──
    def _card_size(self, zoom):
        """基準大小，但整個盤面要塞得進螢幕（扣掉狀態列）。"""
        scale = self.winfo_fpixels("1i") / 96
        self.gap = max(2, round(5 * scale))
        board = self.game.board
        cell = 2 * self.gap + 6
        fit_w = (self.winfo_screenwidth() * 0.96 - 32 * scale) / board.cols - cell
        fit_h = (self.winfo_screenheight() * 0.90 - 120 * scale) / board.rows - cell
        w = min(CARD_W * scale, fit_w, fit_h * CARD_W / CARD_H) * zoom
        return round(w), round(w * CARD_H / CARD_W)

    def _build_board(self):
        grid = tk.Frame(self, bg=BG, padx=16, pady=16)
        grid.pack()
        self.cells = {}
        cols = self.game.board.cols
        for i, slot in enumerate(self.game.board.layout):
            cell = tk.Label(grid, bd=0, highlightthickness=3, compound="center",
                            fg="#d0d0d0", font=("Segoe UI", 9))
            cell.grid(row=i // cols, column=i % cols, padx=self.gap, pady=self.gap)
            cell.bind("<Button-1>", lambda e, s=slot: self._click(s))
            cell.bind("<Enter>", lambda e, s=slot: self.game.hover_enter(s, self.now()))
            cell.bind("<Leave>", lambda e: self.game.hover_leave(self.now()))
            self.cells[slot] = cell

    def _build_status_bar(self):
        bar = tk.Frame(self, bg=BAR, padx=12, pady=8)
        bar.pack(fill="x")
        s = self.settings
        if s.record:
            mode, color = f"模擬情境：{storage.SCENARIOS[s.scenario]}", SCENARIO_COLORS[s.scenario]
        else:
            mode, color = "自行遊玩（不存資料）", "#546e7a"
        tk.Label(bar, text=mode, bg=color, fg="white", font=(FONT, 13, "bold"),
                 padx=10, pady=4).pack(side="left")
        self.status = tk.Label(bar, bg=BAR, fg="#ddd", font=(FONT, 11))
        self.status.pack(side="left", padx=14)
        tk.Label(bar, text=f"{s.player}　Esc 結束", bg=BAR, fg="#999",
                 font=(FONT, 10)).pack(side="right")
        self._build_speech_bar()
        self.prompt = tk.Label(self, bg=BG, fg="#3b2f00", font=(FONT, 13, "bold"),
                               wraplength=900, justify="left", padx=12, pady=6)

    def _build_speech_bar(self):
        """語音列（有開語音才顯示）：麥克風音量條、收音狀態、最近聽到的句子和牌名。"""
        bar = tk.Frame(self, bg="#2b2b2b", padx=12, pady=6)
        if self.link:
            bar.pack(fill="x")
        tk.Label(bar, text="🎤", bg="#2b2b2b", fg="white", font=(FONT, 14)).pack(side="left")
        self.meter = tk.Canvas(bar, width=METER_W, height=14, bg="#444", highlightthickness=0)
        self.meter_fill = self.meter.create_rectangle(0, 0, 0, 14, fill="#777", width=0)
        if hasattr(self.link, "level"):  # 內建語音才有音量；連伺服器時麥克風在網頁
            self.meter.pack(side="left", padx=(6, 10))
        self.speech_status = tk.Label(bar, bg="#2b2b2b", fg="#999", font=(FONT, 11, "bold"),
                                      width=16, anchor="w")
        self.speech_status.pack(side="left")
        self.heard = tk.Label(bar, bg="#2b2b2b", fg="#eee", font=(FONT, 13), anchor="w")
        self.heard.pack(side="left", padx=10)
        self.heard_at = None  # 最近一次聽到的時間，剛聽到時用亮色

    def _show_speech(self):
        link = self.link
        level = getattr(link, "level", 0.0)
        loud = level >= getattr(link, "threshold", 1.0)
        self.meter.coords(self.meter_fill, 0, 0, min(1.0, level / METER_FULL) * METER_W, 14)
        self.meter.itemconfigure(self.meter_fill, fill="#66bb6a" if loud else "#777")
        if link.error:
            text, color = "語音：" + link.error, "#ff8a80"
        elif getattr(link, "loading", False):
            text, color = "載入語音模型中…", "#999"
        elif getattr(link, "transcribing", False):
            text, color = "辨識中…", "#ffd54f"
        elif getattr(link, "hearing", False):
            text, color = "正在聽…", "#66bb6a"
        elif link.connected:
            text, color = ("收音中" if hasattr(link, "listening") else "已連線"), "#a5d6a7"
        else:
            text, color = "連線中…", "#999"
        self.speech_status.configure(text=text, fg=color)
        if link.error:  # 錯誤訊息可能很長，讓它佔滿整列
            self.speech_status.configure(width=0)
        fresh = self.heard_at is not None and self.now() - self.heard_at < HEARD_FRESH_S
        self.heard.configure(text=f"聽到：{self.last_heard}" if self.last_heard else "說說看翻到了什麼",
                             fg="#ffe082" if fresh else ("#eee" if self.last_heard else "#777"))

    def refresh(self, note=None):
        g = self.game
        text = f"第 {len(g.turns)} 回合　配對 {g.pairs_found}/{len(g.board.layout) // 2}"
        if g.awaiting:
            text += "　→ 把兩張牌點回去蓋好"
        self.status.configure(text=text + (f"　（{note}）" if note else ""))
        for slot, cell in self.cells.items():
            up = slot in g.face_up
            cell.configure(image=self.faces[g.board.layout[slot]] if up else self.back,
                           text="" if up else slot,
                           highlightbackground="#4caf50" if slot in g.matched else "#888")

    # ── 互動 ──
    def _click(self, slot):
        note = self.game.click(slot, self.now())
        self._process_events()
        self.refresh(note)
        if self.game.finished:
            self.jobs["finish"] = self.after(800, self.close)

    def _tick(self):
        self.game.poll(self.now())
        self._process_events()
        self._receive()
        if self.prompter:  # 回合完成後等語音一下，再決定要不要提示
            for prompt in self.prompter.poll(self.now()):
                self._prompt(prompt)
        self.jobs["tick"] = self.after(50, self._tick)

    # ── 新事件：即時提示、語音 ──
    def _process_events(self):
        """新的翻牌、指認餵給即時提示，並送到語音模組（事件格式見 speech/mcd/events.py）。"""
        cols = self.game.board.cols
        new, self.sent = self.game.events[self.sent:], len(self.game.events)
        for ev in new:
            if self.prompter:
                for prompt in self.prompter.add(ev["event"], ev["slot_id"], ev["card_id"],
                                                ev["time_s"], hand_id=ev.get("hand_track_id", ""),
                                                duration_s=ev.get("duration_s")):
                    self._prompt(prompt)
            if not self.link:
                continue
            slot = ev["slot_id"]
            index = int(slot[1:]) - 1
            if ev["event"] == "flip_up":
                kind = game.kind_of(ev["card_id"])
                self.link.send("game", "game.flip", {
                    "slot_id": slot, "card_id": kind, "name": self.names.get(kind, kind),
                    "row": index // cols, "col": index % cols})
            elif ev["event"] == "point_start":
                self.link.send("sim_hand", "strategy", {
                    "strategy": "finger_pointing", "confidence": 1.0,
                    "evidence": f"mouse dwell on {slot}", "slot_id": slot})

    def _receive(self):
        if not self.link:
            return
        for ev in self.link.drain():
            if ev["type"].startswith("game.") or ev["module"] == "sim_hand":
                continue  # 遊戲自己送出去的，timeline.csv 已經有
            self.speech_log.append(ev)
            if ev["type"] == "speech.label":
                self.last_heard += f" → {ev['payload'].get('label', '')}"
                if self.prompter:  # 情境④ 在 LivePrompter 判斷（時間 = 開始說話）
                    self.prompter.said(ev["time_s"])
            elif ev["type"] == "speech.transcript":
                self.last_heard = f"「{ev['payload'].get('text', '')}」"
                self.heard_at = self.now()
        self._show_speech()

    def _prompt(self, prompt):
        """顯示提示，並記進 timeline.csv（event = prompt_<情境>）。"""
        self.game.events.append(timeline_row(prompt))
        self.sent += 1  # 提示事件不用再處理
        self.prompt.configure(text=f"🐶 小偵探說：{prompt.text}", bg="#fff1c9")  # 情境名稱只記在 timeline
        self.prompt.pack(fill="x")  # 放在狀態列下面，盤面不會跟著移動
        if "prompt" in self.jobs:
            self.after_cancel(self.jobs["prompt"])
        self.jobs["prompt"] = self.after(PROMPT_SHOW_MS, self.prompt.pack_forget)

    def close(self):
        if self.closed:
            return
        self.closed = True
        for job in self.jobs.values():
            self.after_cancel(job)
        self.master.unbind("<Escape>")
        duration = self.now()
        self.game.end(duration)
        speech_log, speech_error = None, ""
        self._process_events()
        if self.link:
            self.link.send("game", "game.stop", {})
            self.link.stop()
            self._receive()
            if self.link.offset is not None:  # 有連上才算有語音紀錄
                speech_log = self.speech_log
            speech_error = self.link.error
        self.on_done(self.settings, self.game, duration, speech_log, speech_error)


class App:
    def __init__(self, root, out_dir, zoom, speech_url=None):
        self.root, self.out_dir, self.zoom = root, out_dir, zoom
        self.speech_url = speech_url
        self.settings = Settings()
        self.view = None
        root.title("翻牌模擬")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.show_menu()

    def _show(self, view):
        if self.view is not None:
            self.view.destroy()
        self.view = view
        view.pack()

    def show_menu(self, message=""):
        self._show(StartMenu(self.root, self.settings, self.start, message))

    def start(self, settings):
        self.settings = settings
        self._show(BoardView(self.root, settings, self.zoom, self.finish, self.speech_url))

    def finish(self, settings, played, duration, speech_log=None, speech_error=""):
        result = f"這局 {len(played.turns)} 回合，配對 {played.pairs_found} 組。"
        if settings.speech and speech_log is None:
            result += "\n語音伺服器沒有連上，這局沒有語音紀錄。"
        elif settings.speech and speech_error:
            result += f"\n語音：{speech_error}"
        if settings.record and played.turns:
            folder = storage.save_session(played, player=settings.player,
                                          scenario=settings.scenario, deck=settings.deck,
                                          seed=settings.seed, duration_s=duration,
                                          root=self.out_dir, speech_events=speech_log)
            result += f"\n已存檔：{folder}"
        elif settings.record:
            result += "\n沒有翻完任何回合，不存檔。"
        self.show_menu(result)

    def quit(self):
        if isinstance(self.view, BoardView):
            self.view.close()  # 關視窗和 Esc 一樣：模擬情境會先存檔
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description="電腦版翻牌模擬")
    ap.add_argument("--out", type=Path, default=storage.DATA_ROOT, help="模擬情境的存檔根目錄")
    ap.add_argument("--zoom", type=float, default=1.0, help="牌面大小倍率")
    ap.add_argument("--speech-url", default=None,
                    help="改連另外開的語音伺服器（例如 http://127.0.0.1:8000）；沒給就用內建語音")
    args = ap.parse_args()
    if not (game.ASSETS / "cards.json").exists():
        raise SystemExit("找不到牌面圖，先跑：python sim_game/extract_cards.py <卡牌.pdf>")
    try:  # Windows 螢幕縮放時避免整個視窗被放大變糊
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    App(root, args.out, args.zoom, args.speech_url)
    root.mainloop()


if __name__ == "__main__":
    main()
