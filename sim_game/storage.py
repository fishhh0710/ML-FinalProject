"""把一局模擬情境存成資料夾：data/sim/<情境>/<玩家>_<時間>/

  timeline.csv  原始事件，欄位同 hand_tracking.py --timeline（實體版可共用同一套轉換）
  labels.csv    每回合的標註 round_id,label（模擬時整局都是選定的情境）
  meta.json     玩家、情境、牌組、盤面、格位 → 牌號、種子、時長
  speech.csv    有接語音才有：語音伺服器送回的事件（唸出的牌名、情境④判斷與提示）。
                沒有這個檔 = 沒錄語音，不能當成「沒說話」
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from speech_link import SPEECH_COLUMNS, write_speech_csv  # noqa: E402,F401  （SPEECH_COLUMNS 給舊程式用）

DATA_ROOT = ROOT / "data" / "sim"
SCENARIOS = {  # 資料夾名 → 中文（演法見 sim_game/README.md）
    "normal": "正常玩",
    "fast": "情境① 翻牌太快",
    "jumpy": "情境② 亂翻（不利用看過的牌）",
    "repeat": "情境③ 一直翻同一張",
    "no_strategy": "情境④ 全程未使用策略（不出聲、不指、亂翻）",
}
TIMELINE_COLUMNS = ["frame", "time_s", "event", "slot_id", "card_id", "hand_track_id",
                    "handedness", "point_started_s", "point_last_seen_s", "duration_s", "evidence"]
LABEL_COLUMNS = ["round_id", "label"]
FPS = 30  # 模擬沒有影格，用時間換算成 30 FPS 的影格序號


def _cell(value):
    return f"{value:.3f}" if isinstance(value, float) else value


def save_session(game, *, player, scenario, deck, seed, duration_s, root=DATA_ROOT,
                 speech_events=None):
    """speech_events：SpeechLink 收到的事件（含 time_s）；None = 這局沒接語音，不寫 speech.csv。"""
    started = datetime.now()
    folder = Path(root) / scenario / f"{player}_{started:%Y%m%d-%H%M%S}"
    folder.mkdir(parents=True, exist_ok=False)

    with open(folder / "timeline.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TIMELINE_COLUMNS, restval="")
        writer.writeheader()
        for event in game.events:
            row = {k: _cell(v) for k, v in event.items()}
            row["frame"] = int(event["time_s"] * FPS)
            writer.writerow(row)

    with open(folder / "labels.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LABEL_COLUMNS)
        for t in game.turns:
            writer.writerow([t.number, scenario])

    if speech_events is not None:
        write_speech_csv(folder / "speech.csv", speech_events)

    meta = {
        "player": player, "scenario": scenario, "deck": deck, "seed": seed,
        "rows": game.board.rows, "cols": game.board.cols, "layout": game.board.layout,
        "turns": len(game.turns), "pairs_found": game.pairs_found,
        "finished": game.finished, "duration_s": round(duration_s, 3),
        "created": started.isoformat(timespec="seconds"), "source": "sim_game (mouse)",
        "speech_logged": speech_events is not None,
    }
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    return folder
