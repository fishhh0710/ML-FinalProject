"""把每局的原始事件轉成三份訓練／評估資料表（欄位定義見 training/README.md）。

  flip_events.csv       一列 = 一次翻牌觀測（保留原始欄位，加 session_id、event_id、時間來源）
  round_summary.csv     一列 = 一個回合：情境① 停頓時間、情境② 已知配對機會、情境③ 重複翻格
  behavior_windows.csv  一列 = 連續 N 個有效回合（預設 4）：情境②③ 的視窗統計、情境② 規則基準

每一局是一個資料夾，裡面要有：
  timeline.csv            hand_tracking.py --timeline 或 sim_game 的事件
  labels.csv              可選：round_id,label（模擬情境自動產生；實拍可人工標）
  meta.json               可選：player、rows、cols、source
  round_annotations.csv   可選，實拍用：round_id,second_flip_start_s,first_face_visible_s,pause_label
  speech.csv              可選，接語音時才有：type = speech.label 的列是唸出的牌名
                          （沒有這個檔 = 沒錄語音，唸牌欄位留空，不是 0）

用法（在專案根目錄）：
  python training/build_dataset.py data/sim -o training/output
"""
import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

FLIP_EVENTS = ("flip_up", "flip_down", "front_seen")
FLIP_COLUMNS = ["session_id", "event_id", "frame", "time_s", "first_observed_s", "confirmed_s",
                "event", "slot_id", "card_id", "evidence"]
ROUND_COLUMNS = [
    "session_id", "player", "board_rows", "board_cols", "round_id",
    "first_event_id", "second_event_id", "first_slot_id", "second_slot_id",
    "first_card_id", "second_card_id", "matched", "round_valid", "invalid_reason",
    # 情境① 停頓
    "first_face_visible_s", "first_confirmed_s", "second_flip_start_s", "second_confirmed_s",
    "pause_s", "pause_source", "confirmed_gap_s", "second_look_s",
    # 情境② 已揭露資訊
    "first_is_new", "second_is_new", "known_partner_slot_before_second",
    "used_known_partner", "repeated_known_miss",
    # 情境③ 一直翻同一張／同一區
    "first_slot_prev_flips", "second_slot_prev_flips", "repeats_prev_round",
    # 指認策略
    "point_count", "point_dwell_s", "pointed_second_before_flip",
    # 情境④ 唸牌：這回合第一張翻開 → 下一回合第一張翻開之間唸出牌名的次數
    "spoken_names",
    # 進度
    "pairs_before", "unseen_before",
    # 標籤
    "scenario", "pause_label", "label_source",
]
WINDOW_COLUMNS = [
    "session_id", "player", "window_id", "start_round_id", "end_round_id", "n_rounds",
    "known_opportunities", "used_known", "skipped_known", "repeated_known_misses",
    "new_card_flips", "matches", "rule_flag",
    "distinct_slots", "max_slot_repeat", "flip_spread", "unseen_available",
    # 情境④：視窗第一張翻開 → 下一回合第一張翻開之間
    "speech_logged", "spoken_names", "pointing",
    "window_label", "label_source",
]
POINT_BEFORE_FLIP_S = 1.0


@dataclass
class Flip:
    event_id: int
    frame: str
    time_s: float
    event: str
    slot: str
    card: str
    evidence: str
    first_observed_s: float = None


@dataclass
class Round:
    number: int
    first: Flip
    second: Flip = None
    matched: bool = False
    t_down: float = None
    problems: list = field(default_factory=list)


def kind_of(card_id):
    return card_id.rsplit("_", 1)[0] if card_id else ""


def as_float(text):
    return float(text) if text not in (None, "") else None


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ── 讀一局 ──
def read_timeline(path):
    flips, points, open_points = [], [], {}
    for i, row in enumerate(read_csv(path), start=1):
        event, t = row["event"], float(row["time_s"])
        if event in FLIP_EVENTS:
            flips.append(Flip(i, row.get("frame", ""), t, event, row["slot_id"],
                              row.get("card_id", ""), row.get("evidence", ""),
                              as_float(row.get("first_observed_s"))))
        elif event == "point_start":
            open_points[(row.get("hand_track_id"), row["slot_id"])] = t
        elif event == "point_end":
            start = open_points.pop((row.get("hand_track_id"), row["slot_id"]), None)
            if start is not None:
                points.append((start, row["slot_id"], as_float(row.get("duration_s")) or 0.0))
    return flips, points


def read_speech(path):
    """speech.csv → 唸出牌名的時間；沒有檔案回傳 None（沒錄語音）。"""
    if not path.exists():
        return None
    return [float(r["time_s"]) for r in read_csv(path) if r["type"] == "speech.label"]


def replay_rounds(flips):
    """回合規則同 memory_game.py；額外記下讓回合不可信的狀況。"""
    rounds, matched, awaiting, current = [], set(), set(), None
    for f in flips:
        if f.event == "front_seen":
            if current:
                current.problems.append("front_seen")
            continue
        if f.event == "flip_down":
            if f.slot in awaiting:
                awaiting.discard(f.slot)
                current.t_down = current.t_down or f.time_s
            elif current and current.second is None and current.first.slot == f.slot:
                rounds.pop()  # 只翻一張就蓋回，不成回合
                current = rounds[-1] if rounds else None
            continue
        if f.slot in matched:
            continue
        if awaiting:  # 上一回合還沒蓋好又翻牌：不成新回合，這張也要蓋回
            current.problems.append("extra_flip_before_cover")
            awaiting.add(f.slot)
            continue
        if current and current.second is None:
            if f.slot == current.first.slot:
                continue
            current.second = f
            current.matched = bool(kind_of(f.card)) and kind_of(f.card) == kind_of(current.first.card)
            (matched if current.matched else awaiting).update((current.first.slot, f.slot))
        else:
            current = Round(len(rounds) + 1, f)
            rounds.append(current)
    return [r for r in rounds if r.second is not None]


# ── 一局 → 回合表 ──
def summarize_rounds(session_id, meta, rounds, points, labels, annotations, spoken=None):
    n_cards = meta.get("rows", 2) * meta.get("cols", 4)
    simulated = str(meta.get("source", "")).startswith("sim_game")
    revealed, matched, rows = {}, set(), []
    flip_counts, prev_slots = Counter(), set()  # 情境③：各格被翻過幾次、上一回合翻的格
    prev_end = float("-inf")  # 上一回合結束；之後的指尖停留算這一回合（含翻第一張前）
    starts = [r.first.time_s for r in rounds[1:]] + [float("inf")]
    for r, span_end in zip(rounds, starts):
        a, b = r.first, r.second
        problems = list(r.problems)
        if not a.card or not b.card:
            problems.append("missing_card_id")

        # 情境②：選第二張之前，第一張的配對牌是否已揭露且還能翻
        partner = next((s for s, k in revealed.items()
                        if k == kind_of(a.card) and s != a.slot and s not in matched), "")
        second_known = b.slot in revealed
        first_new, second_new = a.slot not in revealed, not second_known
        used = "" if not partner else int(b.slot == partner)
        repeated_miss = int(second_known and revealed[b.slot] != kind_of(a.card))
        pairs_before, unseen_before = len(matched) // 2, n_cards - len(set(revealed) | matched)
        revealed[a.slot], revealed[b.slot] = kind_of(a.card), kind_of(b.card)
        if r.matched:
            matched.update((a.slot, b.slot))

        # 情境③：這兩格之前被翻過幾次、和上一回合重複幾格
        prev_flips = (flip_counts[a.slot], flip_counts[b.slot])
        repeats_prev = len({a.slot, b.slot} & prev_slots)
        flip_counts.update((a.slot, b.slot))
        prev_slots = {a.slot, b.slot}

        # 情境①：第一張看得到 → 開始翻第二張
        note = annotations.get(r.number, {})
        if simulated:  # 滑鼠點下去牌就翻開，點擊時間就是動作起點
            visible, start, source = a.time_s, b.time_s, "sim_click"
        else:
            visible = as_float(note.get("first_face_visible_s")) or a.first_observed_s
            start = as_float(note.get("second_flip_start_s"))
            source = "manual" if start is not None else ""
        pause = start - visible if visible is not None and start is not None else None

        scenario = labels.get(r.number, "")
        pause_label = note.get("pause_label") or (
            scenario if scenario in ("fast", "normal") and simulated else "")
        round_end = r.t_down or b.time_s
        in_round = [p for p in points if prev_end < p[0] <= round_end]
        prev_end = round_end
        rows.append({
            "session_id": session_id, "player": meta.get("player", ""),
            "board_rows": meta.get("rows", 2), "board_cols": meta.get("cols", 4),
            "round_id": r.number, "first_event_id": a.event_id, "second_event_id": b.event_id,
            "first_slot_id": a.slot, "second_slot_id": b.slot,
            "first_card_id": a.card, "second_card_id": b.card, "matched": int(r.matched),
            "round_valid": int(not problems), "invalid_reason": ";".join(sorted(set(problems))),
            "first_face_visible_s": visible, "first_confirmed_s": a.time_s,
            "second_flip_start_s": start, "second_confirmed_s": b.time_s,
            "pause_s": pause, "pause_source": source,
            "confirmed_gap_s": b.time_s - a.time_s,
            "second_look_s": None if r.t_down is None else r.t_down - b.time_s,
            "first_is_new": int(first_new), "second_is_new": int(second_new),
            "known_partner_slot_before_second": partner, "used_known_partner": used,
            "repeated_known_miss": repeated_miss,
            "first_slot_prev_flips": prev_flips[0], "second_slot_prev_flips": prev_flips[1],
            "repeats_prev_round": repeats_prev,
            "point_count": len(in_round), "point_dwell_s": sum(p[2] for p in in_round),
            "pointed_second_before_flip": int(any(
                p[1] == b.slot and b.time_s - POINT_BEFORE_FLIP_S <= p[0] <= b.time_s
                for p in points)),
            "spoken_names": None if spoken is None else
            sum(a.time_s <= t < span_end for t in spoken),
            "_span_end": span_end,  # 不輸出：視窗算指認次數用
            "pairs_before": pairs_before, "unseen_before": unseen_before,
            "scenario": scenario, "pause_label": pause_label,
            "label_source": "manual" if note else ("sim_scenario" if scenario else ""),
        })
    return rows


# ── 回合表 → 四回合視窗 ──
def flip_spread(slots, rows, cols):
    """翻過的格位散多開：兩兩格子距離（切比雪夫）的平均 ÷ 盤面最大距離，0 = 全在同一格。"""
    pos = [divmod(int(s[1:]) - 1, cols) for s in slots]
    pairs = [(p, q) for i, p in enumerate(pos) for q in pos[i + 1:]]
    farthest = max(rows - 1, cols - 1) or 1
    dists = [max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p, q in pairs]
    return sum(dists) / len(dists) / farthest if dists else 0.0


REACH_S = 2.0  # 同 speech/config.json 的 no_strategy.reach_s


def reaching(t, slot, flips, reach_s=REACH_S):
    """t 秒開始指著 slot、reach_s 秒內就翻開它 = 伸手翻牌，不算指認（同 speech/mcd/no_strategy.py）。"""
    return bool(slot) and any(s == slot and t <= ft <= t + reach_s for s, ft in flips)


def build_windows(round_rows, size, min_opportunities, min_skips, min_repeats, points=()):
    valid = [r for r in round_rows if r["round_valid"]]
    flips = [(r["first_slot_id"], r["first_confirmed_s"]) for r in round_rows] + \
            [(r["second_slot_id"], r["second_confirmed_s"]) for r in round_rows]
    windows = []
    for end in range(size, len(valid) + 1):
        win = valid[end - size:end]
        opportunities = [r for r in win if r["used_known_partner"] != ""]
        used = sum(r["used_known_partner"] for r in opportunities)
        skipped = len(opportunities) - used
        repeats = sum(r["repeated_known_miss"] for r in win)
        if len(opportunities) < min_opportunities:
            flag = "insufficient"
        elif skipped >= min_skips and repeats >= min_repeats:
            flag = "suspected"
        else:
            flag = "normal"
        scenarios = {r["scenario"] for r in win}
        slots = [s for r in win for s in (r["first_slot_id"], r["second_slot_id"])]
        last = win[-1]
        start_t, end_t = win[0]["first_confirmed_s"], win[-1]["_span_end"]
        logged = win[0]["spoken_names"] is not None
        windows.append({
            "session_id": win[0]["session_id"], "player": win[0]["player"],
            "window_id": len(windows) + 1, "start_round_id": win[0]["round_id"],
            "end_round_id": win[-1]["round_id"], "n_rounds": len(win),
            "known_opportunities": len(opportunities), "used_known": used,
            "skipped_known": skipped, "repeated_known_misses": repeats,
            "new_card_flips": sum(r["first_is_new"] + r["second_is_new"] for r in win),
            "matches": sum(r["matched"] for r in win), "rule_flag": flag,
            "distinct_slots": len(set(slots)),
            "max_slot_repeat": max(Counter(slots).values()),
            "flip_spread": flip_spread(slots, last["board_rows"], last["board_cols"]),
            "unseen_available": last["unseen_before"] - last["first_is_new"] - last["second_is_new"],
            "speech_logged": int(logged),
            "spoken_names": sum(r["spoken_names"] for r in win) if logged else None,
            "pointing": sum(start_t <= p[0] < end_t and not reaching(p[0], p[1], flips)
                            for p in points),
            "window_label": scenarios.pop() if len(scenarios) == 1 else "mixed",
            "label_source": win[-1]["label_source"],
        })
    return windows


# ── 主程式 ──
def load_session(folder, args):
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    session_id = folder.name
    flips, points = read_timeline(folder / "timeline.csv")
    labels = {int(r["round_id"]): r["label"] for r in read_csv(folder / "labels.csv")}
    annotations = {int(r["round_id"]): r for r in read_csv(folder / "round_annotations.csv")}
    rounds = summarize_rounds(session_id, meta, replay_rounds(flips), points, labels, annotations,
                              read_speech(folder / "speech.csv"))
    flip_rows = [{"session_id": session_id, "event_id": f.event_id, "frame": f.frame,
                  "time_s": f.time_s, "confirmed_s": f.time_s,
                  "first_observed_s": f.time_s if meta.get("source", "").startswith("sim_game")
                  else f.first_observed_s,
                  "event": f.event, "slot_id": f.slot, "card_id": f.card, "evidence": f.evidence}
                 for f in flips]
    windows = build_windows(rounds, args.window, args.min_opportunities,
                            args.min_skips, args.min_repeats, points)
    return flip_rows, rounds, windows


def write_table(path, columns, rows):
    def cell(v):
        return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else v)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([cell(r[c]) for c in columns])


def main():
    ap = argparse.ArgumentParser(description="原始事件 → 三份訓練資料表")
    ap.add_argument("folders", nargs="+", type=Path, help="會往下找所有含 timeline.csv 的資料夾")
    ap.add_argument("-o", "--out", type=Path, default=Path("training/output"))
    ap.add_argument("--window", type=int, default=4, help="視窗回合數")
    ap.add_argument("--min-opportunities", type=int, default=3)
    ap.add_argument("--min-skips", type=int, default=2)
    ap.add_argument("--min-repeats", type=int, default=1)
    args = ap.parse_args()

    sessions = sorted({p.parent for folder in args.folders for p in folder.rglob("timeline.csv")})
    if not sessions:
        raise SystemExit("找不到含 timeline.csv 的資料夾")
    flips, rounds, windows = [], [], []
    for folder in sessions:
        f, r, w = load_session(folder, args)
        flips += f
        rounds += r
        windows += w

    args.out.mkdir(parents=True, exist_ok=True)
    write_table(args.out / "flip_events.csv", FLIP_COLUMNS, flips)
    write_table(args.out / "round_summary.csv", ROUND_COLUMNS, rounds)
    write_table(args.out / "behavior_windows.csv", WINDOW_COLUMNS, windows)
    invalid = sum(not r["round_valid"] for r in rounds)
    flags = {k: sum(w["rule_flag"] == k for w in windows) for k in ("suspected", "normal", "insufficient")}
    print(f"{len(sessions)} 局 → {args.out}")
    print(f"  flip_events       {len(flips)} 列")
    print(f"  round_summary     {len(rounds)} 列（無效 {invalid}）")
    print(f"  behavior_windows  {len(windows)} 列（規則：" +
          "、".join(f"{k} {v}" for k, v in flags.items()) + "）")


if __name__ == "__main__":
    main()
