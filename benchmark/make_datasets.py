"""切出三個偵測器的訓練資料：fast.csv、jumpy.csv、repeat.csv（欄位見 benchmark/README.md）。

一列 = 一個 4 回合視窗。每份資料只含兩種局：
  正例 y=1：該異常情境（fast／jumpy／repeat）的局
  負例 y=0：normal 的局
其他異常情境的局不放進來。三份共用同一組特徵欄與 splits.csv 的 split、fold。
另寫一份 all_windows.csv：所有情境的視窗、同樣的特徵，y 與 sample_weight 空白，給模型預測全部視窗、算誤觸表。
sample_weight 讓每一局份量相同（長局的視窗多，但每個視窗權重較小），同一 split 內平均為 1。

用法（在專案根目錄）：
  python training/build_dataset.py data/sim -o training/output
  python benchmark/make_splits.py data/sim
  python benchmark/make_datasets.py -o benchmark/datasets
"""
import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

DETECTORS = ("fast", "jumpy", "repeat")
NEGATIVE = "normal"
ID_COLUMNS = ["session_id", "player", "deck", "board", "window_id", "start_round_id",
              "end_round_id", "scenario", "split", "fold", "y", "sample_weight"]
FEATURE_COLUMNS = [
    # 盤面與進度
    "n_cards", "pairs_before_start", "unseen_before_start",
    # 情境① 停頓
    "pause_n", "pause_mean", "pause_median", "pause_min", "pause_max", "pause_std",
    "confirmed_gap_median", "second_look_median",
    # 情境② 已揭露資訊
    "known_opportunities", "used_known", "skipped_known", "skip_rate",
    "repeated_known_misses", "new_card_flips", "matches",
    # 情境③ 重複翻格
    "distinct_slots", "max_slot_repeat", "flip_spread", "unseen_available",
    "repeats_prev_sum", "rounds_with_repeat", "slot_prev_flips_mean",
    # 指認
    "point_count_sum", "point_dwell_sum", "pointed_before_flip_sum",
    # 情境② 亂翻：扣掉運氣、區分情境③、記憶負擔（由回合序列重建盤面狀態）
    "lift_over_chance", "recent_opportunities", "recent_skip_rate",
    "repeat_same_pair", "first_known_no_partner", "memory_load_mean",
]
RECENT_ROUNDS = 2  # recent_skip_rate：配對牌在最近幾回合內翻開過才算


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def nums(rows, column):
    return [float(r[column]) for r in rows if r[column] not in ("", None)]


def stat(values, fn):
    return fn(values) if values else None


def kind_of(card_id):
    return card_id.rsplit("_", 1)[0] if card_id else ""


def round_context(session_rounds):
    """一局的回合依序重播盤面（含無效回合，因為它們也翻開過牌）→ {round_id: 回合當下的狀態}。

    chance_hit         有已知配對牌時，第二張隨機亂翻會翻中它的機率 = 1 ÷ 第二張能選的格數
    partner_age        配對牌上次翻開距今幾回合
    repeat_same_pair   這回合的兩張和之前某次失配的兩張一模一樣
    first_known_no_partner  第一張翻了看過的牌，但它的配對牌還沒看過（浪費一次翻牌）
    memory_load        回合開始前，看過但還沒配對的牌數
    """
    revealed, last_seen, matched, mismatched_pairs, ctx = {}, {}, set(), set(), {}
    for r in sorted(session_rounds, key=lambda r: int(r["round_id"])):
        rid = int(r["round_id"])
        a, b = r["first_slot_id"], r["second_slot_id"]
        unmatched = {s: k for s, k in revealed.items() if s not in matched}
        kinds = Counter(unmatched.values())
        n_cards = int(r["board_rows"]) * int(r["board_cols"])
        choices = n_cards - 2 * int(r["pairs_before"]) - 1
        partner = r["known_partner_slot_before_second"]
        ctx[rid] = {
            "chance_hit": 1 / choices if partner and choices > 0 else None,
            "partner_age": rid - last_seen[partner] if partner in last_seen else None,
            "repeat_same_pair": int(frozenset((a, b)) in mismatched_pairs),
            "first_known_no_partner": int(a in unmatched and kinds[unmatched[a]] < 2),
            "memory_load": len(unmatched),
        }
        for slot, card in ((a, r["first_card_id"]), (b, r["second_card_id"])):
            if card:
                revealed[slot] = kind_of(card)
            last_seen[slot] = rid
        if r["matched"] == "1":
            matched.update((a, b))
        else:
            mismatched_pairs.add(frozenset((a, b)))
    return ctx


def info_use_features(rounds, ctx):
    """情境② 的新特徵：視窗內各回合的盤面狀態彙總。"""
    states = [ctx[int(r["round_id"])] for r in rounds]
    chances = [(r, c) for r, c in zip(rounds, states) if r["used_known_partner"] not in ("", None)]
    recent = [r for r, c in chances
              if c["partner_age"] is not None and c["partner_age"] <= RECENT_ROUNDS]
    return {
        # 翻中配對牌的比例 − 隨機亂翻的期望；沒有機會時空白
        "lift_over_chance": (sum(int(r["used_known_partner"]) - c["chance_hit"] for r, c in chances)
                             / len(chances)) if chances else None,
        "recent_opportunities": len(recent),
        "recent_skip_rate": (sum(1 for r in recent if int(r["used_known_partner"]) == 0)
                             / len(recent)) if recent else None,
        "repeat_same_pair": sum(c["repeat_same_pair"] for c in states),
        "first_known_no_partner": sum(c["first_known_no_partner"] for c in states),
        "memory_load_mean": statistics.mean(c["memory_load"] for c in states),
    }


def window_features(window, rounds, ctx):
    """一個視窗的特徵：behavior_windows 的統計，加上視窗內各回合的彙總。"""
    pauses = nums(rounds, "pause_s")
    first = rounds[0]
    opportunities = int(window["known_opportunities"])
    return {
        "n_cards": int(first["board_rows"]) * int(first["board_cols"]),
        "pairs_before_start": int(first["pairs_before"]),
        "unseen_before_start": int(first["unseen_before"]),
        "pause_n": len(pauses),
        "pause_mean": stat(pauses, statistics.mean),
        "pause_median": stat(pauses, statistics.median),
        "pause_min": stat(pauses, min),
        "pause_max": stat(pauses, max),
        "pause_std": statistics.pstdev(pauses) if len(pauses) >= 2 else None,
        "confirmed_gap_median": stat(nums(rounds, "confirmed_gap_s"), statistics.median),
        "second_look_median": stat(nums(rounds, "second_look_s"), statistics.median),
        "known_opportunities": opportunities,
        "used_known": int(window["used_known"]),
        "skipped_known": int(window["skipped_known"]),
        "skip_rate": int(window["skipped_known"]) / opportunities if opportunities else None,
        "repeated_known_misses": int(window["repeated_known_misses"]),
        "new_card_flips": int(window["new_card_flips"]),
        "matches": int(window["matches"]),
        "distinct_slots": int(window["distinct_slots"]),
        "max_slot_repeat": int(window["max_slot_repeat"]),
        "flip_spread": float(window["flip_spread"]),
        "unseen_available": int(window["unseen_available"]),
        "repeats_prev_sum": int(sum(nums(rounds, "repeats_prev_round"))),
        "rounds_with_repeat": sum(1 for v in nums(rounds, "repeats_prev_round") if v >= 1),
        "slot_prev_flips_mean": statistics.mean(
            nums(rounds, "first_slot_prev_flips") + nums(rounds, "second_slot_prev_flips")),
        "point_count_sum": int(sum(nums(rounds, "point_count"))),
        "point_dwell_sum": sum(nums(rounds, "point_dwell_s")),
        "pointed_before_flip_sum": int(sum(nums(rounds, "pointed_second_before_flip"))),
        **info_use_features(rounds, ctx),
    }


def build_rows(rounds, windows, splits):
    """所有視窗 → 一列一視窗（含特徵與切分）。不在 splits.csv 的局略過並回報。"""
    valid, by_session = defaultdict(dict), defaultdict(list)
    for r in rounds:
        by_session[r["session_id"]].append(r)
        if r["round_valid"] == "1":
            valid[r["session_id"]][int(r["round_id"])] = r
    contexts = {sid: round_context(rs) for sid, rs in by_session.items()}
    rows, skipped = [], set()
    for w in windows:
        info = splits.get(w["session_id"])
        if info is None:
            skipped.add(w["session_id"])
            continue
        start, end = int(w["start_round_id"]), int(w["end_round_id"])
        # 視窗是連續的有效回合，所以範圍內的有效回合就是視窗的回合
        in_window = [r for rid, r in sorted(valid[w["session_id"]].items()) if start <= rid <= end]
        if len(in_window) != int(w["n_rounds"]):
            raise ValueError(f"{w['session_id']} 視窗 {w['window_id']}：回合數對不上，"
                             "round_summary 與 behavior_windows 要來自同一次轉換")
        rows.append({
            "session_id": w["session_id"], "player": info["player"], "deck": info["deck"],
            "board": info["board"], "window_id": int(w["window_id"]),
            "start_round_id": start, "end_round_id": end, "scenario": info["scenario"],
            "split": info["split"], "fold": info["fold"],
            **window_features(w, in_window, contexts[w["session_id"]]),
        })
    return rows, skipped


def detector_rows(rows, detector):
    """只留該情境（y=1）與 normal（y=0）。sample_weight = 每局權重相同：
    同一 split 內，該局每個視窗的權重 = 視窗總數 ÷（局數 × 該局視窗數），平均為 1。"""
    data = [{**r, "y": int(r["scenario"] == detector)}
            for r in rows if r["scenario"] in (detector, NEGATIVE)]
    per_session = Counter((r["split"], r["session_id"]) for r in data)
    per_split = Counter(r["split"] for r in data)
    sessions = Counter(split for split, _ in per_session)
    for r in data:
        r["sample_weight"] = per_split[r["split"]] / (
            sessions[r["split"]] * per_session[(r["split"], r["session_id"])])
    return data


def write_table(path, rows):
    def cell(v):
        return "" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)
    columns = ID_COLUMNS + FEATURE_COLUMNS
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([cell(r[c]) for c in columns])


def main():
    ap = argparse.ArgumentParser(description="切出三個偵測器的訓練資料")
    ap.add_argument("--rounds", type=Path, default=Path("training/output/round_summary.csv"))
    ap.add_argument("--windows", type=Path, default=Path("training/output/behavior_windows.csv"))
    ap.add_argument("--splits", type=Path, default=Path("benchmark/splits.csv"))
    ap.add_argument("--deck", default="all", help="只用這個牌組的局；all = 全部")
    ap.add_argument("-o", "--out", type=Path, default=Path("benchmark/datasets"))
    args = ap.parse_args()

    splits = {r["session_id"]: r for r in read_csv(args.splits)}
    if args.deck != "all":
        splits = {k: v for k, v in splits.items() if v["deck"] == args.deck}
    try:
        rows, skipped = build_rows(read_csv(args.rounds), read_csv(args.windows), splits)
    except ValueError as e:
        raise SystemExit(str(e))
    if not rows:
        raise SystemExit("沒有可用的視窗，確認 splits.csv 與 behavior_windows.csv 來自同一批資料")

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"deck={args.deck} → {args.out}" +
          (f"（略過 {len(skipped)} 局：不在 splits.csv 或不是這個牌組）" if skipped else ""))
    print(f"  {'file':12}{'split':7}{'y=1':>6}{'y=0':>6}   每折視窗數 (y=1/y=0)")
    write_table(args.out / "all_windows.csv", [{**r, "y": "", "sample_weight": ""} for r in rows])
    for detector in DETECTORS:
        data = detector_rows(rows, detector)
        write_table(args.out / f"{detector}.csv", data)
        for split in ("train", "test"):
            part = [r for r in data if r["split"] == split]
            pos = sum(r["y"] for r in part)
            folds = ""
            if split == "train":
                c = Counter((r["fold"], r["y"]) for r in part)
                folds = "  ".join(f"f{f}:{c[(f, 1)]}/{c[(f, 0)]}"
                                  for f in sorted({r['fold'] for r in part}))
            print(f"  {detector + '.csv':12}{split:7}{pos:>6}{len(part) - pos:>6}   {folds}")


if __name__ == "__main__":
    main()
