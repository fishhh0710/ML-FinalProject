"""情境② 亂序翻牌（連續回合沒有利用已揭露的牌位資訊）的規則判斷。欄位與規則見 benchmark/README.md。

判斷單位是 4 個有效回合的視窗，視窗編號與 behavior_windows.csv 相同。規則：
  資料不足：視窗內「已知配對機會」少於 min_opportunities
  標記：    略過比例 ≥ min_skip_rate、略過次數 ≥ min_skipped、重翻已知不合的牌 ≥ min_misses，
            且翻過的不同格位 ≥ min_distinct（排除集中在同一區的情況，那是情境③）
  recency： > 0 時只把「配對牌在最近 recency 回合內翻開過」的回合算成機會；0 = 不限

用法（在專案根目錄）：
  python benchmark/rules.py predict --rounds training/output/round_summary.csv -o rule_predictions.csv
  python benchmark/rules.py predict --sessions data/sim/jumpy/某一局 -o rule_predictions.csv
  python benchmark/rules.py tune     # 用訓練集 5 折選門檻，寫回 benchmark/rules_config.json

即時使用（E）：judge(到目前為止的回合, params) 回傳最近一個視窗的判斷。
"""
import argparse
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DETECTOR = "jumpy"
WINDOW = 4
PRED_COLUMNS = ["detector", "method", "session_id", "window_id", "score", "flag", "reason"]
# A 原本 build_dataset.py 的 rule_flag，當作對照
A_RULE = {"min_opportunities": 3, "min_skip_rate": 0.0, "min_skipped": 2, "min_misses": 1,
          "recency": 0, "min_distinct": 0}
GRID = {
    "min_opportunities": [1, 2, 3],
    "min_skip_rate": [0.25, 0.5, 0.67, 0.75, 1.0],
    "min_skipped": [0],
    "min_misses": [0, 1, 2, 3],
    "recency": [0, 1, 2, 3],
    "min_distinct": [0, 5, 6, 7],
}
# 一組參數屬於哪一型：是否用「最近幾回合」、是否排除集中翻牌
FAMILIES = {
    "base": lambda p: p["recency"] == 0 and p["min_distinct"] == 0,
    "recent": lambda p: p["recency"] > 0 and p["min_distinct"] == 0,
    "spread": lambda p: p["recency"] == 0 and p["min_distinct"] > 0,
    "recent_spread": lambda p: p["recency"] > 0 and p["min_distinct"] > 0,
}


def num(v):
    return None if v in ("", None) else float(v)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ── 回合 → 規則需要的欄位 ──
def derive_rounds(rounds):
    """一局的回合（round_summary 的列，字串或數值皆可）→ 規則用的回合資料。
    partner_age：配對牌上次翻開距今幾回合；沒有已知配對牌時為 None。"""
    last_seen, out = {}, []
    for r in sorted(rounds, key=lambda r: int(num(r["round_id"]))):
        rid = int(num(r["round_id"]))
        partner = r["known_partner_slot_before_second"] or ""
        used = num(r["used_known_partner"])
        out.append({
            "round_id": rid, "valid": bool(num(r["round_valid"])),
            "partner_age": rid - last_seen[partner] if partner and partner in last_seen else None,
            "used": None if used is None else int(used),
            "miss": int(num(r["repeated_known_miss"]) or 0),
            "slots": (r["first_slot_id"], r["second_slot_id"]),
        })
        last_seen[r["first_slot_id"]] = last_seen[r["second_slot_id"]] = rid
    return out


def sliding_windows(derived, size=WINDOW):
    """同 build_dataset.py：有效回合每次滑一回合，window_id 從 1 起。"""
    valid = [r for r in derived if r["valid"]]
    return [(i + 1, valid[i:i + size]) for i in range(len(valid) - size + 1)]


def window_stats(win, recency):
    chances = [r for r in win if r["used"] is not None and r["partner_age"] is not None
               and (recency == 0 or r["partner_age"] <= recency)]
    skipped = sum(1 for r in chances if not r["used"])
    return {"opportunities": len(chances), "skipped": skipped,
            "skip_rate": skipped / len(chances) if chances else None,
            "misses": sum(r["miss"] for r in win),
            "distinct": len({s for r in win for s in r["slots"]}), "n_rounds": len(win)}


def judge_window(win, params):
    """一個視窗 → score（越大越像亂序；資料不足為 None）、flag（1/0/None）、reason。"""
    s = window_stats(win, params["recency"])
    scope = f"最近 {params['recency']} 回合內翻過的" if params["recency"] else "已翻過的"
    if s["opportunities"] < params["min_opportunities"]:
        return {"score": None, "flag": None, **s,
                "reason": f"{s['n_rounds']} 回合中只有 {s['opportunities']} 次配對牌是{scope}，資料不足"}
    score = s["skip_rate"] + s["misses"] / s["n_rounds"]
    flag = int(s["skip_rate"] >= params["min_skip_rate"] and s["skipped"] >= params["min_skipped"]
               and s["misses"] >= params["min_misses"] and s["distinct"] >= params["min_distinct"])
    reason = (f"{s['n_rounds']} 回合中有 {s['opportunities']} 次配對牌是{scope}，略過 {s['skipped']} 次；"
              f"重翻已知不合的牌 {s['misses']} 次；翻過 {s['distinct']} 個不同格位")
    if flag:
        reason = "疑似未利用已揭露的牌：" + reason
    elif s["distinct"] < params["min_distinct"]:
        reason += "（翻牌集中在少數格位，不算亂序）"
    return {"score": score, "flag": flag, "reason": reason, **s}


def judge(rounds, params, size=WINDOW):
    """即時用：到目前為止的回合 → 最近一個視窗的判斷；有效回合不足一個視窗時 flag 為 None。"""
    windows = sliding_windows(derive_rounds(rounds), size)
    if not windows:
        return {"score": None, "flag": None, "window_id": None, "reason": "有效回合還不到一個視窗"}
    window_id, win = windows[-1]
    return {"window_id": window_id, **judge_window(win, params)}


# ── 讀入 ──
def rounds_from_csv(path):
    sessions = defaultdict(list)
    for r in read_csv(path):
        sessions[r["session_id"]].append(r)
    return sessions


def rounds_from_sessions(folders):
    """直接從含 timeline.csv 的資料夾算回合（用 training/build_dataset.py 的同一套規則）。"""
    sys.path.insert(0, str(ROOT / "training"))
    import build_dataset
    args = argparse.Namespace(window=WINDOW, min_opportunities=3, min_skips=2, min_repeats=1)
    paths = sorted({p.parent for f in folders for p in Path(f).rglob("timeline.csv")})
    return {p.name: build_dataset.load_session(p, args)[1] for p in paths}


def all_windows(sessions):
    """{session_id: 回合} → {(session_id, window_id): 視窗回合}"""
    out = {}
    for sid, rounds in sessions.items():
        for wid, win in sliding_windows(derive_rounds(rounds)):
            out[(sid, wid)] = win
    return out


# ── 用訓練集選門檻 ──
def weighted_f1(items):
    """items：[(y, flag, w)]；資料不足（flag None）當成沒標記。"""
    tp = sum(w for y, f, w in items if y and f)
    fp = sum(w for y, f, w in items if not y and f)
    fn = sum(w for y, f, w in items if y and not f)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def grid():
    keys = list(GRID)
    for values in itertools.product(*(GRID[k] for k in keys)):
        yield dict(zip(keys, values))


def tune(windows, labels, folds):
    """每一型參數：5 折交叉驗證估計成績，再用全部訓練集選最終參數。
    labels：{(session_id, window_id): (y, fold, weight)}"""
    keys = [k for k in labels if k in windows]
    candidates = list(grid())
    flags = {}  # 每組參數在每個視窗的 flag，先算好
    for i, p in enumerate(candidates):
        flags[i] = {k: judge_window(windows[k], p)["flag"] for k in keys}

    def score(i, subset):
        return weighted_f1([(labels[k][0], flags[i][k], labels[k][2]) for k in subset])

    results = {}
    for family, member in FAMILIES.items():
        idx = [i for i, p in enumerate(candidates) if member(p)]
        cv = []
        for f in folds:
            fit = [k for k in keys if labels[k][1] != f]
            held = [k for k in keys if labels[k][1] == f]
            best = max(idx, key=lambda i: score(i, fit))  # 同分取格子裡較早（較寬鬆）的
            cv.append(score(best, held))
        best = max(idx, key=lambda i: score(i, keys))
        results[family] = {"params": candidates[best], "train_f1": score(best, keys),
                           "cv_f1": cv}
    return results


# ── CLI ──
def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cmd_predict(args):
    if args.sessions:
        sessions = rounds_from_sessions(args.sessions)
    else:
        sessions = rounds_from_csv(args.rounds)
    if not sessions:
        raise SystemExit("沒有讀到任何回合")
    variants = load_config(args.config)["jumpy"]["variants"]
    windows = all_windows(sessions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(PRED_COLUMNS)
        for (sid, wid), win in sorted(windows.items()):
            for name, params in variants.items():
                j = judge_window(win, params)
                writer.writerow([DETECTOR, f"rule_{name}", sid, wid,
                                 "" if j["score"] is None else f"{j['score']:.4f}",
                                 "" if j["flag"] is None else j["flag"], j["reason"]])
    flagged = sum(1 for (sid, wid), win in windows.items()
                  if judge_window(win, variants[args.show])["flag"])
    print(f"{len(sessions)} 局、{len(windows)} 個視窗 × {len(variants)} 種規則 → {args.out}")
    print(f"  rule_{args.show} 標記 {flagged} 個視窗")


def cmd_tune(args):
    windows = all_windows(rounds_from_csv(args.rounds))
    labels = {(r["session_id"], int(r["window_id"])): (int(r["y"]), r["fold"], float(r["sample_weight"]))
              for r in read_csv(args.dataset) if r["split"] == "train"}
    missing = [k for k in labels if k not in windows]
    if missing:
        raise SystemExit(f"{len(missing)} 個訓練視窗在 round_summary 找不到，例如 {missing[0]}")
    folds = sorted({v[1] for v in labels.values()})
    results = tune(windows, labels, folds)

    print(f"訓練視窗 {len(labels)} 個、{len(folds)} 折；指標 = 依局加權 F1（資料不足當沒標記）")
    print(f"  {'variant':15}{'CV F1 平均':>10}{'各折':>32}{'全訓練 F1':>11}   參數")
    a_items = [(labels[k][0], judge_window(windows[k], A_RULE)["flag"], labels[k][2]) for k in labels]
    all_items = [(labels[k][0], 1, labels[k][2]) for k in labels]
    print(f"  {'全部都標':15}{'-':>10}{'-':>32}{weighted_f1(all_items):>11.3f}   （下限：規則要明顯高於這個）")
    print(f"  {'a_rule':15}{'-':>10}{'-':>32}{weighted_f1(a_items):>11.3f}   {A_RULE}")
    for family, r in results.items():
        cv = r["cv_f1"]
        print(f"  {family:15}{sum(cv) / len(cv):>10.3f}{' '.join(f'{x:.2f}' for x in cv):>32}"
              f"{r['train_f1']:>11.3f}   {r['params']}")

    config = {"window": WINDOW, "jumpy": {
        "variants": {"a_rule": A_RULE, **{f: r["params"] for f, r in results.items()}},
        "tuning": {"dataset": str(args.dataset).replace("\\", "/"), "metric": "weighted_f1",
                   "cv_f1": {f: [round(x, 4) for x in r["cv_f1"]] for f, r in results.items()},
                   "train_f1": {f: round(r["train_f1"], 4) for f, r in results.items()}},
    }}
    Path(args.config).write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n",
                                 encoding="utf-8")
    print(f"→ {args.config}")


def main():
    ap = argparse.ArgumentParser(description="情境② 亂序翻牌的規則判斷")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict", help="回合 → 每個視窗的判斷（evaluate.py 的預測檔格式）")
    p.add_argument("--rounds", type=Path, default=Path("training/output/round_summary.csv"))
    p.add_argument("--sessions", nargs="+", type=Path, help="改從含 timeline.csv 的資料夾直接算")
    p.add_argument("--config", type=Path, default=ROOT / "benchmark/rules_config.json")
    p.add_argument("--show", default="recent_spread", help="摘要顯示哪一種規則")
    p.add_argument("-o", "--out", type=Path, default=Path("benchmark/output/rule_predictions.csv"))
    t = sub.add_parser("tune", help="用訓練集 5 折選門檻，寫入設定檔")
    t.add_argument("--rounds", type=Path, default=Path("training/output/round_summary.csv"))
    t.add_argument("--dataset", type=Path, default=Path("benchmark/datasets/jumpy.csv"))
    t.add_argument("--config", type=Path, default=ROOT / "benchmark/rules_config.json")
    args = ap.parse_args()
    cmd_predict(args) if args.cmd == "predict" else cmd_tune(args)


if __name__ == "__main__":
    main()
