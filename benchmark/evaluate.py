"""用同一份切分、同一種計分，評估情境偵測器（規則或模型）。欄位與計分方式見 benchmark/README.md。

輸入
  predictions.csv       detector,method,session_id,window_id,score,flag（可給多個檔）
  splits.csv            benchmark/make_splits.py 的輸出
  behavior_windows.csv  training/build_dataset.py 的輸出，提供每個視窗的真值 window_label

每個偵測器（fast／jumpy／repeat）是一個二元判斷：該情境的視窗是正例、normal 視窗是負例；
其他情境的視窗不算進主要成績，另外列在誤觸表。flag 空白代表資料不足、不判斷。

用法（在專案根目錄）：
  python benchmark/evaluate.py predictions.csv --windows training/output/behavior_windows.csv
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

DETECTORS = ("fast", "jumpy", "repeat")
NEGATIVE = "normal"
PRED_COLUMNS = ["detector", "method", "session_id", "window_id", "score", "flag"]
METRIC_COLUMNS = ["level", "group", "detector", "method", "n_pos", "n_neg", "n_missing",
                  "abstain_pos", "abstain_neg", "coverage", "tp", "fp", "fn", "tn",
                  "precision", "recall", "recall_all", "fpr", "f1", "ap"]
CROSS_COLUMNS = ["group", "detector", "method", "true_label", "n", "n_abstain", "n_flagged",
                 "flag_rate"]
ERROR_COLUMNS = ["detector", "method", "population", "player", "session_id", "window_id",
                 "true_label", "error", "score"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


# ── 讀檔與檢查 ──
def parse_predictions(rows, source="predictions"):
    preds = {}
    for i, row in enumerate(rows, start=2):  # 第 1 行是欄名
        where = f"{source} 第 {i} 行"
        missing = [c for c in PRED_COLUMNS if c not in row]
        if missing:
            raise ValueError(f"{where}：缺欄位 {', '.join(missing)}")
        detector = row["detector"].strip()
        if detector not in DETECTORS:
            raise ValueError(f"{where}：detector 要是 {'/'.join(DETECTORS)}，收到 {detector!r}")
        flag = row["flag"].strip()
        if flag not in ("1", "0", ""):
            raise ValueError(f"{where}：flag 要是 1、0 或空白（資料不足），收到 {flag!r}")
        score = row["score"].strip()
        key = (detector, row["method"].strip(), row["session_id"].strip(), int(row["window_id"]))
        if key in preds:
            raise ValueError(f"{where}：重複的預測 {key}")
        preds[key] = {"flag": int(flag) if flag else None,
                      "score": float(score) if score else None}
    return preds


def load_windows(rows):
    return {(r["session_id"], int(r["window_id"])): r["window_label"] for r in rows}


def select_windows(windows, splits, split, deck):
    """挑出要評估的視窗：指定的 split 與牌組。回傳 [(session_id, window_id, label, split_row)]。"""
    selected, unknown = [], set()
    for (session, window_id), label in sorted(windows.items()):
        info = splits.get(session)
        if info is None:
            unknown.add(session)
            continue
        if split != "all" and info["split"] != split:
            continue
        if deck != "all" and info["deck"] != deck:
            continue
        selected.append((session, window_id, label, info))
    return selected, unknown


# ── 計分 ──
def ratio(a, b):
    return a / b if b else None


def average_precision(items):
    """依分數由高到低掃門檻，AP = Σ(ΔRecall × Precision)；同分一起算。只用有分數的項目。"""
    scored = sorted(((s, pos) for pos, _, s in items if s is not None), key=lambda x: -x[0])
    n_pos = sum(pos for _, pos in scored)
    if not n_pos:
        return None
    ap, tp, fp, prev_recall, i = 0.0, 0, 0, 0.0, 0
    while i < len(scored):
        j = i
        while j < len(scored) and scored[j][0] == scored[i][0]:
            tp += scored[j][1]
            fp += not scored[j][1]
            j += 1
        recall = tp / n_pos
        ap += (recall - prev_recall) * tp / (tp + fp)
        prev_recall, i = recall, j
    return ap


def binary_metrics(items):
    """items：[(是否正例, flag 1/0/None, score)]。flag None 是不判斷，不進混淆矩陣，另計覆蓋率。"""
    pos = [x for x in items if x[0]]
    neg = [x for x in items if not x[0]]
    covered = [x for x in items if x[1] is not None]
    tp = sum(1 for p, f, _ in covered if p and f)
    fp = sum(1 for p, f, _ in covered if not p and f)
    fn = sum(1 for p, f, _ in covered if p and not f)
    tn = sum(1 for p, f, _ in covered if not p and not f)
    return {
        "n_pos": len(pos), "n_neg": len(neg),
        "abstain_pos": sum(1 for x in pos if x[1] is None),
        "abstain_neg": sum(1 for x in neg if x[1] is None),
        "coverage": ratio(len(covered), len(items)),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "recall_all": ratio(tp, len(pos)),  # 資料不足也當漏報
        "fpr": ratio(fp, fp + tn), "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "ap": average_precision(items),
    }


def session_items(records, detector, threshold):
    """一局：被判斷的視窗中標記比例 ≥ threshold 就算這局有該情境；分數 = 標記比例。
    真值用 splits.csv 的整局情境。"""
    by_session = defaultdict(list)
    for r in records:
        by_session[r["session_id"]].append(r)
    items = []
    for rs in by_session.values():
        label = rs[0]["scenario"]
        if label not in (detector, NEGATIVE):
            continue
        flags = [r["flag"] for r in rs if r["flag"] is not None]
        rate = sum(flags) / len(flags) if flags else None
        items.append((label == detector, None if rate is None else int(rate >= threshold), rate))
    return items


def population_of(info, separate_scripted):
    """--separate-scripted：source 含 scripted 的局（腳本產生）另成 scripted 組。"""
    if separate_scripted and "scripted" in info.get("source", ""):
        return "scripted"
    return info["population"]


def evaluate(preds, windows, splits, split="test", deck="all", session_threshold=0.5,
             separate_scripted=False):
    selected, unknown_sessions = select_windows(windows, splits, split, deck)
    unknown_preds = sorted({k[2:] for k in preds if k[2:] not in windows})
    if unknown_preds:
        raise ValueError(f"有 {len(unknown_preds)} 筆預測對不到 behavior_windows 的視窗，"
                         f"例如 {unknown_preds[0]}；確認兩邊用同一份資料與視窗參數")

    metrics, cross, errors = [], [], []
    for detector, method in sorted({k[:2] for k in preds}):
        records = []
        for session, window_id, label, info in selected:
            p = preds.get((detector, method, session, window_id))
            records.append({"session_id": session, "window_id": window_id, "label": label,
                            "scenario": info["scenario"], "player": info["player"],
                            "population": population_of(info, separate_scripted),
                            "missing": p is None,
                            "flag": p["flag"] if p else None, "score": p["score"] if p else None})
        groups = defaultdict(list)
        for r in records:  # 真人和腳本分開報；分開時另加 all 組（全部合計）
            groups[r["population"]].append(r)
            groups[f"{r['population']}/{r['player']}"].append(r)
            if separate_scripted:
                groups["all"].append(r)

        for group, rs in sorted(groups.items()):
            scored = [r for r in rs if r["label"] in (detector, NEGATIVE)]
            row = binary_metrics([(r["label"] == detector, r["flag"], r["score"]) for r in scored])
            metrics.append({"level": "window", "group": group, "detector": detector,
                            "method": method, "n_missing": sum(r["missing"] for r in scored),
                            **row})
            row = binary_metrics(session_items(rs, detector, session_threshold))
            metrics.append({"level": "session", "group": group, "detector": detector,
                            "method": method, "n_missing": "", **row})
            for label in sorted({r["label"] for r in rs}):
                of_label = [r for r in rs if r["label"] == label]
                flags = [r["flag"] for r in of_label if r["flag"] is not None]
                cross.append({"group": group, "detector": detector, "method": method,
                              "true_label": label, "n": len(of_label),
                              "n_abstain": len(of_label) - len(flags), "n_flagged": sum(flags),
                              "flag_rate": ratio(sum(flags), len(flags))})

        for r in records:
            if r["flag"] is None or r["label"] not in (detector, NEGATIVE):
                continue
            positive = r["label"] == detector
            if bool(r["flag"]) != positive:
                errors.append({"detector": detector, "method": method,
                               "population": r["population"], "player": r["player"],
                               "session_id": r["session_id"], "window_id": r["window_id"],
                               "true_label": r["label"], "error": "FN" if positive else "FP",
                               "score": r["score"]})
    return {"metrics": metrics, "cross": cross, "errors": errors,
            "n_selected": len(selected), "unknown_sessions": sorted(unknown_sessions)}


# ── 輸出 ──
def write_table(path, columns, rows):
    def cell(v):
        return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else v)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([cell(r[c]) for c in columns])


def print_summary(result):
    def fmt(v):
        return "   -  " if v is None else f"{v:6.3f}"
    print(f"{'level':8}{'group':10}{'detector':9}{'method':30}"
          f"{'n+/n-':>9}{'cover':>7}{'P':>7}{'R':>7}{'F1':>7}{'AP':>7}")
    for m in result["metrics"]:
        if "/" in m["group"]:  # 逐玩家的結果只寫進 metrics.csv
            continue
        print(f"{m['level']:8}{m['group']:10}{m['detector']:9}{m['method']:30}"
              f"{str(m['n_pos']) + '/' + str(m['n_neg']):>9}{fmt(m['coverage'])} "
              f"{fmt(m['precision'])} {fmt(m['recall'])} {fmt(m['f1'])} {fmt(m['ap'])}")


def main():
    ap = argparse.ArgumentParser(description="情境偵測器評估（規則與模型共用）")
    ap.add_argument("predictions", nargs="+", type=Path)
    ap.add_argument("--windows", type=Path, default=Path("training/output/behavior_windows.csv"))
    ap.add_argument("--splits", type=Path, default=Path("benchmark/splits.csv"))
    ap.add_argument("--split", choices=("test", "train", "all"), default="test",
                    help="評估哪一邊；調門檻只能看 train")
    ap.add_argument("--deck", default="all", help="只評估這個牌組，例如 random16；all = 全部")
    ap.add_argument("--session-threshold", type=float, default=0.5,
                    help="一局被標記視窗的比例 ≥ 這個值，就算這局有該情境")
    ap.add_argument("--separate-scripted", action="store_true",
                    help="腳本產生的局（source 含 scripted）另列 scripted 組，並加 all 組")
    ap.add_argument("-o", "--out", type=Path, default=Path("benchmark/output"))
    args = ap.parse_args()

    preds = {}
    for path in args.predictions:
        for key, value in parse_predictions(read_csv(path), source=path.name).items():
            if key in preds:
                raise SystemExit(f"{path.name}：和其他預測檔重複 {key}")
            preds[key] = value
    splits = {r["session_id"]: r for r in read_csv(args.splits)}
    windows = load_windows(read_csv(args.windows))
    try:
        result = evaluate(preds, windows, splits, args.split, args.deck, args.session_threshold,
                          args.separate_scripted)
    except ValueError as e:
        raise SystemExit(str(e))
    if not result["n_selected"]:
        raise SystemExit(f"沒有符合 split={args.split}、deck={args.deck} 的視窗")

    args.out.mkdir(parents=True, exist_ok=True)
    write_table(args.out / "metrics.csv", METRIC_COLUMNS, result["metrics"])
    write_table(args.out / "cross_trigger.csv", CROSS_COLUMNS, result["cross"])
    write_table(args.out / "errors.csv", ERROR_COLUMNS, result["errors"])
    print(f"split={args.split}  deck={args.deck}  視窗 {result['n_selected']} 個 → {args.out}")
    if result["unknown_sessions"]:
        print(f"  略過 {len(result['unknown_sessions'])} 局：不在 splits.csv")
    print_summary(result)


if __name__ == "__main__":
    main()
