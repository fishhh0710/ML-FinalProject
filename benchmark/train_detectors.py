"""用 benchmark 的共用切分重新訓練情境①、③的模型，輸出 evaluate.py 的預測檔。

情境① 沿用 fast_detector.py 的逐回合特徵與 training/train_fast_model.py 的候選模型；
情境③ 沿用 repeat_detector.py 的視窗特徵與 training/train_repeat_model.py 的候選模型。
只把「切分」和「判斷單位」換成和情境②相同：

  - 切分、折號：benchmark/splits.csv（只用 split=train 的局訓練、選模型、挑門檻）
  - 判斷單位：behavior_windows.csv 的 4 回合視窗；情境①的視窗分數 = 4 回合模型分數的平均
  - 選模型：折外分數的加權 AP；門檻：折外分數加權 F1 最高者。權重讓每局總份量相同
  - 規則基準：情境① 平均停頓 ≤ 門檻（門檻同樣只用訓練集挑）；情境③ repeat_detector 的備用規則

用法（在專案根目錄，先跑過 training/build_dataset.py）：
  python benchmark/train_detectors.py
  python benchmark/evaluate.py benchmark/output/fast_predictions.csv benchmark/output/repeat_predictions.csv
"""
import argparse
import csv
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fast_detector import FAST_FEATURES, load_session, predict_scores  # noqa: E402
from repeat_detector import REPEAT_FEATURES  # noqa: E402
from training import train_fast_model, train_repeat_model  # noqa: E402

# train_fast_model 的 LogisticRegression(C=...) 在新版 scikit-learn 會發 FutureWarning，結果不受影響
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

PRED_COLUMNS = ["detector", "method", "session_id", "window_id", "score", "flag"]
NEGATIVE = "normal"


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_predictions(path, preds):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PRED_COLUMNS)
        writer.writeheader()
        for p in preds:
            writer.writerow({**p, "score": "" if p["score"] is None else f"{p['score']:.6f}",
                             "flag": "" if p["flag"] is None else p["flag"]})


# ── 共用：權重、門檻、交叉驗證 ──
def session_weights(session_ids):
    """每局總權重相同、平均為 1（同 benchmark 的 sample_weight）。"""
    counts = Counter(session_ids)
    return np.array([len(session_ids) / (len(counts) * counts[s]) for s in session_ids])


def best_threshold(y, scores, weights):
    """加權 F1 最高的門檻；同分時取精確率高、門檻高者。"""
    precision, recall, thresholds = precision_recall_curve(y, scores, sample_weight=weights)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    best = max(range(len(thresholds)), key=lambda i: (f1[i], precision[i], thresholds[i]))
    return float(thresholds[best]), float(f1[best])


def select_model(specs, fit_fold, folds):
    """每個候選模型做折外預測，回傳依加權 AP 排序的 [(ap, f1, threshold, name, builder)]。

    fit_fold(builder, f) 用第 f 折以外的訓練局配適，回傳第 f 折各視窗的分數（依 folds 的順序）。"""
    y, w, fold_ids = folds["y"], folds["w"], folds["fold"]
    ranking = []
    for name, builder in specs:
        oof = np.full(len(y), np.nan)
        for f in sorted(set(fold_ids)):
            oof[fold_ids == f] = fit_fold(builder, f)
        if not np.all(np.isfinite(oof)):
            raise ValueError(f"{name}：有視窗沒有折外分數")
        ap = float(average_precision_score(y, oof, sample_weight=w))
        threshold, f1 = best_threshold(y, oof, w)
        ranking.append((ap, f1, threshold, name, builder))
    ranking.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return ranking


def load_splits(path):
    splits = {r["session_id"]: r for r in read_csv(path)}
    if not splits:
        raise SystemExit(f"{path} 是空的")
    return splits


def session_folders(data, splits):
    folders = {p.parent.name: p.parent for p in Path(data).rglob("timeline.csv")}
    missing = sorted(set(splits) - set(folders))
    if missing:
        raise SystemExit(f"splits.csv 有 {len(missing)} 局在 {data} 找不到，例如 {missing[0]}")
    return {s: folders[s] for s in splits}


def print_ranking(title, ranking):
    print(f"{title}：交叉驗證（折外加權 AP / F1）前 5 名")
    for ap, f1, threshold, name, _ in ranking[:5]:
        print(f"  {name:<24} AP={ap:.3f}  F1={f1:.3f}  門檻={threshold:+.4f}")


# ── 情境① 翻牌太快：逐回合模型，視窗分數 = 4 回合平均 ──
def fast_rounds(folders):
    """{session_id: {round_id: 特徵列}}；只收有真正停頓時間（模擬點擊或人工標註）的回合。"""
    rounds = {}
    for session, folder in folders.items():
        rows, _, _ = load_session(folder)
        rounds[session] = {r["round_id"]: r for r in rows
                           if r["timing_source"] in ("sim_click", "manual")}
    return rounds


def window_round_ids(windows_path, sessions):
    """{(session_id, window_id): [round_id, ...]}，取自 behavior_windows.csv。"""
    result = {}
    for r in read_csv(windows_path):
        if r["session_id"] in sessions:
            start, end = int(r["start_round_id"]), int(r["end_round_id"])
            result[(r["session_id"], int(r["window_id"]))] = list(range(start, end + 1))
    return result


def train_fast(splits, folders, windows_path, seed):
    rounds = fast_rounds(folders)
    windows = window_round_ids(windows_path, splits)
    # 4 回合都有停頓時間的視窗才判斷，否則當資料不足
    usable = {k: ids for k, ids in windows.items() if all(i in rounds[k[0]] for i in ids)}

    train_sessions = [s for s, r in splits.items()
                      if r["split"] == "train" and r["scenario"] in ("fast", NEGATIVE)]
    train_rounds = [rounds[s][i] for s in train_sessions for i in sorted(rounds[s])]
    train_windows = sorted(k for k in usable if k[0] in train_sessions)
    X_round = np.array([[r[f] for f in FAST_FEATURES] for r in train_rounds], dtype=float)
    y_round = np.array([splits[r["session_id"]]["scenario"] == "fast" for r in train_rounds], dtype=int)
    round_fold = np.array([int(splits[r["session_id"]]["fold"]) for r in train_rounds])

    win_sessions = [s for s, _ in train_windows]
    folds = {"y": np.array([splits[s]["scenario"] == "fast" for s in win_sessions], dtype=int),
             "w": session_weights(win_sessions),
             "fold": np.array([int(splits[s]["fold"]) for s in win_sessions])}

    def window_scores(round_scores, keys):
        return np.array([np.mean([round_scores[(s, i)] for i in usable[(s, w)]]) for s, w in keys])

    def fit_fold(builder, f):
        fit_rows = round_fold != f
        model = builder()
        train_fast_model.fit_weighted(model, X_round[fit_rows], y_round[fit_rows],
                                      session_weights([train_rounds[i]["session_id"]
                                                       for i in np.flatnonzero(fit_rows)]))
        held_rounds = np.flatnonzero(~fit_rows)
        scores = dict(zip(((train_rounds[i]["session_id"], train_rounds[i]["round_id"])
                           for i in held_rounds), predict_scores(model, X_round[held_rounds])))
        keys = [train_windows[i] for i in np.flatnonzero(folds["fold"] == f)]
        return window_scores(scores, keys)

    ranking = select_model(train_fast_model.specs(seed), fit_fold, folds)
    print_ranking("情境1 翻牌太快 (fast)", ranking)
    _, _, threshold, name, builder = ranking[0]
    model = builder()
    train_fast_model.fit_weighted(model, X_round, y_round,
                                  session_weights([r["session_id"] for r in train_rounds]))

    # 規則基準：視窗平均停頓越短越像太快，分數 = −平均停頓
    def mean_pause(key):
        return float(np.mean([rounds[key[0]][i]["pause_s"] for i in usable[key]]))
    rule_threshold, rule_f1 = best_threshold(
        folds["y"], np.array([-mean_pause(k) for k in train_windows]), folds["w"])
    print(f"  規則：平均停頓 <= {-rule_threshold:.3f} 秒（訓練集加權 F1 {rule_f1:.3f}）")

    all_rounds = [(s, i) for s in splits for i in sorted(rounds[s])]
    X_all = np.array([[rounds[s][i][f] for f in FAST_FEATURES] for s, i in all_rounds], dtype=float)
    scores = dict(zip(all_rounds, predict_scores(model, X_all)))
    method = f"model_{name}"
    preds = []
    for key in sorted(windows):
        session, window_id = key
        if key in usable:
            score = float(np.mean([scores[(session, i)] for i in usable[key]]))
            rule_score = -mean_pause(key)
            preds.append(prediction("fast", method, key, score, threshold))
            preds.append(prediction("fast", "rule_pause", key, rule_score, rule_threshold))
        else:
            preds.append(prediction("fast", method, key, None, None))
            preds.append(prediction("fast", "rule_pause", key, None, None))
    bundle = {"model": model, "features": list(FAST_FEATURES), "detector": "fast",
              "model_name": name, "window_threshold": threshold, "window_size": 4,
              "aggregate": "4 回合模型分數平均 ≥ window_threshold",
              "rule_pause_max_s": -rule_threshold, "splits": "benchmark/splits.csv"}
    return preds, bundle


# ── 情境③ 一直翻同一張：視窗模型 ──
REPEAT_RULE = "rule_owner"


def repeat_rule(feats):
    """repeat_detector.RepeatDetector 沒有模型檔時的備用規則。"""
    return int(feats["max_slot_repeat"] >= 3 or feats["distinct_slots"] <= 4
               or (feats["repeats_prev_sum"] >= 3 and feats["flip_spread"] <= 0.45))


def train_repeat(splits, data):
    rows = [r for r in train_repeat_model.load_all_windows(Path(data)) if r["session_id"] in splits]
    train = [r for r in rows if splits[r["session_id"]]["split"] == "train"
             and splits[r["session_id"]]["scenario"] in ("repeat", NEGATIVE)]
    X = np.array([[r[f] for f in REPEAT_FEATURES] for r in train], dtype=float)
    folds = {"y": np.array([splits[r["session_id"]]["scenario"] == "repeat" for r in train], dtype=int),
             "w": session_weights([r["session_id"] for r in train]),
             "fold": np.array([int(splits[r["session_id"]]["fold"]) for r in train])}

    def fit_fold(builder, f):
        train_mask, held_mask = folds["fold"] != f, folds["fold"] == f
        model = builder()
        train_repeat_model.fit_with_weights(
            model, X[train_mask], folds["y"][train_mask],
            session_weights([train[i]["session_id"] for i in np.flatnonzero(train_mask)]))
        return train_repeat_model.score_model(model, X[held_mask])

    ranking = select_model(train_repeat_model.candidate_specs(), fit_fold, folds)
    print_ranking("情境3 一直翻同一張 (repeat)", ranking)
    _, _, threshold, name, builder = ranking[0]
    model = builder()
    train_repeat_model.fit_with_weights(model, X, folds["y"], folds["w"])

    X_all = np.array([[r[f] for f in REPEAT_FEATURES] for r in rows], dtype=float)
    scores = train_repeat_model.score_model(model, X_all)
    method = f"model_{name}"
    preds = []
    for r, score in zip(rows, scores):
        key = (r["session_id"], r["window_id"])
        preds.append(prediction("repeat", method, key, float(score), threshold))
        hit = repeat_rule(r)
        preds.append({"detector": "repeat", "method": REPEAT_RULE, "session_id": key[0],
                      "window_id": key[1], "score": float(hit), "flag": hit})
    bundle = {"model": model, "features": list(REPEAT_FEATURES), "detector": "repeat",
              "model_name": name, "threshold": threshold, "splits": "benchmark/splits.csv"}
    return preds, bundle


def prediction(detector, method, key, score, threshold):
    flag = None if score is None else int(score >= threshold)
    return {"detector": detector, "method": method, "session_id": key[0], "window_id": key[1],
            "score": score, "flag": flag}


def main():
    ap = argparse.ArgumentParser(description="用 benchmark 的切分重新訓練情境①、③的模型")
    ap.add_argument("--detector", choices=("fast", "repeat", "all"), default="all")
    ap.add_argument("--data", type=Path, default=Path("data/sim"))
    ap.add_argument("--splits", type=Path, default=Path("benchmark/splits.csv"))
    ap.add_argument("--windows", type=Path, default=Path("training/output/behavior_windows.csv"),
                    help="training/build_dataset.py 的輸出；情境①用它的回合範圍組成視窗")
    ap.add_argument("--seed", type=int, default=train_fast_model.SEED)
    ap.add_argument("-o", "--out", type=Path, default=Path("benchmark/output"))
    ap.add_argument("--model-dir", type=Path, default=Path("benchmark/models"))
    args = ap.parse_args()

    splits = load_splits(args.splits)
    folders = session_folders(args.data, splits)
    jobs = []
    if args.detector in ("fast", "all"):
        jobs.append(("fast", lambda: train_fast(splits, folders, args.windows, args.seed)))
    if args.detector in ("repeat", "all"):
        jobs.append(("repeat", lambda: train_repeat(splits, args.data)))

    args.model_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for detector, run in jobs:
        preds, bundle = run()
        out = args.out / f"{detector}_predictions.csv"
        write_predictions(out, preds)
        joblib.dump(bundle, args.model_dir / f"{detector}.joblib")
        flagged = defaultdict(int)
        for p in preds:
            flagged[p["method"]] += p["flag"] or 0
        print(f"  → {out}（{len(preds)} 列；標記數 {dict(flagged)}）\n")
        outputs.append(out.as_posix())
    print("評估：python benchmark/evaluate.py " + " ".join(outputs))


if __name__ == "__main__":
    main()
