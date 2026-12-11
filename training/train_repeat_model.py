"""Train and evaluate the Scenario 3 (repeat) ML detector on data/sim.

Uses the exact same `SessionStateTracker` and `extract_window_features` from
`repeat_detector.py` so training and live/offline inference have zero skew.

Splits strictly by session_id (no overlapping window leakage across train/test),
runs 5-fold session-grouped cross-validation on the training split to select
model family, hyperparameters, and decision threshold, then evaluates once on
the held-out test split and saves `models/repeat_detector.joblib`.

Usage:
  python training/train_repeat_model.py
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from repeat_detector import (
    DEFAULT_MODEL_PATH,
    REPEAT_FEATURES,
    WINDOW_SIZE,
    SessionStateTracker,
    extract_window_features,
)


def load_all_windows(data_dir: Path) -> list[dict]:
    """Load all sessions under data_dir and extract 4-round feature windows."""
    sessions = sorted({p.parent for p in data_dir.rglob("timeline.csv")})
    if not sessions:
        raise SystemExit(f"No timeline.csv sessions found under {data_dir}")

    rows = []
    for folder in sessions:
        meta_path = folder / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        rows_n = int(meta.get("rows", 2))
        cols_n = int(meta.get("cols", 4))
        scenario = folder.parent.name
        labels_path = folder / "labels.csv"
        if labels_path.is_file():
            with open(labels_path, newline="", encoding="utf-8-sig") as f:
                labels = [r["label"] for r in csv.DictReader(f)]
            if labels:
                scenario = Counter(labels).most_common(1)[0][0]
        player = meta.get("player", "unknown")

        tracker = SessionStateTracker(rows_n, cols_n)
        with open(folder / "timeline.csv", newline="", encoding="utf-8-sig") as f:
            for ev in csv.DictReader(f):
                tracker.process_event(
                    ev["event"],
                    ev.get("slot_id", ""),
                    ev.get("card_id", ""),
                    float(ev["time_s"]),
                )

        valid = tracker.valid_rounds
        for end in range(WINDOW_SIZE, len(valid) + 1):
            win = valid[end - WINDOW_SIZE : end]
            feats = extract_window_features(win, rows_n, cols_n)
            rows.append({
                "session_id": folder.name,
                "player": player,
                "scenario": scenario,
                "board": f"{rows_n}x{cols_n}",
                "window_id": end - WINDOW_SIZE + 1,
                "unseen_available": win[-1].unseen_after,
                "win_matches": sum(1 for r in win if r.matched),
                **feats,
            })
    return rows


def split_by_session(rows: list[dict], test_frac: float = 0.2, n_folds: int = 5):
    """Deterministic session-level train/test split + 5-fold train assignment."""
    sess_meta = {}
    sess_counts = Counter(r["session_id"] for r in rows)
    for r in rows:
        sess_meta[r["session_id"]] = (r["player"], r["scenario"])

    by_group = defaultdict(list)
    for sid, group in sorted(sess_meta.items()):
        by_group[group].append(sid)

    test_sessions = set()
    train_sessions_by_scen = defaultdict(list)
    for (player, scenario), sids in sorted(by_group.items()):
        k_test = max(1, round(len(sids) * test_frac))
        total_w = sum(sess_counts[s] for s in sids)
        target_w = total_w * test_frac
        best_combo = min(
            itertools.combinations(sids, k_test),
            key=lambda combo: abs(sum(sess_counts[s] for s in combo) - target_w),
        )
        test_sessions.update(best_combo)
        for s in sids:
            if s not in test_sessions:
                train_sessions_by_scen[scenario].append(s)

    # Greedy length-balanced assignment of train sessions to folds
    fold_of = {}
    for scenario, sids in sorted(train_sessions_by_scen.items()):
        ordered = sorted(sids, key=lambda s: (-sess_counts[s], s))
        fold_loads = [0] * n_folds
        fold_counts = [0] * n_folds
        for sid in ordered:
            f = min(range(n_folds), key=lambda idx: (fold_counts[idx], fold_loads[idx], idx))
            fold_of[sid] = f
            fold_loads[f] += sess_counts[sid]
            fold_counts[f] += 1

    for r in rows:
        sid = r["session_id"]
        if sid in test_sessions:
            r["split"] = "test"
            r["fold"] = -1
        else:
            r["split"] = "train"
            r["fold"] = fold_of[sid]
    return rows


def add_sample_weights(rows: list[dict]) -> None:
    """Equalize session influence within each split."""
    per_sess = Counter((r["split"], r["session_id"]) for r in rows)
    per_split = Counter(r["split"] for r in rows)
    sess_in_split = Counter(split for split, _ in per_sess)
    for r in rows:
        sp = r["split"]
        r["sample_weight"] = per_split[sp] / (
            sess_in_split[sp] * per_sess[(sp, r["session_id"])]
        )


def score_model(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def candidate_specs():
    specs = []
    for c in (0.01, 0.1, 1.0, 10.0):
        specs.append((f"svm_linear_C={c}", lambda c=c: make_pipeline(
            StandardScaler(), SVC(kernel="linear", C=c, class_weight="balanced", random_state=42)
        )))
    for c in (0.1, 1.0, 10.0):
        for g in ("scale", 0.05, 0.1):
            specs.append((f"svm_rbf_C={c}_g={g}", lambda c=c, g=g: make_pipeline(
                StandardScaler(), SVC(kernel="rbf", C=c, gamma=g, class_weight="balanced", random_state=42)
            )))
    for c in (0.1, 1.0, 10.0):
        specs.append((f"logreg_C={c}", lambda c=c: make_pipeline(
            StandardScaler(), LogisticRegression(C=c, max_iter=1000, class_weight="balanced", random_state=42)
        )))
    for depth in (4, 6, None):
        for leaf in (2, 5):
            specs.append((f"rf_d={depth}_leaf={leaf}", lambda d=depth, l=leaf: RandomForestClassifier(
                n_estimators=200, max_depth=d, min_samples_leaf=l,
                class_weight="balanced_subsample", random_state=42, n_jobs=1,
            )))
    return specs


def fit_with_weights(estimator, X, y, w):
    if hasattr(estimator, "named_steps"):
        last_name = list(estimator.named_steps)[-1]
        estimator.fit(X, y, **{f"{last_name}__sample_weight": w})
    else:
        estimator.fit(X, y, sample_weight=w)


def best_threshold(scores: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    candidates = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 91)))
    best_thr, best_f1 = float(candidates[0]), -1.0
    for thr in candidates:
        pred = (scores >= thr).astype(int)
        if pred.sum() == 0:
            continue
        f1 = float(f1_score(y, pred, sample_weight=w, zero_division=0))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, best_f1


def eval_binary(y_true: np.ndarray, pred: np.ndarray, scores: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (pred == 1)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    fn = int(((y_true == 1) & (pred == 0)).sum())
    tn = int(((y_true == 0) & (pred == 0)).sum())
    return {
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "ap": float(average_precision_score(y_true, scores)),
    }


def main():
    ap = argparse.ArgumentParser(description="Train Scenario 3 (repeat) ML detector.")
    ap.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "sim")
    ap.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    args = ap.parse_args()

    all_rows = load_all_windows(args.data)
    binary_rows = [r for r in all_rows if r["scenario"] in ("repeat", "normal")]
    for r in binary_rows:
        r["y"] = int(r["scenario"] == "repeat")
    split_by_session(binary_rows, test_frac=0.2, n_folds=5)
    add_sample_weights(binary_rows)

    train_rows = [r for r in binary_rows if r["split"] == "train"]
    test_rows = [r for r in binary_rows if r["split"] == "test"]
    print(f"Loaded {len(binary_rows)} repeat/normal windows: train={len(train_rows)}, test={len(test_rows)}")

    X_train = np.array([[r[f] for f in REPEAT_FEATURES] for r in train_rows], dtype=float)
    y_train = np.array([r["y"] for r in train_rows], dtype=int)
    w_train = np.array([r["sample_weight"] for r in train_rows], dtype=float)
    folds = np.array([r["fold"] for r in train_rows], dtype=int)

    X_test = np.array([[r[f] for f in REPEAT_FEATURES] for r in test_rows], dtype=float)
    y_test = np.array([r["y"] for r in test_rows], dtype=int)

    cv_results = []
    for name, builder in candidate_specs():
        oof = np.zeros(len(train_rows), dtype=float)
        for f in range(5):
            tr_mask = folds != f
            va_mask = folds == f
            est = builder()
            fit_with_weights(est, X_train[tr_mask], y_train[tr_mask], w_train[tr_mask])
            oof[va_mask] = score_model(est, X_train[va_mask])
        ap_w = float(average_precision_score(y_train, oof, sample_weight=w_train))
        thr, f1_w = best_threshold(oof, y_train, w_train)
        cv_results.append((ap_w, f1_w, thr, name, builder))

    cv_results.sort(key=lambda x: (x[0], x[1]), reverse=True)
    print("\nTop 5 models on 5-fold session-grouped CV (weighted AP / F1):")
    for ap_w, f1_w, thr, name, _ in cv_results[:5]:
        print(f"  {name:<26} AP={ap_w:.3f}  F1={f1_w:.3f}  thr={thr:+.4f}")

    best_ap, best_f1, chosen_thr, best_name, best_builder = cv_results[0]
    final_model = best_builder()
    fit_with_weights(final_model, X_train, y_train, w_train)

    test_scores = score_model(final_model, X_test)
    test_pred = (test_scores >= chosen_thr).astype(int)
    win_metrics = eval_binary(y_test, test_pred, test_scores)

    # Session-level evaluation (majority / >= 50% windows triggered)
    by_sess = defaultdict(list)
    for r, p in zip(test_rows, test_pred):
        by_sess[(r["session_id"], r["y"])].append(p)
    s_tp = sum(1 for (_, y), ps in by_sess.items() if y == 1 and sum(ps) / len(ps) >= 0.5)
    s_fn = sum(1 for (_, y), ps in by_sess.items() if y == 1 and sum(ps) / len(ps) < 0.5)
    s_fp = sum(1 for (_, y), ps in by_sess.items() if y == 0 and sum(ps) / len(ps) >= 0.5)
    s_tn = sum(1 for (_, y), ps in by_sess.items() if y == 0 and sum(ps) / len(ps) < 0.5)

    # Cross-trigger on fast & jumpy
    other_rows = [r for r in all_rows if r["scenario"] in ("fast", "jumpy")]
    cross_rates = {}
    for scen in ("fast", "jumpy"):
        sub = [r for r in other_rows if r["scenario"] == scen]
        if sub:
            Xs = np.array([[r[f] for f in REPEAT_FEATURES] for r in sub], dtype=float)
            ps = (score_model(final_model, Xs) >= chosen_thr).astype(int)
            cross_rates[scen] = float(ps.mean())

    print(f"\nSelected model: {best_name} (threshold={chosen_thr:+.4f})")
    print(f"Held-out Test (window level): P={win_metrics['precision']:.3f} R={win_metrics['recall']:.3f} "
          f"F1={win_metrics['f1']:.3f} AP={win_metrics['ap']:.3f} normal_FPR={win_metrics['fpr']:.3f} "
          f"(TP={win_metrics['tp']} FP={win_metrics['fp']} FN={win_metrics['fn']} TN={win_metrics['tn']})")
    print(f"Held-out Test (session level): TP={s_tp} FP={s_fp} FN={s_fn} TN={s_tn}")
    print(f"Cross-trigger rates (window level): {cross_rates}")

    # Board-size breakdown on test set
    for b in sorted({r["board"] for r in test_rows}):
        idx = [i for i, r in enumerate(test_rows) if r["board"] == b]
        if len(set(y_test[idx])) == 2:
            bm = eval_binary(y_test[idx], test_pred[idx], test_scores[idx])
            print(f"  Board {b}: F1={bm['f1']:.3f} P={bm['precision']:.3f} R={bm['recall']:.3f} FPR={bm['fpr']:.3f}")

    bundle = {
        "model": final_model,
        "model_name": best_name,
        "features": list(REPEAT_FEATURES),
        "threshold": chosen_thr,
        "detector": "repeat",
        "report": {
            "cv_weighted_ap": best_ap,
            "cv_weighted_f1": best_f1,
            "test_window_metrics": win_metrics,
            "test_session_counts": {"tp": s_tp, "fp": s_fp, "fn": s_fn, "tn": s_tn},
            "cross_trigger_rates": cross_rates,
            "train_windows": len(train_rows),
            "test_windows": len(test_rows),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out)
    print(f"\nSaved trained model bundle to {args.out}")


if __name__ == "__main__":
    main()
