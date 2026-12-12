"""Train scenario 1 with timing + causal board context, grouped by session.

python training/train_fast_model.py --include-remote-data
The older pause-only run_case1.py experiment is preserved separately.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import random
import sys

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fast_detector import CONTEXT_FEATURES, FAST_FEATURES, TIME_FEATURES, predict_scores, write_csv
from training.audit_fast_data import audit, write_audit_report

SEED = 113062213


def session_split(rows, seed):
    """Hold out ~20% sessions within player x label; a singleton stays in train."""
    groups = defaultdict(set)
    labels = defaultdict(set)
    for r in rows:
        groups[(r["player"], r["label"])].add(r["session_id"])
        labels[r["session_id"]].add(r["label"])
    if any(len(v) != 1 for v in labels.values()):
        raise ValueError("Mixed-label sessions need an explicit grouped split policy")
    rng = random.Random(seed)
    held = set()
    for _, ids in sorted(groups.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_test = min(len(ids) - 1, max(1, round(0.2 * len(ids)))) if len(ids) > 1 else 0
        held.update(ids[:n_test])
    return np.array(["test" if r["session_id"] in held else "train" for r in rows])


def session_weights(rows):
    counts = Counter(r["session_id"] for r in rows)
    return np.array([len(rows) / (len(counts) * counts[r["session_id"]]) for r in rows])


def metrics(y, pred, scores=None, weights=None):
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0,
                                               sample_weight=weights)
    cm = confusion_matrix(y, pred, labels=[0, 1], sample_weight=weights)
    tn, fp, fn, tp = cm.ravel()
    result = {"n": len(y), "positive": int(np.sum(y)), "negative": int(len(y) - np.sum(y)),
              "accuracy": float(accuracy_score(y, pred, sample_weight=weights)),
              "precision": float(p), "recall": float(r), "f1": float(f1),
              "fpr": float(fp / (fp + tn)) if fp + tn else None,
              "confusion_matrix": cm.tolist()}
    if scores is not None and len(set(y)) == 2:
        result["ap"] = float(average_precision_score(y, scores, sample_weight=weights))
    return result


def best_threshold(y, scores, weights):
    precision, recall, thresholds = precision_recall_curve(y, scores, sample_weight=weights)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    best = max(range(len(thresholds)), key=lambda i: (f1[i], precision[i], thresholds[i]))
    return float(thresholds[best])


def specs(seed):
    return [
        ("logreg_C0.1", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=seed))),
        ("logreg_C1", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=seed))),
        ("svm_linear_C0.1", lambda: make_pipeline(StandardScaler(), SVC(kernel="linear", C=0.1))),
        ("svm_linear_C1", lambda: make_pipeline(StandardScaler(), SVC(kernel="linear", C=1))),
        ("rf_depth4_leaf5", lambda: RandomForestClassifier(n_estimators=160, max_depth=4, min_samples_leaf=5, random_state=seed, n_jobs=1)),
        ("rf_depthNone_leaf5", lambda: RandomForestClassifier(n_estimators=160, min_samples_leaf=5, random_state=seed, n_jobs=1)),
    ]


def fit_weighted(model, X, y, w):
    if hasattr(model, "steps"):
        model.fit(X, y, **{model.steps[-1][0] + "__sample_weight": w})
    else:
        model.fit(X, y, sample_weight=w)


def train_variant(rows, features, folds, seed):
    """No test examples are accepted here. Selection uses train OOF AP only."""
    X = np.array([[r[f] for f in features] for r in rows], dtype=float)
    y = np.array([r["label"] == "fast" for r in rows], dtype=int)
    weights = session_weights(rows)
    candidates, outputs = [], {}
    for name, builder in specs(seed):
        oof = np.full(len(y), np.nan)
        for fit, held in folds:
            estimator = builder()
            fit_weighted(estimator, X[fit], y[fit], session_weights([rows[i] for i in fit]))
            oof[held] = predict_scores(estimator, X[held])
        if not np.all(np.isfinite(oof)):
            raise ValueError("Incomplete cross-validation predictions")
        threshold = best_threshold(y, oof, weights)
        result = metrics(y, oof >= threshold, oof, weights)
        candidates.append({"name": name, "threshold": threshold, **result})
        outputs[name] = (builder, oof)
    selected = max(candidates, key=lambda r: (r["ap"], r["f1"]))
    builder, oof = outputs[selected["name"]]
    final_model = builder()
    fit_weighted(final_model, X, y, weights)
    return final_model, selected, candidates, oof


def subgroup_metrics(rows, y, scores, threshold, field):
    result = {}
    for value in sorted({str(r[field]) for r in rows}):
        ids = [i for i, r in enumerate(rows) if str(r[field]) == value]
        s = scores[ids]
        result[value] = {"sessions": len({rows[i]["session_id"] for i in ids}),
                         **metrics(y[ids], s >= threshold, s)}
    return result


def write_report(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = []
    for name, value in result["test"].items():
        m, balanced = value["raw"], value["session_balanced"]
        table.append(f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['fpr']:.1%} | {balanced['f1']:.3f} |")
    selected = result["selected"]["time_context"]
    cross = []
    for scen, value in result["cross_trigger"].items():
        cross.append(f"| {scen} | {value['rounds']} | {value['flagged']} | {value['rate']:.1%} |")
    groups = []
    for field in ("player", "source", "board", "known_partner_available"):
        for name, m in result["subgroups"][field].items():
            groups.append(f"| {field}: {name} | {m['sessions']} | {m['n']} | {m['positive']} | {m['negative']} | {m['f1']:.3f} | {'—' if m['fpr'] is None else format(m['fpr'], '.1%')} |")
    full_f1 = result["test"]["time_context"]["raw"]["f1"]
    time_f1 = result["test"]["time_only"]["raw"]["f1"]
    judgement = "加入盤面狀態在這次保留測試集的 F1 較高" if full_f1 > time_f1 else "加入盤面狀態沒有提高這次保留測試集的 F1"
    path.write_text(f"""# 情境①時間與盤面狀態模型

{judgement}：時間模型 **{time_f1:.3f}**，時間＋盤面 **{full_f1:.3f}**。這是模擬情境標籤的辨識，不是看清楚、記住牌面或幼兒策略的驗證。原 `run_case1.py` 與 `CASE1_REPORT.md` 保留為舊版單時間、隨機回合切分實驗；兩版切分不同，分數不能直接比較。

## 資料與決策時點

全部 data 盤點見 [FAST_DATA_AUDIT](FAST_DATA_AUDIT.md)。使用 {result['sessions']} 局 normal/fast、{result['rounds']} 回合；另完整處理 jumpy/repeat，但不把它們擅自標成速度正常。scripted bot 有納入且分開報告。盤面欄位在第一張揭露後、第二張牌面加入歷史前取得，輸出在第二次翻牌確認時產生，每回合一次。

輸入特徵：`{', '.join(FAST_FEATURES)}`。

- `remaining_pairs` 是尚未配對的對數；`unseen_cards` 是未看過的張數，兩者不同。
- 已知未配對牌數、已知完整配對數、第一張是否有已知配對、兩張是否曾看過、之前翻過次數、配對牌多久前看過、是否選中已知配對及格位距離，都由歷史事件重建。
- 不使用玩家、來源、牌 ID／隱藏 layout、情境標籤、最後總回合數、配對結果或後來蓋回耗時作輸入。
- 真正 pause 來源僅接受 `sim_click` 或人工翻面起點 `manual`。相機確認間隔是另一種量；無人工起點時接口預設不評分，`--allow-confirmed-proxy` 才允許探索性測試，不能直接沿用模擬成績。

## 切分、選模與基準

seed={result['seed']}。在每個「玩家×情境」組內保留約 20% 的**整局**作 test，其餘整局作 train；只有一局的組留在 train。train {result['split_counts']['train']} 回合、{result['split_sessions']['train']} 局；test {result['split_counts']['test']} 回合、{result['split_sessions']['test']} 局。相同場次不跨集合。bill 的 fast 只有一局，因此不能單獨評估其 fast 泛化。

訓練內以 StratifiedGroupKFold 做 5 折，每折按 session 隔離，權重使每局總份量相同。每個特徵組各比較 6 組 Logistic Regression、線性 SVM、Random Forest，以折外的加權 AP 選模型，僅用折外分數選加權 F1 最高的門檻。時間規則也僅由訓練折外資料選門檻，test 不參與選模、特徵刪選或調門檻。時間／盤面兩種消融比較是預先指定的。

時間＋盤面選用 **{selected['name']}**，門檻 **{selected['threshold']:.6f}**；訓練折外加權 AP **{selected['ap']:.3f}**、F1 **{selected['f1']:.3f}**。時間規則為 pause_s ≤ {result['rule_pause_threshold_s']:.6f} 秒。

## 保留測試集結果

fast 為正類。左側為逐回合分數，右側另以每局總權重相同評分；FPR 為 normal 的誤報率。

| 方法 | Precision | Recall | F1 | normal FPR | 每局等權 F1 |
|---|---:|---:|---:|---:|---:|
{chr(10).join(table)}

只有盤面資訊的結果若很高，可能學到演出風格、盤面或進度的差異，不能解讀成識別到了翻牌速度。即使時間＋盤面分數較好，現有整局情境標籤也不能證實「已知位置的快速翻牌應被豁免」；需人工補標這種反例。

| 測試子群 | 局數 | 回合 | fast | normal | F1 | normal FPR |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(groups)}

子群只有一種類別時，F1 不能當成完整辨識能力，沒有 normal 時不計 FPR。玩家可同時出現在 train/test；這次不是新玩家測試，少量局數也使分數不穩定。

## 其他情境的觸發

| 原情境 | 回合 | 判 fast | 觸發率 |
|---|---:|---:|---:|
{chr(10).join(cross)}

jumpy/repeat 沒有逐回合「速度是否合理」真值，因此這是觸發率，不是誤報率。

## 使用與交付

```powershell
python -m pip install -r training/requirements-fast.txt
git fetch origin --prune
python training/train_fast_model.py --include-remote-data
python fast_detector.py training/output/fast/input_data/sim/fast/bill_20261205-235808 --out training/output/fast/bill_predictions.csv
```

模型：`training/output/fast/fast_model.joblib`（留在本機）。包含 model、features、threshold、score_kind、schema_version=1 與資料指紋。`fast_detector.FastDetector` 提供逐事件 `process_event(...)`、逐影格 `update_from_events(events, time_ms)`；後者接受既有 BoardTracker 的 `(event, slot_id, card_id, evidence)`。

機器可查結果：`audit.json`、`source_manifest.json`、`session_inventory.csv`、`round_features.csv`、`splits.csv`、`cv_candidates.json`、`oof_predictions.csv`、`test_predictions.csv`、`cross_predictions.csv`、`metrics.json`。原相機、事件 CSV 與舊實驗均不改動；尚未將情境①提示接到相機面板。

## 驗證與限制

可重現測試及本次實際命令、結果見 [TESTING](TESTING.md) 的「2026-12-12 情境①」紀錄。測試全部使用自造資料；CLI 另跑資料盤點、訓練與既有模擬場次預測。

目前全為模擬資料，沒有真人實體翻面起點、人工逐回合判斷「太快」或幼兒資料。實體版驗收需同一段有人工真值的影片，核對 Tag、格位、事件及翻面時間；本次沒有更改影像辨識，不宣稱實拍成效。固定盤面與每種圖案兩張是狀態重建的前提；漏蓋回、缺牌號、格位換牌或時間逆序後會停止產生後續有效特徵，須重新建立 tracker。

資料 SHA256：`{result['input_sha256']}`。執行版本：`{result['versions']}`。更換資料、切分、特徵或標註後，重新訓練並重新保留測試集；不要靠反覆看本次 test 調整模型。
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "training/output/fast")
    parser.add_argument("--include-remote-data", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--report", type=Path, default=ROOT / "docs/FAST_MODEL_REPORT.md")
    parser.add_argument("--audit-report", type=Path, default=ROOT / "docs/FAST_DATA_AUDIT.md")
    args = parser.parse_args()
    all_rows, audited, inventory = audit(args.data, args.out, args.include_remote_data)
    write_audit_report(args.audit_report, audited, inventory)
    if audited["issues"] or audited["duplicate_timelines"]:
        raise ValueError("Resolve audit issues/duplicate sessions before training; see audit.json")
    rows = [r for r in all_rows if r["label"] in ("normal", "fast") and r["timing_source"] in ("sim_click", "manual")]
    splits = session_split(rows, args.seed)
    train = [r for r, s in zip(rows, splits) if s == "train"]
    test = [r for r, s in zip(rows, splits) if s == "test"]
    y_train = np.array([r["label"] == "fast" for r in train], dtype=int)
    y_test = np.array([r["label"] == "fast" for r in test], dtype=int)
    if len(set(y_train)) != 2 or len(set(y_test)) != 2:
        raise ValueError("Both train and test require normal and fast")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    folds = list(cv.split(np.zeros((len(train), 1)), y_train, groups=[r["session_id"] for r in train]))
    for fit, held in folds:
        assert not {train[i]["session_id"] for i in fit} & {train[i]["session_id"] for i in held}
        if len(set(y_train[fit])) < 2 or len(set(y_train[held])) < 2:
            raise ValueError("Each CV fold must contain both classes")
    print(f"Audit: {audited['sessions']} sessions / {audited['rounds']} rounds; train={len(train)}, test={len(test)}", flush=True)
    candidates, selected, test_results, oof_rows = {}, {}, {}, []
    predictions = [dict(r) for r in test]
    bundles = {}
    for variant, features in (("time_only", TIME_FEATURES), ("context_only", CONTEXT_FEATURES), ("time_context", FAST_FEATURES)):
        print(f"Fitting {variant}: {len(features)} features, 6 candidates x 5 folds", flush=True)
        model, chosen, ranking, oof = train_variant(train, features, folds, args.seed)
        threshold = chosen["threshold"]
        X = [[r[f] for f in features] for r in test]
        scores = predict_scores(model, X)
        test_results[variant] = {"raw": metrics(y_test, scores >= threshold, scores),
                                 "session_balanced": metrics(y_test, scores >= threshold, scores, session_weights(test))}
        selected[variant], candidates[variant] = chosen, ranking
        for r, s in zip(predictions, scores):
            r[variant + "_score"], r[variant + "_flag"] = float(s), int(s >= threshold)
        for r, s in zip(train, oof):
            oof_rows.append({"variant": variant, "session_id": r["session_id"], "round_id": r["round_id"],
                             "label": r["label"], "score": float(s), "threshold": threshold})
        bundles[variant] = {"model": model, "features": list(features), "threshold": threshold,
                            "detector": "fast", "schema_version": 1, "model_name": chosen["name"],
                            "score_kind": "probability_fast" if hasattr(model, "predict_proba") else "svm_decision_function",
                            "training_timing_sources": sorted({r["timing_source"] for r in train}),
                            "input_sha256": audited["input_sha256"], "seed": args.seed}
    # A simple <= pause threshold tuned on training only; positive score = -pause.
    rule_threshold = best_threshold(y_train, -np.array([r["pause_s"] for r in train]), session_weights(train))
    rule_scores = -np.array([r["pause_s"] for r in test])
    test_results["time_rule"] = {"raw": metrics(y_test, rule_scores >= rule_threshold, rule_scores),
                                 "session_balanced": metrics(y_test, rule_scores >= rule_threshold, rule_scores, session_weights(test))}
    for r, s in zip(predictions, rule_scores):
        r["time_rule_flag"] = int(s >= rule_threshold)
    full = bundles["time_context"]
    full_scores = np.array([r["time_context_score"] for r in predictions])
    cross, cross_rows = {}, []
    for scen in ("jumpy", "repeat"):
        sub = [r for r in all_rows if r["scenario"] == scen and r["timing_source"] in ("sim_click", "manual")]
        if sub:
            scores = predict_scores(full["model"], [[r[f] for f in FAST_FEATURES] for r in sub])
            flags = scores >= full["threshold"]
            cross[scen] = {"rounds": len(sub), "flagged": int(flags.sum()), "rate": float(flags.mean())}
            cross_rows.extend(dict(r, score=float(s), flag=int(f)) for r, s, f in zip(sub, scores, flags))
    fold_for = {i: f for f, (_, held) in enumerate(folds) for i in held}
    train_ids = {(r["session_id"], r["round_id"]): i for i, r in enumerate(train)}
    split_rows = [dict(r, split=str(s), fold=fold_for[train_ids[(r["session_id"], r["round_id"])]] if s == "train" else "") for r, s in zip(rows, splits)]
    result = {"seed": args.seed, "input_sha256": audited["input_sha256"],
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__},
              "sessions": len({r["session_id"] for r in rows}), "rounds": len(rows),
              "split_counts": dict(Counter(splits)),
              "split_sessions": {s: len({r["session_id"] for r, k in zip(rows, splits) if k == s}) for s in ("train", "test")},
              "features": FAST_FEATURES, "selected": selected, "test": test_results,
              "rule_pause_threshold_s": -rule_threshold, "cross_trigger": cross,
              "subgroups": {field: subgroup_metrics(test, y_test, full_scores, full["threshold"], field)
                            for field in ("player", "source", "board", "known_partner_available")},
              "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                              for name in ("fast_detector.py", "training/train_fast_model.py", "training/audit_fast_data.py")}}
    full["report"] = result
    args.out.mkdir(parents=True, exist_ok=True)
    joblib.dump(full, args.out / "fast_model.joblib")
    for name, value in (("metrics.json", result), ("cv_candidates.json", candidates)):
        (args.out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, values in (("splits.csv", split_rows), ("oof_predictions.csv", oof_rows),
                         ("test_predictions.csv", predictions), ("cross_predictions.csv", cross_rows)):
        write_csv(args.out / name, values, list(values[0]) if values else ["session_id"])
    write_report(args.report, result)
    print(json.dumps({"selected": selected["time_context"], "test": test_results}, indent=2))
    print(f"Model: {args.out / 'fast_model.joblib'}\nReport: {args.report}")


if __name__ == "__main__":
    main()
