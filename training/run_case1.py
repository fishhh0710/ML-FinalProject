"""Case 1: build the existing dataset, compare a pause rule with logistic regression.

Run from the repository root: python training/run_case1.py --seed 113062213
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
import platform
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
SEED = 113062213


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_case1(dataset, sessions):
    """Keep scenario labels, rather than relabeling examples with a time threshold."""
    rows, excluded = [], Counter()
    with dataset.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["scenario"] not in ("normal", "fast"):
                continue
            if row["round_valid"] != "1" or row["pause_label"] not in ("normal", "fast"):
                excluded["invalid_round_or_label"] += 1
                continue
            pause = float(row["pause_s"]) if row["pause_s"] else float("nan")
            if not np.isfinite(pause) or pause < 0:
                excluded["invalid_pause"] += 1
                continue
            rows.append({"session_id": row["session_id"], "round_id": int(row["round_id"]),
                         "player": row["player"], "source": sessions[row["session_id"]],
                         "pause_s": pause, "label": row["pause_label"]})
    if Counter(row["label"] for row in rows).keys() != {"normal", "fast"}:
        raise ValueError("Case 1 requires both normal and fast examples.")
    return rows, dict(excluded)


def split_indices(labels, seed):
    """Random stratified rounds: approximately 60% train / 20% validation / 20% test."""
    indices = np.arange(len(labels))
    development, test = train_test_split(indices, test_size=0.2, stratify=labels,
                                         random_state=seed)
    train, validation = train_test_split(development, test_size=0.25,
                                        stratify=labels[development], random_state=seed)
    return {"train": np.sort(train), "validation": np.sort(validation), "test": np.sort(test)}


def choose_threshold(pauses, labels):
    """Select on validation F1 only; ties prefer precision, then a shorter threshold."""
    candidates = []
    for threshold in np.arange(5, 151) / 100:
        pred = (pauses < threshold).astype(int)
        report = classification_report(labels, pred, labels=[0, 1],
                                       target_names=["normal", "fast"],
                                       output_dict=True, zero_division=0)
        candidates.append({"threshold_s": float(threshold),
                           "f1_fast": report["fast"]["f1-score"],
                           "precision_fast": report["fast"]["precision"]})
    best = max(candidates, key=lambda r: (r["f1_fast"], r["precision_fast"], -r["threshold_s"]))
    return best["threshold_s"], candidates


def score(labels, predictions):
    report = classification_report(labels, predictions, labels=[0, 1],
                                   target_names=["normal", "fast"],
                                   output_dict=True, zero_division=0)
    return {"accuracy": float(accuracy_score(labels, predictions)),
            "precision": report["fast"]["precision"], "recall": report["fast"]["recall"],
            "f1": report["fast"]["f1-score"],
            "confusion_matrix": confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
            "per_class": {name: report[name] for name in ("normal", "fast")}}


def plot_pauses(rows, test, threshold, boundary, path):
    fig, ax = plt.subplots(figsize=(7, 3.3), layout="constrained")
    maximum = max(float(np.quantile([rows[i]["pause_s"] for i in test], 0.98)), 0.8)
    bins = np.linspace(0, maximum, 30)
    for label, color in (("normal", "#2878B5"), ("fast", "#D65F39")):
        values = [rows[i]["pause_s"] for i in test if rows[i]["label"] == label]
        ax.hist(values, bins=bins, alpha=0.55, label=label, color=color)
    ax.axvline(threshold, color="#222222", linestyle="--", label=f"Rule: {threshold:.2f}s")
    ax.axvline(boundary, color="#8054A8", linestyle=":", label=f"Model: {boundary:.3f}s")
    ax.set(xlabel="Pause between two flips (seconds)", ylabel="Test rounds",
           title="Case 1: held-out test data")
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=160, metadata={"Software": "Case 1 experiment"})
    plt.close(fig)
    return sum(rows[i]["pause_s"] > maximum for i in test), maximum


def write_report(path, result, rows, predictions, figure, clipped, maximum):
    metrics = result["test_metrics"]
    baseline, model = metrics["baseline"], metrics["logistic_regression"]
    threshold = result["baseline_threshold_s"]
    boundary = result["model_boundary_s"]
    counts = result["split_counts"]
    cells = []
    for name, value in (("時間規則", baseline), ("Logistic Regression", model)):
        cells.append(f"| {name} | {value['accuracy']:.1%} | {value['precision']:.1%} | "
                     f"{value['recall']:.1%} | {value['f1']:.3f} |")
    difference = model["f1"] - baseline["f1"]
    conclusion = ("兩者表現接近" if abs(difference) < 0.01 else
                  "Logistic Regression 的 F1 較高" if difference > 0 else "時間規則的 F1 較高")
    errors = []
    for name in ("baseline", "logistic_regression"):
        tn, fp = metrics[name]["confusion_matrix"][0]
        fn, tp = metrics[name]["confusion_matrix"][1]
        errors.append(f"- {'時間規則' if name == 'baseline' else '模型'}：正常誤報 {fp} 次，快速漏報 {fn} 次；正確判斷正常 {tn} 次、快速 {tp} 次。")
    examples = [r for r in predictions if r["baseline_prediction"] != r["label"]
                or r["model_prediction"] != r["label"]]
    examples.sort(key=lambda r: (abs(r["pause_s"] - threshold), r["session_id"], r["round_id"]))
    example_text = "；".join(f"{r['pause_s']:.3f} 秒標為 {r['label']}"
                            for r in examples[:3]) or "測試集沒有誤判"
    relative_figure = Path(os.path.relpath(figure, path.parent)).as_posix()
    path.write_text(f"""# Case 1 翻牌太快實驗報告

本實驗用停頓時間區分 `fast` 與 `normal`。保留測試集的結果為 **{conclusion}**：規則 {baseline['f1']:.3f}、模型 {model['f1']:.3f}。這是模擬情境標籤的分類結果，不能直接解讀為是否看清楚或記住牌面。

## 資料與方法

- 使用現有 `training/build_dataset.py` 生成全部資料，再取 Case 1：**{len(rows):,} 回合**，fast {result['label_counts']['fast']}、normal {result['label_counts']['normal']}，來自 {result['case1_sessions']} 局、{result['players']} 個玩家代號。
- 包含 scripted bot：真人滑鼠 {result['source_counts'].get('sim_game (mouse)', 0)} 回合、bot {result['source_counts'].get('sim_game (scripted bot)', 0)} 回合。標籤沿用原本情境，沒有用門檻重新標註。排除無效資料 {sum(result['excluded'].values())} 回合。
- 一回合一筆，唯一輸入是 `pause_s`＝第一張正面可見到開始翻第二張的秒數。玩家、來源、牌號和標籤均不作為特徵。
- 依要求以回合隨機、按標籤分層切分：train **{counts['train']['total']}**、validation **{counts['validation']['total']}**、test **{counts['test']['total']}**，約 60%／20%／20%。兩次切分及模型固定 **seed={result['seed']}**，沒有按玩家分組。
- **Baseline**：`pause_s < {threshold:.2f}` 判 fast。只在 validation 搜尋 0.05–1.50 秒、每次 0.01 秒，以 fast F1 最高者決定；同分優先 precision，再選較短門檻。未預設 0.6 秒。
- **Model**：StandardScaler＋Logistic Regression，C=1、L2、liblinear、機率 ≥0.5 判 fast。只在 train 擬合，不調參、不用 test 選模型。換算的秒數分界約 **{boundary:.3f} 秒**。

## 測試結果

fast 為正類；Precision 是提醒太快時的正確率，Recall 是抓到快速回合的比例，F1 為主要比較指標。

| 方法 | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
{chr(10).join(cells)}

{chr(10).join(errors)}

![測試集停頓時間分布]({relative_figure})

圖只顯示至 {maximum:.2f} 秒以利閱讀，省略 {clipped} 個較長停頓；**評分仍使用全部測試資料**。

## 結果分析與限制

模型相對規則的 F1 差為 **{difference:+.3f}**。兩者都只看一個時間值，因此比較主要反映門檻如何決定；即使模型得分較高，也不能說它學到了注意力或記憶策略。簡單規則若表現接近，較容易解釋及調整。

模型在 {sum(model['confusion_matrix'][0])} 個正常回合中誤報 {model['confusion_matrix'][0][1]} 個（{model['confusion_matrix'][0][1] / sum(model['confusion_matrix'][0]):.1%}）。這次分數沒有顯示需要更複雜的模型；原型可先使用時間規則，但需留意正常操作被頻繁提醒的問題。

測試誤判例：{example_text}。正常與快速操作的停頓可重疊，且同一局所有回合沿用同個情境標籤，因此單靠秒數不一定能符合每筆標籤。個別原因仍須回看操作，不能只由 CSV 斷言。

同局、同玩家可能同時出現在 train 與 test；這個隨機切分分數代表現有資料分布內的表現，不是對新玩家的泛化保證。bot 與真人資料合併評分，且滑鼠點擊沒有實體翻面延遲，結果尚未驗證於實體牌局或兒童。

## 重跑與核對

在 repo 根目錄執行（Python {result['versions']['python']}）：

```powershell
python -m pip install -r training/requirements-case1.txt
python training/run_case1.py --seed {result['seed']}
```

腳本會重建資料集、重新切分、評分並更新本報告。明細位於 `training/output/case1/`：`splits.csv`、`test_predictions.csv`、`baseline_candidates.csv`、`metrics.json`、`model.json`；三份完整資料表位於其 `dataset/` 子目錄。相同資料、程式、套件版本與 seed 可重現結果。輸入資料 SHA256：`{result['input_sha256']}`。
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/sim")
    parser.add_argument("--out", type=Path, default=ROOT / "training/output/case1")
    parser.add_argument("--report", type=Path, default=ROOT / "docs/CASE1_REPORT.md")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = args.out / "dataset"
    subprocess.run([sys.executable, "-B", str(ROOT / "training/build_dataset.py"),
                    str(args.data), "-o", str(dataset)], check=True)
    folders = sorted(p.parent for p in args.data.rglob("timeline.csv"))
    sessions, digest = {}, hashlib.sha256()
    for folder in folders:
        if folder.name in sessions:
            raise ValueError(f"Duplicate session id: {folder.name}")
        meta_path = folder / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        sessions[folder.name] = meta.get("source", "unknown")
        for name in ("timeline.csv", "labels.csv", "meta.json", "round_annotations.csv"):
            path = folder / name
            if path.exists():
                digest.update(path.relative_to(args.data).as_posix().encode())
                digest.update(b"\0" + path.read_bytes() + b"\0")
    rows, excluded = read_case1(dataset / "round_summary.csv", sessions)
    x = np.array([r["pause_s"] for r in rows], dtype=float).reshape(-1, 1)
    y = np.array([int(r["label"] == "fast") for r in rows])
    splits = split_indices(y, args.seed)
    train, validation, test = (splits[k] for k in ("train", "validation", "test"))
    threshold, candidates = choose_threshold(x[validation, 0], y[validation])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, solver="liblinear",
                          max_iter=1000, tol=1e-8, random_state=args.seed))
    model.fit(x[train], y[train])
    scaler, classifier = model.steps[0][1], model.steps[1][1]
    coefficient, intercept = float(classifier.coef_[0, 0]), float(classifier.intercept_[0])
    if coefficient >= 0:
        raise ValueError("Learned direction contradicts shorter pauses being fast; inspect data.")
    boundary = float(scaler.mean_[0] - intercept / coefficient * scaler.scale_[0])
    baseline_pred = (x[test, 0] < threshold).astype(int)
    probabilities = model.predict_proba(x[test])[:, 1]
    model_pred = (probabilities >= 0.5).astype(int)
    split_rows = []
    for name, indices in splits.items():
        split_rows.extend(dict(rows[i], split=name) for i in indices)
    predictions = [dict(rows[i], baseline_prediction="fast" if baseline_pred[j] else "normal",
                        model_prediction="fast" if model_pred[j] else "normal",
                        model_probability_fast=float(probabilities[j])) for j, i in enumerate(test)]
    result = {"seed": args.seed, "feature": "pause_s", "input_sha256": digest.hexdigest(),
              "code_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                              for p in ("training/build_dataset.py", "training/run_case1.py",
                                        "training/requirements-case1.txt")},
              "case1_sessions": len({r["session_id"] for r in rows}),
              "players": len({r["player"] for r in rows}), "excluded": excluded,
              "source_counts": dict(Counter(r["source"] for r in rows)),
              "label_counts": dict(Counter(r["label"] for r in rows)),
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__},
              "split_counts": {k: {"total": len(v), "fast": int(y[v].sum()),
                                    "normal": int(len(v) - y[v].sum())} for k, v in splits.items()},
              "baseline_threshold_s": threshold, "model_boundary_s": boundary,
              "validation_metrics": {"baseline": score(y[validation], (x[validation, 0] < threshold).astype(int)),
                                     "logistic_regression": score(y[validation], model.predict(x[validation]))},
              "test_metrics": {"baseline": score(y[test], baseline_pred),
                               "logistic_regression": score(y[test], model_pred)}}
    write_csv(args.out / "splits.csv", split_rows)
    write_csv(args.out / "test_predictions.csv", predictions)
    write_csv(args.out / "baseline_candidates.csv", candidates)
    for name, value in (("metrics.json", result), ("model.json", {
        "feature": "pause_s", "classes": ["normal", "fast"], "mean": float(scaler.mean_[0]),
        "scale": float(scaler.scale_[0]), "coefficient": coefficient, "intercept": intercept,
        "probability_threshold": 0.5, "seed": args.seed,
        "formula": "p(fast) = sigmoid(coefficient * ((pause_s - mean) / scale) + intercept)"})):
        (args.out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    figure = args.report.parent / "assets/case1_pause.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    clipped, maximum = plot_pauses(rows, test, threshold, boundary, figure)
    write_report(args.report, result, rows, predictions, figure, clipped, maximum)
    print(json.dumps({"threshold_s": threshold, "test": result["test_metrics"]}, indent=2))
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
