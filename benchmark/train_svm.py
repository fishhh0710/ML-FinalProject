"""訓練 SVM 偵測器，輸出 evaluate.py 的預測檔（欄位與流程見 benchmark/README.md）。

輸入 select_features.py 的兩個檔：
  <name>.csv      訓練／測試資料（split、fold、y、sample_weight 加特徵）
  <name>_all.csv  全部視窗，用來預測並算誤觸表

流程（只碰 split=train）：
  1. 每組參數做 5 折交叉驗證（用 fold 欄），每一折重新配適 StandardScaler + SVC，帶入 sample_weight
  2. 以折外分數的加權 AP 選參數
  3. 以折外分數挑加權 F1 最高的門檻
  4. 用全部訓練集重訓，預測全部視窗；score = SVM 的 decision_function，flag = score ≥ 門檻

用法（在專案根目錄；需要 scikit-learn，見 benchmark/requirements.txt）：
  python benchmark/train_svm.py --data benchmark/datasets/jumpy_svm.csv --detector jumpy
  python benchmark/evaluate.py benchmark/output/svm_predictions.csv benchmark/output/rule_predictions.csv
"""
import argparse
import csv
import math
from pathlib import Path

ID_COLUMNS = {"session_id", "player", "window_id", "scenario", "split", "fold", "y", "sample_weight"}
GRID = ([{"kernel": "linear", "C": c} for c in (0.01, 0.1, 1, 10)] +
        [{"kernel": "rbf", "C": c, "gamma": g} for c in (0.1, 1, 10, 100)
         for g in ("scale", 0.01, 0.1, 1)])


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def feature_names(rows, requested=None):
    names = requested or [c for c in rows[0] if c not in ID_COLUMNS]
    missing = [f for f in names if f not in rows[0]]
    if missing:
        raise ValueError(f"資料沒有這些欄位：{', '.join(missing)}")
    return names


def matrix(rows, features):
    """列 → 特徵矩陣（list of list）。空白代表 select_features.py 沒補到，直接報錯。"""
    out = []
    for r in rows:
        if any(r[f] == "" for f in features):
            raise ValueError(f"{r['session_id']} 視窗 {r['window_id']} 有缺值；先用 select_features.py 補值")
        out.append([float(r[f]) for f in features])
    return out


def weighted_f1(scores, y, w, threshold):
    tp = sum(wi for s, yi, wi in zip(scores, y, w) if s >= threshold and yi)
    fp = sum(wi for s, yi, wi in zip(scores, y, w) if s >= threshold and not yi)
    fn = sum(wi for s, yi, wi in zip(scores, y, w) if s < threshold and yi)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def best_threshold(scores, y, w):
    """在所有不同的分數中挑加權 F1 最高的門檻；同分取最接近 0（SVM 的預設界線）。"""
    best = (-1.0, math.inf, 0.0)
    for t in sorted(set(scores)):
        f1 = weighted_f1(scores, y, w, t)
        if (f1, -abs(t)) > (best[0], -best[1]):
            best = (f1, abs(t), t)
    return best[2], best[0]


def make_model(params):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    return make_pipeline(StandardScaler(), SVC(**params))


def cross_validate(X, y, w, folds, params):
    """回傳折外的 decision_function 分數（與 X 同順序）。"""
    oof = [0.0] * len(y)
    for f in sorted(set(folds)):
        fit = [i for i, k in enumerate(folds) if k != f]
        held = [i for i, k in enumerate(folds) if k == f]
        model = make_model(params)
        model.fit([X[i] for i in fit], [y[i] for i in fit], svc__sample_weight=[w[i] for i in fit])
        for i, s in zip(held, model.decision_function([X[i] for i in held])):
            oof[i] = float(s)
    return oof


def train(rows, features, grid=GRID):
    """只用 split=train 的列：選參數、定門檻、重訓。回傳 (模型, 門檻, 報告)。"""
    from sklearn.metrics import average_precision_score
    train_rows = [r for r in rows if r["split"] == "train"]
    if not train_rows:
        raise ValueError("沒有 split=train 的列")
    X = matrix(train_rows, features)
    y = [int(r["y"]) for r in train_rows]
    w = [float(r["sample_weight"]) for r in train_rows]
    folds = [r["fold"] for r in train_rows]
    if len(set(folds)) < 2:
        raise ValueError("訓練列的 fold 少於 2 種，無法交叉驗證")

    results = []
    for params in grid:
        oof = cross_validate(X, y, w, folds, params)
        results.append({"params": params, "ap": average_precision_score(y, oof, sample_weight=w),
                        "oof": oof})
    results.sort(key=lambda r: -r["ap"])
    best = results[0]
    threshold, f1 = best_threshold(best["oof"], y, w)
    model = make_model(best["params"])
    model.fit(X, y, svc__sample_weight=w)
    report = {"params": best["params"], "cv_ap": best["ap"], "cv_f1": f1, "threshold": threshold,
              "ranking": [(r["params"], r["ap"]) for r in results], "n_train": len(y)}
    return model, threshold, report


def predict_rows(model, threshold, rows, features, detector, method):
    scores = model.decision_function(matrix(rows, features))
    return [{"detector": detector, "method": method, "session_id": r["session_id"],
             "window_id": r["window_id"], "score": f"{s:.4f}", "flag": int(s >= threshold)}
            for r, s in zip(rows, scores)]


def write_predictions(path, preds):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["detector", "method", "session_id", "window_id",
                                               "score", "flag"])
        writer.writeheader()
        writer.writerows(preds)


def linear_weights(model, features):
    """線性核：標準化後的權重，正值代表越大越像該情境。"""
    svc = model[-1]
    if svc.kernel != "linear":
        return None
    return sorted(zip(features, svc.coef_[0]), key=lambda x: -abs(x[1]))


def main():
    ap = argparse.ArgumentParser(description="訓練 SVM 偵測器並預測全部視窗")
    ap.add_argument("--data", type=Path, required=True, help="select_features.py 的 <name>.csv")
    ap.add_argument("--all", type=Path, help="全部視窗的檔，預設 <name>_all.csv")
    ap.add_argument("--detector", choices=("fast", "jumpy", "repeat"), required=True)
    ap.add_argument("--features", nargs="+", help="預設用資料裡全部的特徵欄")
    ap.add_argument("--method", default="svm", help="預測檔的 method 名稱")
    ap.add_argument("-o", "--out", type=Path, default=Path("benchmark/output/svm_predictions.csv"))
    ap.add_argument("--model-out", type=Path, help="模型存檔，預設 benchmark/models/<method>.joblib")
    args = ap.parse_args()

    try:
        import joblib  # noqa: F401  scikit-learn 會一起裝
        import sklearn  # noqa: F401
    except ImportError:
        raise SystemExit("需要 scikit-learn：python -m pip install -r benchmark/requirements.txt")

    all_path = args.all or args.data.with_name(args.data.stem + "_all.csv")
    rows = read_csv(args.data)
    try:
        features = feature_names(rows, args.features)
        model, threshold, report = train(rows, features)
        everything = read_csv(all_path)
        preds = predict_rows(model, threshold, everything, features, args.detector, args.method)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))
    write_predictions(args.out, preds)

    model_out = args.model_out or Path("benchmark/models") / f"{args.method}.joblib"
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "threshold": threshold,
                 "detector": args.detector, "report": {k: v for k, v in report.items() if k != "ranking"}},
                model_out)

    print(f"訓練視窗 {report['n_train']} 個、特徵 {len(features)} 個；參數組 {len(report['ranking'])} 種")
    print("交叉驗證（折外加權 AP）前 5 名：")
    for params, score in report["ranking"][:5]:
        print(f"  {score:.3f}  {params}")
    print(f"選用 {report['params']}：CV AP {report['cv_ap']:.3f}，"
          f"門檻 {threshold:.3f} 時 CV 加權 F1 {report['cv_f1']:.3f}")
    weights = linear_weights(model, features)
    if weights:
        print("線性權重（標準化後；正 = 越像該情境）：")
        for f, c in weights:
            print(f"  {f:24}{c:+.3f}")
    flagged = sum(p["flag"] for p in preds)
    print(f"→ {args.out}（{len(preds)} 個視窗，標記 {flagged} 個）、模型 {model_out}")
    print(f"評估：python benchmark/evaluate.py {args.out.as_posix()}")


if __name__ == "__main__":
    main()
