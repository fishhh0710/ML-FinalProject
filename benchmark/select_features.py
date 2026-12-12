"""從 make_datasets.py 的資料集挑出指定特徵，補好缺值，輸出可直接給模型（例如 SVM）的資料集。

輸出兩個檔（欄位見 benchmark/README.md）：
  <name>.csv      該偵測器的訓練／測試資料（正例 = 該情境、負例 = normal），含 split、fold、y、sample_weight
  <name>_all.csv  所有情境的視窗、同樣的特徵，給訓練好的模型預測全部視窗、算誤觸表

缺值用固定值補（預設 0），不依資料計算，所以不會把測試集的資訊帶進訓練。
這裡刻意不做標準化：標準化要在每一折只用訓練部分配適（放進 Pipeline），否則會洩漏。

用法（在專案根目錄）：
  python benchmark/select_features.py --detector jumpy --name jumpy_svm \\
      --features lift_over_chance recent_skip_rate known_opportunities flip_spread \\
                 repeat_same_pair first_known_no_partner slot_prev_flips_mean memory_load_mean n_cards
"""
import argparse
import csv
from pathlib import Path

ID_COLUMNS = ["session_id", "player", "window_id", "scenario", "split", "fold"]
LABEL_COLUMNS = ["y", "sample_weight"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def select(rows, features, fill, with_labels):
    """挑欄位、補缺值。回傳 (新的列, 每個特徵補了幾格)。"""
    missing = [f for f in features if rows and f not in rows[0]]
    if missing:
        raise ValueError(f"資料集沒有這些欄位：{', '.join(missing)}；先重跑 make_datasets.py")
    filled = {f: 0 for f in features}
    out = []
    for r in rows:
        row = {c: r[c] for c in ID_COLUMNS + (LABEL_COLUMNS if with_labels else [])}
        for f in features:
            if r[f] == "":
                filled[f] += 1
                row[f] = fill
            else:
                row[f] = r[f]
        out.append(row)
    return out, filled


def write(path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="挑特徵、補缺值，輸出模型用資料集")
    ap.add_argument("--detector", choices=("fast", "jumpy", "repeat"), required=True)
    ap.add_argument("--features", nargs="+", required=True)
    ap.add_argument("--name", help="輸出檔名（不含 .csv），預設 <detector>_selected")
    ap.add_argument("--fill", default="0", help="缺值補什麼（預設 0）")
    ap.add_argument("--datasets", type=Path, default=Path("benchmark/datasets"))
    args = ap.parse_args()

    name = args.name or f"{args.detector}_selected"
    try:
        task, filled = select(read_csv(args.datasets / f"{args.detector}.csv"),
                              args.features, args.fill, with_labels=True)
        every, _ = select(read_csv(args.datasets / "all_windows.csv"),
                          args.features, args.fill, with_labels=False)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))
    write(args.datasets / f"{name}.csv", task, ID_COLUMNS + LABEL_COLUMNS + args.features)
    write(args.datasets / f"{name}_all.csv", every, ID_COLUMNS + args.features)

    for split in ("train", "test"):
        part = [r for r in task if r["split"] == split]
        pos = sum(r["y"] == "1" for r in part)
        print(f"  {split:6} 正例 {pos:5}  負例 {len(part) - pos:5}")
    print(f"→ {args.datasets / (name + '.csv')}（{len(task)} 列）、"
          f"{args.datasets / (name + '_all.csv')}（{len(every)} 列，全部視窗）")
    gaps = {f: n for f, n in filled.items() if n}
    if gaps:
        print("  缺值補 " + args.fill + "：" + "、".join(f"{f} {n} 格" for f, n in gaps.items()))


if __name__ == "__main__":
    main()
