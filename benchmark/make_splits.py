"""把每一局分到訓練集或測試集，輸出 splits.csv。規則與模型都用同一份切分（欄位見 benchmark/README.md）。

同一局的所有回合、視窗都在同一邊。預設依局切：在每個「族群 × 玩家 × 牌組 × 情境」組內
固定比例抽測試局；玩家夠多之後改用 --by player，把整位玩家放進測試集。

用法（在專案根目錄）：
  python benchmark/make_splits.py data/sim -o benchmark/splits.csv
  python benchmark/make_splits.py data/sim --by player --test-players jyunnnn
"""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLIT_COLUMNS = ["session_id", "player", "population", "source", "scenario", "deck", "board", "split"]


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def describe_session(folder):
    """一局的識別資訊。session_id 與 training/build_dataset.py 相同（資料夾名稱）。"""
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    source = str(meta.get("source", ""))
    scenario = meta.get("scenario", "")
    if not scenario:  # 實拍沒有 meta 時，用 labels.csv 最常見的標籤
        labels = Counter(r["label"] for r in read_csv(folder / "labels.csv") if r.get("label"))
        scenario = labels.most_common(1)[0][0] if labels else ""
    return {
        "session_id": folder.name,
        "player": meta.get("player", ""),
        # 腳本產生的資料規則一定很好看，必須和真人分開報
        "population": "scripted" if "scripted" in source else "human",
        "source": source,
        "scenario": scenario,
        "deck": meta.get("deck", ""),
        "board": f"{meta.get('rows', 2)}x{meta.get('cols', 4)}",
    }


def collect_sessions(folders):
    paths = sorted({p.parent for folder in folders for p in Path(folder).rglob("timeline.csv")})
    sessions = [describe_session(p) for p in paths]
    dupes = [s for s, n in Counter(s["session_id"] for s in sessions).items() if n > 1]
    if dupes:
        raise ValueError(f"session_id 重複（資料夾同名）：{', '.join(dupes)}")
    return sessions


def split_by_session(sessions, test_frac, seed):
    """每個「族群 × 玩家 × 牌組 × 情境」組內抽 round(n × test_frac) 局當測試；
    組內至少 2 局時，訓練與測試各至少 1 局。"""
    groups = defaultdict(list)
    for s in sessions:
        groups[(s["population"], s["player"], s["deck"], s["scenario"])].append(s)
    for key, members in groups.items():
        members.sort(key=lambda s: s["session_id"])
        # 用組別當種子的一部分：新增其他組的資料不會改到這一組的切分
        random.Random(f"{seed}|{'|'.join(key)}").shuffle(members)
        n_test = round(len(members) * test_frac)
        if len(members) >= 2:
            n_test = min(max(n_test, 1), len(members) - 1)
        else:
            n_test = 0
        for i, s in enumerate(members):
            s["split"] = "test" if i < n_test else "train"
    return sessions


def split_by_player(sessions, test_players):
    known = {s["player"] for s in sessions}
    missing = set(test_players) - known
    if missing:
        raise ValueError(f"找不到玩家：{', '.join(sorted(missing))}")
    for s in sessions:
        s["split"] = "test" if s["player"] in test_players else "train"
    return sessions


def write_splits(path, sessions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_COLUMNS)
        writer.writeheader()
        for s in sorted(sessions, key=lambda s: s["session_id"]):
            writer.writerow({c: s[c] for c in SPLIT_COLUMNS})


def main():
    ap = argparse.ArgumentParser(description="每局 → 訓練／測試切分")
    ap.add_argument("folders", nargs="*", type=Path, default=[Path("data/sim")],
                    help="會往下找所有含 timeline.csv 的資料夾（預設 data/sim）")
    ap.add_argument("-o", "--out", type=Path, default=Path("benchmark/splits.csv"))
    ap.add_argument("--by", choices=("session", "player"), default="session")
    ap.add_argument("--test-frac", type=float, default=0.3, help="依局切時的測試比例")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-players", nargs="+", default=[], help="依玩家切時放進測試集的玩家")
    args = ap.parse_args()

    sessions = collect_sessions(args.folders)
    if not sessions:
        raise SystemExit("找不到含 timeline.csv 的資料夾")
    if args.by == "player":
        if not args.test_players:
            raise SystemExit("--by player 需要 --test-players")
        split_by_player(sessions, args.test_players)
    else:
        if not 0 < args.test_frac < 1:
            raise SystemExit("--test-frac 要介於 0 和 1")
        split_by_session(sessions, args.test_frac, args.seed)
    write_splits(args.out, sessions)

    print(f"{len(sessions)} 局 → {args.out}（依{'玩家' if args.by == 'player' else '局'}切）")
    counts = Counter((s["population"], s["player"], s["deck"], s["split"]) for s in sessions)
    for pop, player, deck in sorted({k[:3] for k in counts}):
        print(f"  {pop:8} {player:12} {deck:10} train {counts[(pop, player, deck, 'train')]:3}"
              f"  test {counts[(pop, player, deck, 'test')]:3}")


if __name__ == "__main__":
    main()
