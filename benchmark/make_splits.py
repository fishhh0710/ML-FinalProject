"""把每一局分到訓練集或測試集，並把訓練局分成 K 折，輸出 splits.csv。
規則與模型都用同一份切分（欄位見 benchmark/README.md）。

同一局的所有回合、視窗都在同一邊、同一折。預設依局切：在每個「玩家 × 情境」組內抽 20% 的局當測試，
其餘訓練局分到 5 折。各局長度差很多（6×8 盤面一局可有上百個視窗），所以挑測試局時讓測試的視窗數
盡量接近 20%，分折時讓各折視窗數盡量平均。玩家夠多之後可改用 --by player，把整位玩家放進測試集。

用法（在專案根目錄）：
  python benchmark/make_splits.py data/sim -o benchmark/splits.csv
  python benchmark/make_splits.py data/sim --by player --test-players jyunnnn
"""
import argparse
import csv
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

SPLIT_COLUMNS = ["session_id", "player", "population", "source", "scenario", "deck", "board",
                 "est_windows", "split", "fold"]
STRATA = ("population", "player", "scenario")
MAX_CANDIDATES = 20000  # 挑測試局時最多比較幾種組合


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def estimate_windows(folder, window):
    """約略的視窗數：翻開次數 ÷ 2 當回合數，再扣掉視窗長度。只用來平衡切分，不必精確。"""
    flips = sum(1 for r in read_csv(folder / "timeline.csv") if r.get("event") == "flip_up")
    return max(flips // 2 - window + 1, 0)


def describe_session(folder, separate_scripted=False, window=4):
    """一局的識別資訊。session_id 與 training/build_dataset.py 相同（資料夾名稱）。"""
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    source = str(meta.get("source", ""))
    scenario = meta.get("scenario", "")
    if not scenario:  # 實拍沒有 meta 時，用 labels.csv 最常見的標籤
        labels = Counter(r["label"] for r in read_csv(folder / "labels.csv") if r.get("label"))
        scenario = labels.most_common(1)[0][0] if labels else ""
    scripted = separate_scripted and "scripted" in source
    return {
        "session_id": folder.name,
        "player": meta.get("player", ""),
        # 預設全部當真人；--separate-scripted 時腳本資料自成一組、分開報
        "population": "scripted" if scripted else "human",
        "source": source,
        "scenario": scenario,
        "deck": meta.get("deck", ""),
        "board": f"{meta.get('rows', 2)}x{meta.get('cols', 4)}",
        "est_windows": estimate_windows(folder, window),
    }


def collect_sessions(folders, separate_scripted=False, window=4):
    paths = sorted({p.parent for folder in folders for p in Path(folder).rglob("timeline.csv")})
    sessions = [describe_session(p, separate_scripted, window) for p in paths]
    dupes = [s for s, n in Counter(s["session_id"] for s in sessions).items() if n > 1]
    if dupes:
        raise ValueError(f"session_id 重複（資料夾同名）：{', '.join(dupes)}")
    return sessions


def stratify(sessions, seed):
    """依「族群 × 玩家 × 情境」分組，組內順序用組別當種子打亂（新增其他組不影響這一組）。"""
    groups = defaultdict(list)
    for s in sessions:
        groups[tuple(s[k] for k in STRATA)].append(s)
    for key, members in groups.items():
        members.sort(key=lambda s: s["session_id"])
        random.Random(f"{seed}|{'|'.join(key)}").shuffle(members)
    return [groups[k] for k in sorted(groups)]


def assign_folds(sessions, folds, seed):
    """訓練局分到 0 … folds-1 折。每組由長到短，放進「這組局數最少、同情境視窗最少」的那一折：
    組內各折局數最多差 1，每個情境（也就是每個偵測器的正例或負例）各折視窗數盡量平均。"""
    loads = defaultdict(lambda: [0] * folds)  # 情境 → 各折視窗數
    for members in stratify([s for s in sessions if s["split"] == "train"], seed):
        counts = [0] * folds
        load = loads[members[0]["scenario"]]
        for s in sorted(members, key=lambda s: -s["est_windows"]):  # 穩定排序：同長度維持打亂順序
            f = min(range(folds), key=lambda f: (counts[f], load[f], f))
            s["fold"] = f
            counts[f] += 1
            load[f] += s["est_windows"]
    for s in sessions:
        if s["split"] == "test":
            s["fold"] = ""
    return sessions


def pick_test(members, n_test, test_frac, seed):
    """從組內挑 n_test 局，讓測試視窗數佔全組的比例最接近 test_frac；同分取打亂順序中較前的組合。"""
    weights = [s["est_windows"] for s in members]
    total = sum(weights)
    n = len(members)
    if math.comb(n, n_test) <= MAX_CANDIDATES:
        candidates = itertools.combinations(range(n), n_test)
    else:
        rng = random.Random(f"{seed}|candidates")
        candidates = (tuple(sorted(rng.sample(range(n), n_test))) for _ in range(MAX_CANDIDATES))
    if not total:
        return set(range(n_test))
    return set(min(candidates, key=lambda c: abs(sum(weights[i] for i in c) / total - test_frac)))


def split_by_session(sessions, test_frac, seed, folds=5):
    """每組抽 round(n × test_frac) 局當測試；組內至少 2 局時，訓練與測試各至少 1 局。"""
    for members in stratify(sessions, seed):
        n_test = round(len(members) * test_frac)
        n_test = min(max(n_test, 1), len(members) - 1) if len(members) >= 2 else 0
        chosen = pick_test(members, n_test, test_frac, seed)
        for i, s in enumerate(members):
            s["split"] = "test" if i in chosen else "train"
    return assign_folds(sessions, folds, seed)


def split_by_player(sessions, test_players, seed=0, folds=5):
    known = {s["player"] for s in sessions}
    missing = set(test_players) - known
    if missing:
        raise ValueError(f"找不到玩家：{', '.join(sorted(missing))}")
    for s in sessions:
        s["split"] = "test" if s["player"] in test_players else "train"
    return assign_folds(sessions, folds, seed)


def write_splits(path, sessions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_COLUMNS)
        writer.writeheader()
        for s in sorted(sessions, key=lambda s: s["session_id"]):
            writer.writerow({c: s[c] for c in SPLIT_COLUMNS})


def main():
    ap = argparse.ArgumentParser(description="每局 → 訓練／測試切分與 K 折")
    ap.add_argument("folders", nargs="*", type=Path, default=[Path("data/sim")],
                    help="會往下找所有含 timeline.csv 的資料夾（預設 data/sim）")
    ap.add_argument("-o", "--out", type=Path, default=Path("benchmark/splits.csv"))
    ap.add_argument("--by", choices=("session", "player"), default="session")
    ap.add_argument("--test-frac", type=float, default=0.2, help="依局切時的測試比例")
    ap.add_argument("--folds", type=int, default=5, help="訓練局分成幾折")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=4, help="視窗回合數，與 build_dataset.py 相同")
    ap.add_argument("--test-players", nargs="+", default=[], help="依玩家切時放進測試集的玩家")
    ap.add_argument("--separate-scripted", action="store_true",
                    help="meta.json 的 source 含 scripted 的局標成 scripted，自成一組")
    args = ap.parse_args()

    if args.folds < 2:
        raise SystemExit("--folds 至少 2")
    sessions = collect_sessions(args.folders, args.separate_scripted, args.window)
    if not sessions:
        raise SystemExit("找不到含 timeline.csv 的資料夾")
    if args.by == "player":
        if not args.test_players:
            raise SystemExit("--by player 需要 --test-players")
        split_by_player(sessions, args.test_players, args.seed, args.folds)
    else:
        if not 0 < args.test_frac < 1:
            raise SystemExit("--test-frac 要介於 0 和 1")
        split_by_session(sessions, args.test_frac, args.seed, args.folds)
    write_splits(args.out, sessions)

    print(f"{len(sessions)} 局 → {args.out}（依{'玩家' if args.by == 'player' else '局'}切，"
          f"訓練局分 {args.folds} 折）")
    folds = [str(f) for f in range(args.folds)]
    print(f"  {'player':12}{'scenario':10}{'test':>6}" + "".join(f"{'f' + f:>5}" for f in folds))
    counts = Counter((s["player"], s["scenario"], s["split"], str(s["fold"])) for s in sessions)
    for player, scenario in sorted({k[:2] for k in counts}):
        print(f"  {player:12}{scenario:10}{counts[(player, scenario, 'test', '')]:>6}" +
              "".join(f"{counts[(player, scenario, 'train', f)]:>5}" for f in folds))
    load = Counter()
    for s in sessions:
        load[str(s["fold"])] += s["est_windows"]
    total = sum(load.values()) or 1
    print(f"  {'約略視窗占比':18}{load[''] / total:>6.0%}" +
          "".join(f"{load[f] / total:>5.0%}" for f in folds))


if __name__ == "__main__":
    main()
