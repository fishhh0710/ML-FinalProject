"""Inventory all local data and, optionally, the union of origin branch data.

Snapshots and machine-readable inventories stay under training/output/fast.
No original session files are changed. Conflicting versions are rejected.
"""
from collections import Counter, defaultdict
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from fast_detector import FAST_FEATURES, load_session, read_csv, write_csv


def normalized(data):
    return data.replace(b"\r\n", b"\n")


def prepare_data(data, snapshot, include_remote=False):
    """Copy the union; record ref+commit provenance without checking out branches."""
    data, snapshot = Path(data).resolve(), Path(snapshot).resolve()
    if snapshot == data or data in snapshot.parents:
        raise ValueError("Snapshot must be outside the input data directory")
    files, origins, refs = {}, defaultdict(list), {}

    def add(name, payload, origin):
        if name in files and normalized(files[name]) != normalized(payload):
            raise ValueError(f"Conflicting data versions: {name}, {origins[name]}, {origin}")
        files.setdefault(name, payload)
        origins[name].append(origin)

    for path in sorted(data.rglob("*")):
        if path.is_file():
            add(path.relative_to(data).as_posix(), path.read_bytes(), "local")
    if include_remote:
        if data != (ROOT / "data").resolve():
            raise ValueError("--include-remote-data requires the repository data directory")
        names = subprocess.check_output(["git", "for-each-ref", "--format=%(refname:short)",
                                         "refs/remotes/origin"], cwd=ROOT, text=True).splitlines()
        for ref in names:
            listing = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", ref, "data"],
                                              cwd=ROOT, text=True)
            if not listing.strip():
                continue
            refs[ref] = subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip()
            archive = subprocess.check_output(["git", "archive", "--format=tar", ref, "data"], cwd=ROOT)
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                for member in tar.getmembers():
                    if not member.isfile():
                        continue
                    name = Path(member.name).relative_to("data")
                    if ".." in name.parts:
                        raise ValueError("Invalid archive path")
                    add(name.as_posix(), tar.extractfile(member).read(), ref)
    # Reuse only an identical snapshot; never leave stale sessions on a rerun.
    expected = set(files)
    existing = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob("*") if p.is_file()}
    if existing - expected:
        raise ValueError("Snapshot contains obsolete files; choose a new --out directory")
    digest = hashlib.sha256()
    manifest = []
    for name, payload in sorted(files.items()):
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        sha = hashlib.sha256(normalized(payload)).hexdigest()
        digest.update(name.encode() + b"\0" + normalized(payload) + b"\0")
        manifest.append({"path": name, "sha256": sha, "origins": origins[name]})
    return {"input_sha256": digest.hexdigest(), "refs": refs, "files": manifest}


def audit(data, out, include_remote=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = prepare_data(data, out / "input_data", include_remote)
    snapshot = out / "input_data"
    folders = sorted(p.parent for p in snapshot.rglob("timeline.csv"))
    if len({p.name for p in folders}) != len(folders):
        raise ValueError("Session folder names must be unique")
    rounds, inventory, issues = [], [], Counter()
    event_counts, schemas, duplicate_inputs = Counter(), Counter(), defaultdict(list)
    for folder in folders:
        rows, tracker, meta = load_session(folder)
        timeline = read_csv(folder / "timeline.csv")
        event_counts.update(r["event"] for r in timeline)
        schemas[",".join(timeline[0]) if timeline else "empty"] += 1
        problems = Counter(tracker.issues)
        if not timeline or not {"event", "time_s", "slot_id", "card_id"} <= set(timeline[0]):
            problems["missing_event_schema"] += 1
        times = [float(ev["time_s"]) for ev in timeline]
        if any(not math.isfinite(t) or t < 0 for t in times):
            problems["invalid_event_time"] += 1
        if any(b < a for a, b in zip(times, times[1:])):
            problems["nonmonotonic_event_time"] += 1
        layout = meta.get("layout", {})
        if len(layout) != tracker.n_cards:
            problems["layout_size_mismatch"] += 1
        if layout and any(n != 2 for n in Counter(c.rsplit("_", 1)[0] for c in layout.values()).values()):
            problems["layout_not_two_per_kind"] += 1
        for ev in timeline:
            if ev["event"] == "flip_up" and layout and ev.get("card_id") != layout.get(ev.get("slot_id")):
                problems["event_layout_mismatch"] += 1
        if tracker.pending:
            problems["incomplete_round"] += 1
        if tracker.awaiting_down:
            problems["uncovered_mismatch_at_end"] += 1
        if meta.get("turns") is not None and meta["turns"] != len(rows):
            problems["meta_round_count_mismatch"] += 1
        if meta.get("pairs_found") is not None and meta["pairs_found"] != len(tracker.matched) // 2:
            problems["meta_pair_count_mismatch"] += 1
        if meta.get("finished") and len(tracker.matched) != tracker.n_cards:
            problems["finished_without_all_pairs"] += 1
        labels = read_csv(folder / "labels.csv") if (folder / "labels.csv").exists() else []
        if len(labels) != len(rows):
            problems["label_count_mismatch"] += 1
        label_ids = [int(r["round_id"]) for r in labels]
        if len(set(label_ids)) != len(label_ids):
            problems["duplicate_round_label"] += 1
        if labels and set(label_ids) != {r["round_id"] for r in rows}:
            problems["label_round_id_mismatch"] += 1
        if any(r["label"] not in ("normal", "fast", "jumpy", "repeat", "no_strategy", "uncertain") for r in labels):
            problems["unknown_label"] += 1
        if str(meta.get("source", "")).startswith("sim_game") and any(r["label"] != meta.get("scenario") for r in labels):
            problems["scenario_label_mismatch"] += 1
        for r in rows:
            if not all(isinstance(r[k], (int, float)) for k in FAST_FEATURES):
                problems["missing_features"] += 1
        issues.update(problems)
        fp = hashlib.sha256(normalized((folder / "timeline.csv").read_bytes())).hexdigest()
        duplicate_inputs[fp].append(folder.name)
        scenario = meta.get("scenario", folder.parent.name)
        inventory.append({"session_id": folder.name, "player": meta.get("player", "unknown"),
                          "source": meta.get("source", "unknown"), "scenario": scenario,
                          "board": f"{tracker.rows}x{tracker.cols}", "events": len(timeline),
                          "rounds": len(rows), "known_partner_rounds": sum(r["known_partner_available"] for r in rows),
                          "seen_second_rounds": sum(r["second_seen_before"] for r in rows),
                          "issues": json.dumps(dict(problems), ensure_ascii=False), "timeline_sha256": fp})
        rounds.extend(rows)
    session_files = {p.relative_to(snapshot).as_posix() for f in folders for p in f.iterdir() if p.is_file()}
    other = [r["path"] for r in manifest["files"] if r["path"] not in session_files]
    summary = {
        "sessions": len(folders), "rounds": len(rounds), "files": len(manifest["files"]),
        "local_sessions": sum("local" in r["origins"] for r in manifest["files"] if r["path"].endswith("timeline.csv")),
        "added_remote_sessions": sum("local" not in r["origins"] for r in manifest["files"] if r["path"].endswith("timeline.csv")),
        "input_sha256": manifest["input_sha256"], "refs": manifest["refs"],
        "scenarios": dict(Counter(r["scenario"] for r in inventory)),
        "round_scenarios": dict(Counter(r["scenario"] for r in rounds)),
        "sources": dict(Counter(r["source"] for r in inventory)),
        "players": dict(Counter(r["player"] for r in inventory)),
        "boards": dict(Counter(r["board"] for r in inventory)),
        "events": dict(event_counts), "schemas": dict(schemas), "issues": dict(issues),
        "known_partner_rounds": sum(r["known_partner_available"] for r in rounds),
        "seen_second_rounds": sum(r["second_seen_before"] for r in rounds),
        "timing_sources": dict(Counter(r["timing_source"] for r in rounds)),
        "duplicate_timelines": [s for s in duplicate_inputs.values() if len(s) > 1],
        "other_files": other,
    }
    write_csv(out / "session_inventory.csv", inventory, list(inventory[0]) if inventory else ["session_id"])
    write_csv(out / "round_features.csv", rounds, list(rounds[0]) if rounds else ["session_id"])
    (out / "source_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return rounds, summary, inventory


def write_audit_report(path, summary, inventory):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = []
    for player in sorted(summary["players"]):
        items = [r for r in inventory if r["player"] == player]
        counts = Counter(r["scenario"] for r in items)
        table.append(f"| {player} | {counts['normal']} | {counts['fast']} | {counts['jumpy']} | {counts['repeat']} | {items[0]['source']} |")
    path.write_text(f"""# 情境①全部資料盤點

範圍：本機 `data/` 與已 fetch 的所有 `origin/*` 分支中 `data/` 的聯集，同路徑只計一次；內容不同則拒絕合併。沒有修改原始資料或切換組員分支。Git refs 和每個檔案的來源、SHA256 存於 `training/output/fast/source_manifest.json`。

共 **{summary['sessions']} 局、{summary['rounds']} 回合、{summary['files']} 個檔案**；本機 {summary['local_sessions']} 局，另納入遠端 {summary['added_remote_sessions']} 局。其餘非場次檔案：`{summary['other_files']}`。來源全為模擬遊戲；牌組叫 physical 仍代表滑鼠模擬原八張牌，並非實拍。

| 玩家 | normal | fast | jumpy | repeat | 來源 |
|---|---:|---:|---:|---:|---|
{chr(10).join(table)}

盤面局數：`{summary['boards']}`。各情境回合數：`{summary['round_scenarios']}`。

## 可以確認的資訊

| 問題 | 是否可重建 | 依據與計算時點 |
|---|---|---|
| 剩幾對未配對 | 可以 | 盤面張數 ÷ 2 − 已確認配對數；不等於沒看過的對數 |
| 哪些格子沒翻過 | 可以 | 全部格位扣除至今翻開過的格位 |
| 已翻過的牌在哪 | 可以 | 依時間重播 `slot_id`、`card_id`，保留格位→牌種類歷史 |
| 有幾組已知且未配對的牌 | 可以 | 對已看過且未配對的格位按牌種類計數 |
| 第一張的配對牌是否已出現 | 可以 | 第一張揭露後、第二張揭露前，查歷史已知格位 |
| 快速翻第二張是否選中已知配對 | 可以 | 第二張選擇的格位與之前已知配對格位比對，不讀第二張的新牌面 |
| 玩家真的記得／看清楚了嗎 | 不可以直接確認 | 沒有逐回合的記憶、注視或理解真值 |
| 未看過的卡中各對在哪 | 模擬 meta.layout 有答案，但不能作為模型輸入 | 這是玩家及現場辨識在揭露前不知道的隱藏資訊 |

上述盤面特徵全部以**第一張揭露後、第二張新牌面尚未加入歷史前**計算；第一張「以前看過嗎」則在第一張揭露前取快照。共有 {summary['known_partner_rounds']} 回合存在已知配對機會，{summary['seen_second_rounds']} 回合選擇了以前看過的第二格。`meta.layout` 僅用來檢查事件是否記錯，不作訓練特徵。

## 品質與標籤限制

- 時間來源：`{summary['timing_sources']}`。模擬點擊差可取得；本資料集沒有實拍翻面起點人工標註。
- 逐事件檢查時間順序、格位範圍、牌號一致性、失配蓋回、回合數、最後配對數及 labels 數量，異常統計：`{summary['issues']}`。
- 完全相同時間軸的重複場次：`{summary['duplicate_timelines']}`。
- normal/fast 是組員演出時的情境標籤，通常整局相同；jumpy/repeat 也可能有翻太快的回合，不能直接把這兩類全部標為「速度正常」。模型主要以 fast 對 normal 訓練，其餘兩類保留輸出觸發率供核對。
- 資料足以建立「時間＋盤面狀態」原型，但不足以證實模型判斷符合「看清楚了才翻」或教育判準。需補人工標註快速已知配對、快速探索、慢速未記住等正反例。
- Yu 是 scripted bot，分數須另外列出；玩家代號、來源、標籤、完整 layout、最終 turns/pairs_found/duration 均不進模型。

資料指紋：`{summary['input_sha256']}`。重跑：

```powershell
python training/audit_fast_data.py --include-remote-data --report docs/FAST_DATA_AUDIT.md
```
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "training/output/fast")
    parser.add_argument("--include-remote-data", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    _, summary, inventory = audit(args.data, args.out, args.include_remote_data)
    if args.report:
        write_audit_report(args.report, summary, inventory)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
