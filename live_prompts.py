"""遊戲中即時提示：情境①②③ 在本機判斷，情境④ 由語音伺服器判斷後送來。

模擬遊戲（sim_game/app.py）和實體版（hand_tracking.py）共用。依時間順序餵 timeline.csv 同格式的
事件（flip_up、flip_down、front_seen、point_start、point_end）。每完成一個有效回合，就用
training/build_dataset.py 的同一套規則重算回合表與 4 回合視窗，判斷最新的視窗，所以即時判斷和
事後離線算出的數字一致：

  ① fast         視窗 4 回合的平均停頓 ≤ 門檻。模擬遊戲用點擊間隔（pause_s，門檻 0.437 秒，
                 benchmark/train_detectors.py 只用訓練集挑的）。實體版沒有人工標的翻面起點，
                 改用相機確認兩張牌的間隔（confirmed_gap_s），門檻另設、尚未用真人資料校正
  ② jumpy        benchmark/models/svm.joblib（特徵同 benchmark/make_datasets.py）
  ③ repeat       repeat_detector.RepeatDetector（models/repeat_detector.joblib 與原作者的防呆；
                 冷卻改由這裡統一管）
  ④ no_strategy  speech/mcd/no_strategy.py 的 NoStrategyTracker（和語音模組同一套規則、同一組
                 config.json 參數），在這裡判斷。要開語音（speech=True），並把聽到牌名的時間
                 （speech.label 的 time_s）用 said() 餵進來；沒開語音時停用。

④ 要等孩子說完、語音辨識完才知道這回合有沒有唸，所以有效回合完成後先等一下再決定提示：
到 DECIDE_DELAY_S 秒後（呼叫 poll(now)）或下一回合翻開第一張時，四個情境一起依 PRIORITY 比。
沒開語音時不用等，回合完成就決定。

同一回合有多個情境成立時，依 PRIORITY 只提示一個；但如果第一個正是上一次提示的情境，就換成
第二個（輪流，不要一直同一句）。任何提示之後 COOLDOWN_ROUNDS 個有效回合內
不再提示（四個情境共用）。最新的有效回合翻對（配成一對）時不顯示提示：孩子剛做對，不打斷；判斷照算、
記在 judgments，被擋下的記在 suppressed，也不佔冷卻，下一回合還成立就會提示。
模型檔不在時，該情境停用並記在 disabled。

用法：
  prompter = LivePrompter(rows=2, cols=4, source="sim_game")
  for prompt in prompter.add("flip_up", "S01", "lemon_1", 3.2): show(prompt.text)
  prompter.said(time_s)                     # 聽到牌名（開語音時）
  for prompt in prompter.poll(now_s): show(prompt.text)   # 每一影格／每 50 毫秒
"""
from __future__ import annotations

import json
import statistics
import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for sub in ("training", "benchmark", "speech"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))

import build_dataset  # noqa: E402
import make_datasets  # noqa: E402
from repeat_detector import DEFAULT_MODEL_PATH as REPEAT_MODEL  # noqa: E402
from repeat_detector import PROMPT_TEXT as REPEAT_TEXT  # noqa: E402
from repeat_detector import RepeatDetector  # noqa: E402
from mcd.no_strategy import PROMPT_TEXT as NO_STRATEGY_TEXT  # noqa: E402
from mcd.no_strategy import NoStrategyTracker, Params  # noqa: E402

WINDOW = 4
COOLDOWN_ROUNDS = 4
# ③ 卡住最急 → ① 先慢下來 → ④ 教記憶策略 → ② 亂翻（多半是沒用策略的結果；②④ 同時成立先教策略）
PRIORITY = ("repeat", "fast", "no_strategy", "jumpy")
ORDERLY_MIN = 0.85  # 視窗內相鄰兩次翻牌有這麼多比例照順序走，就不算情境② 亂翻
MIN_GAP_S = 15.0  # 兩次提示至少隔幾秒（提示顯示 8 秒，翻很快時 4 回合可能不到 10 秒）
SAME_BACKOFF_ROUNDS = 4  # 同一句已說過 n 次，要再說得多等 n × 這麼多回合（最多 2 倍），孩子沒照做也不會一直唸
GROW_ROUNDS = 2  # 第 3 次提示起，提示之間的冷卻每次多 2 回合（4 → 6 → 8）
DECIDE_DELAY_S = 3.0  # 回合完成後等多久再決定提示（等最後一張的牌名說完、辨識完）
JUMPY_MODEL = ROOT / "benchmark/models/svm.joblib"
FAST_MAX_PAUSE_S = 0.437      # 模擬遊戲：平均點擊停頓
FAST_MAX_CAMERA_GAP_S = 1.0   # 實體版：平均相機確認間隔（未校正，見 docs/LIVE_PROMPTS.md）
TEXTS = {  # 提示詞原稿（修掉「唸出出來」的疊字）
    "fast": "等一下喔，先看清楚這張牌是什麼顏色、什麼圖案會比較好記！"
            "要不要也試著把看到的顏色或圖案唸出來？",
    "jumpy": "這樣跳來跳去容易忘記哪張翻過喔，我們要不要試試看從左邊到右邊這樣的順序翻牌呢？",
    "repeat": REPEAT_TEXT,
}


def _no_strategy_config():
    """情境④ 的參數與提示詞：speech/config.json 的 no_strategy（和語音模組同一份）。"""
    cfg = json.loads((ROOT / "speech" / "config.json").read_text(encoding="utf-8")).get("no_strategy", {})
    cfg = dict(cfg)
    text = cfg.pop("prompt_text", NO_STRATEGY_TEXT)
    cfg.pop("cooldown_rounds", None)  # 冷卻由這裡統一管
    return Params(**cfg), text


NO_STRATEGY_PARAMS, TEXTS["no_strategy"] = _no_strategy_config()
NAMES = {"fast": "情境① 翻牌太快", "jumpy": "情境② 亂翻", "repeat": "情境③ 一直翻同一張",
         "no_strategy": "情境④ 沒用策略"}
POINT_EVENTS = ("point_start", "point_end")


@dataclass
class Prompt:
    scenario: str
    text: str
    reason: str
    round_id: int      # 第幾個有效回合時提示
    time_s: float
    score: float | None = None


def as_csv_cell(v):
    """和 build_dataset 寫 CSV 一樣的格式，讓即時特徵和離線一模一樣。"""
    return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


class LivePrompter:
    def __init__(self, rows=2, cols=4, *, source="sim_game", jumpy_model=JUMPY_MODEL,
                 repeat_model=REPEAT_MODEL, fast_max_s=None, cooldown_rounds=COOLDOWN_ROUNDS,
                 enabled=("fast", "jumpy", "repeat", "no_strategy"), speech=False,
                 min_gap_s=None, backoff_rounds=None):
        """speech=True：有開語音，情境④ 才判斷（聽到牌名要用 said() 餵進來）。"""
        self.meta = {"rows": int(rows), "cols": int(cols), "source": source, "player": ""}
        self.simulated = source.startswith("sim_game")
        self.fast_max_s = fast_max_s if fast_max_s is not None else (
            FAST_MAX_PAUSE_S if self.simulated else FAST_MAX_CAMERA_GAP_S)
        self.cooldown_rounds = cooldown_rounds
        self.min_gap_s = MIN_GAP_S if min_gap_s is None else min_gap_s
        self.backoff_rounds = SAME_BACKOFF_ROUNDS if backoff_rounds is None else backoff_rounds
        self.enabled = set(enabled)
        self.disabled = {}  # 情境 → 停用原因
        self.flips, self.points, self._open_points = [], [], {}
        self.n_valid = 0
        self.last_prompt_round = None
        self.last_matched = False  # 最新的有效回合是不是翻對
        self.suppressed = []  # 因為剛翻對而沒顯示的提示
        self.judgments = []  # 每個視窗每個情境一筆，給記錄或除錯用
        self.prompts = []

        self.jumpy = self._load_jumpy(jumpy_model) if "jumpy" in self.enabled else None
        self.repeat = None
        if "repeat" in self.enabled:
            if Path(repeat_model).is_file():
                # 冷卻交給 LivePrompter；保留原作者的終盤、進度防呆
                self.repeat = RepeatDetector(rows, cols, model_path=repeat_model, cooldown_rounds=0)
            else:
                self.disabled["repeat"] = f"找不到模型 {repeat_model}"
        self._repeat_info = {}
        self.no_strategy = None  # 情境④ 的 NoStrategyTracker
        self.pending = None  # 回合完成、還在等語音的提示候選
        if "no_strategy" in self.enabled:
            if speech:
                self.no_strategy = NoStrategyTracker(NO_STRATEGY_PARAMS)
            else:
                self.disabled["no_strategy"] = "沒開語音，無法判斷有沒有唸牌名"

    def _load_jumpy(self, path):
        if not Path(path).is_file():
            self.disabled["jumpy"] = f"找不到模型 {path}"
            return None
        try:
            import joblib
            with warnings.catch_warnings():  # 舊版 scikit-learn 存的模型會警告，結果不受影響
                warnings.simplefilter("ignore")
                return joblib.load(path)
        except ImportError:
            self.disabled["jumpy"] = "需要 scikit-learn"
            return None

    # ── 輸入 ──
    def add(self, event, slot_id="", card_id="", time_s=0.0, *, hand_id="", duration_s=None):
        """餵一筆 timeline 事件；完成新的有效回合時回傳要顯示的提示（0 或 1 個）。"""
        time_s = float(time_s)
        if event in POINT_EVENTS:
            key = (str(hand_id), slot_id)
            if event == "point_start":
                self._open_points[key] = time_s
            elif key in self._open_points:
                start = self._open_points.pop(key)
                self.points.append((start, slot_id, float(duration_s or time_s - start)))
            if event == "point_start" and self.no_strategy:
                self.no_strategy.point(time_s, slot_id)
            return []
        if event not in build_dataset.FLIP_EVENTS:
            return []
        out = []
        if event == "flip_up":
            if self.pending:  # 下一回合開始了：不再等語音，先決定上一回合的提示
                if self.no_strategy:  # 這一翻要先記，剛剛停在這張牌上才會算成伸手翻牌
                    self.no_strategy.note_flip(slot_id, time_s)
                out += self._decide(time_s)
            if self.no_strategy:
                self.no_strategy.flip(slot_id, card_id or "", time_s)
        self.flips.append(build_dataset.Flip(len(self.flips) + 1, "", time_s, event, slot_id,
                                             card_id or "", ""))
        if self.repeat is not None:
            _, info = self.repeat.process_event(event, slot_id, card_id or "", time_s)
            if info:
                self._repeat_info[len(self.repeat.tracker.valid_rounds)] = info
        return out + self._evaluate(time_s)

    def said(self, time_s):
        """聽到牌名（speech.label）；time_s 是開始說話的時間，和 timeline 同一時間軸。"""
        if self.no_strategy:
            self.no_strategy.say(float(time_s))

    def poll(self, now_s):
        """定時呼叫：回合完成 DECIDE_DELAY_S 秒後決定提示（0 或 1 個）。"""
        if self.pending and now_s - self.pending["time_s"] >= DECIDE_DELAY_S:
            return self._decide(now_s)
        return []

    def offer(self, scenario, text, reason="", time_s=0.0, score=None):
        """外部（語音伺服器）判斷成立的提示；過了共用冷卻才回傳 Prompt，否則 None。"""
        if scenario not in self.enabled:
            return None
        self.judgments.append({"round_id": self.n_valid, "time_s": time_s, "scenario": scenario,
                               "score": score, "flag": 1, "reason": reason})
        return self._fire([Prompt(scenario, text, reason, self.n_valid, time_s, score)])

    # ── 判斷 ──
    def _evaluate(self, time_s):
        rounds = build_dataset.summarize_rounds("live", self.meta, build_dataset.replay_rounds(self.flips),
                                                self.points, {}, {})
        valid = [r for r in rounds if r["round_valid"]]
        if len(valid) <= self.n_valid:
            return []
        self.n_valid = len(valid)
        self.last_matched = bool(valid[-1]["matched"])
        if self.n_valid < WINDOW:
            return []
        windows = build_dataset.build_windows(rounds, WINDOW, 3, 2, 1, self.points)
        window = {k: as_csv_cell(v) for k, v in windows[-1].items()}
        text_rounds = [{k: as_csv_cell(v) for k, v in r.items()} for r in rounds]
        in_window = [r for r in text_rounds if r["round_valid"] == "1"][-WINDOW:]

        candidates = []
        for scenario, judge in (("fast", self._judge_fast), ("jumpy", self._judge_jumpy),
                                ("repeat", self._judge_repeat)):
            if scenario not in self.enabled or scenario in self.disabled:
                continue
            score, flag, reason = judge(window, in_window, text_rounds)
            self.judgments.append({"round_id": self.n_valid, "time_s": time_s, "scenario": scenario,
                                   "score": score, "flag": flag, "reason": reason})
            if flag:
                candidates.append(Prompt(scenario, TEXTS[scenario], reason, self.n_valid, time_s, score))
        if self.no_strategy is None:
            return [p for p in [self._fire(candidates)] if p]
        self.pending = {"candidates": candidates, "time_s": time_s, "round_id": self.n_valid}
        return []

    def _decide(self, time_s):
        """等過語音之後：加上情境④ 的判斷，四個情境一起依 PRIORITY 決定。提示時間 = 現在。"""
        pending, self.pending = self.pending, None
        candidates = [replace(p, time_s=time_s) for p in pending["candidates"]]
        result = self.no_strategy.finish(time_s)  # 收掉最近 4 回合的視窗（下一回合開始不會重複收）
        if result is not None:
            self.judgments.append({"round_id": pending["round_id"], "time_s": time_s,
                                   "scenario": "no_strategy", "score": result["score"],
                                   "flag": result["flag"],
                                   "reason": result["reason"] or f"唸 {result['spoken']} 次、指 {result['pointing']} 次"})
            if result["flag"] == 1:
                candidates.append(Prompt("no_strategy", TEXTS["no_strategy"], result["reason"],
                                         pending["round_id"], time_s, result["score"]))
        return [p for p in [self._fire(candidates)] if p]

    def _judge_fast(self, window, in_window, rounds):
        column = "pause_s" if self.simulated else "confirmed_gap_s"
        values = make_datasets.nums(in_window, column)
        if len(values) < WINDOW:
            return None, None, f"{column} 不足 {WINDOW} 回合"
        mean = statistics.mean(values)
        flag = int(mean <= self.fast_max_s)
        what = "停頓" if self.simulated else "兩張翻開的間隔"
        return -mean, flag, f"最近 {WINDOW} 回合平均{what} {mean:.2f} 秒（門檻 {self.fast_max_s} 秒）"

    def _judge_jumpy(self, window, in_window, rounds):
        feats = make_datasets.window_features(window, in_window, make_datasets.round_context(rounds))
        names = self.jumpy["features"]
        x = [[0.0 if feats[f] is None else float(feats[f]) for f in names]]
        score = float(self.jumpy["model"].decision_function(x)[0])
        flag = int(score >= self.jumpy["threshold"])
        reason = (f"略過已知配對牌 {window['skipped_known']}/{window['known_opportunities']} 次、"
                  f"重翻已知不合的牌 {window['repeated_known_misses']} 次（SVM 分數 {score:.2f}）")
        slots = [s for r in in_window for s in (r["first_slot_id"], r["second_slot_id"]) if s]
        ordered = order_ratio(slots, self.meta["cols"])
        if flag and ordered >= ORDERLY_MIN:
            # SVM 只看有沒有用到記憶（訓練資料裡沒人照順序翻），照順序翻不是「跳來跳去」；
            # 沒用記憶的部分交給情境④（唸出來、用手指）
            flag = 0
            reason += f"；但照順序翻（{ordered:.0%} 的翻牌照順序），不算亂翻"
        return score, flag, reason

    def _judge_repeat(self, window, in_window, rounds):
        info = self._repeat_info.get(self.n_valid)
        if not info:
            return None, None, "repeat_detector 沒有這個視窗"
        flag = int(info["raw_flag"] and not info["guard_blocked"])
        reason = info["reason"] + (f"（防呆：{info['guard_blocked']}）" if info["guard_blocked"] else "")
        return info["score"], flag, reason

    def _fire(self, candidates):
        if not candidates:
            return None
        if {c.scenario for c in candidates} & {"repeat", "fast"}:
            # ③① 成立時不提 ②：② 的模型對大部分「沒用到記憶」的玩法都會成立（真人資料一直翻同一張
            # 的視窗 76–89%、翻太快的 45–54% 也標 ②），③① 比較具體；不然輪流時 ② 會一直插進來。
            # ② 和 ④ 都是「沒用策略」，兩個一起成立時照常輪流（一個教唸／指，一個教照順序翻）
            candidates = [c for c in candidates if c.scenario != "jumpy"]
        if self.prompts and (self.n_valid - self.last_prompt_round < self._cooldown() or
                             candidates[0].time_s - self.prompts[-1].time_s < self.min_gap_s):
            return None
        candidates = [c for c in candidates if self._rested(c.scenario)]
        if not candidates:
            return None
        ranked = sorted(candidates, key=lambda p: PRIORITY.index(p.scenario))
        prompt = ranked[0]
        if len(ranked) > 1 and self.prompts and self.prompts[-1].scenario == prompt.scenario:
            prompt = ranked[1]  # 輪流：上次剛提示過這個情境，換下一個也成立的，不要一直同一句
        if self.last_matched:  # 剛翻對：不打斷，也不佔冷卻
            self.suppressed.append(prompt)
            return None
        self.last_prompt_round = self.n_valid
        self.prompts.append(prompt)
        return prompt

    def _cooldown(self):
        """任何提示之後要隔幾個有效回合：前兩次 cooldown_rounds，之後每次多 GROW_ROUNDS（最多 2 次），
        孩子一直沒改時越說越少。"""
        return self.cooldown_rounds + GROW_ROUNDS * min(max(len(self.prompts) - 2, 0), 2) \
            if self.backoff_rounds else self.cooldown_rounds

    def _rested(self, scenario):
        """同一句說過 n 次後，要隔 冷卻 + n × backoff_rounds（n 最多算 2）個有效回合才能再說。"""
        shown = [p for p in self.prompts if p.scenario == scenario]
        if not shown:
            return True
        need = self.cooldown_rounds + self.backoff_rounds * min(len(shown), 2)
        return self.n_valid - shown[-1].round_id >= need


def order_ratio(slots, cols):
    """翻牌順序有多規律：相鄰兩次翻牌（格位 S01、S02…，由左往右、由上往下編號）往同一個方向
    走 0–2 格的比例，取四個方向（左→右、右→左、上→下、下→上）最高的。0 = 同一張再翻
    （例如 12 翻完蓋回、再從 2 開始翻 23），1–2 = 下一張或跳過一張已配對的。"""
    idx = [int(s[1:]) - 1 for s in slots]
    steps = [b - a for a, b in zip(idx, idx[1:])]
    if not steps:
        return 0.0
    cols = int(cols)
    directions = ({0, 1, 2}, {0, -1, -2}, {0, cols, 2 * cols}, {0, -cols, -2 * cols})
    return max(sum(d in ok for d in steps) for ok in directions) / len(steps)


def timeline_row(prompt):
    """寫進 timeline.csv 的提示事件：event = prompt_<情境>，evidence = 分數與原因。"""
    score = "" if prompt.score is None else f"score={prompt.score:.3f};"
    return {"time_s": prompt.time_s, "event": f"prompt_{prompt.scenario}", "slot_id": "",
            "card_id": "", "evidence": score + prompt.reason}
