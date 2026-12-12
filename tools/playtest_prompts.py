"""模擬幾種孩子玩完整一局，看即時提示出現的時機與次數（docs/LIVE_PROMPTS.md「頻率與時機」）。

用真的 sim_game/game.py 與 live_prompts.LivePrompter（開語音），時間每 50 毫秒推進一次，
唸牌名約 2–3.5 秒後才送到（同內建語音的延遲）。每種孩子玩 20 局，分「不理提示」和「聽了會改」。

  python tools/playtest_prompts.py                 # 8 張、16 張隨機牌
  python tools/playtest_prompts.py all,random8     # 指定牌組（逗號分隔）
"""
import collections
import random
import statistics
import sys
import warnings
from pathlib import Path

warnings.simplefilter("ignore")
ROOT = str(Path(__file__).resolve().parent.parent)
sys.path[:0] = [ROOT + "/sim_game", ROOT]
import game
from live_prompts import LivePrompter

STYLES = {  # think: 翻牌前想多久(秒)；memory: 記得看過的牌的機率；speak: 翻開後唸牌名的機率
    "good":        dict(think=1.6, memory=0.95, use=True,  order="ltr",    speak=0.7, repeat=0.0, hover=True),
    "good_quiet":  dict(think=1.6, memory=0.9,  use=True,  order="ltr",    speak=0.0, repeat=0.0, hover=True),
    "fast":        dict(think=0.25, memory=0.5, use=True,  order="random", speak=0.0, repeat=0.0, hover=False),
    "jumpy":       dict(think=1.4, memory=0.0,  use=False, order="any",    speak=0.6, repeat=0.0, hover=True),
    "jumpy_quiet": dict(think=1.4, memory=0.0,  use=False, order="any",    speak=0.0, repeat=0.0, hover=True),
    "repeat":      dict(think=1.3, memory=0.3,  use=True,  order="random", speak=0.4, repeat=0.75, hover=True),
    "no_strategy": dict(think=1.5, memory=0.0,  use=False, order="ltr",    speak=0.0, repeat=0.0, hover=True),
    "kid":         dict(think=1.0, memory=0.6,  use=True,  order="random", speak=0.3, repeat=0.15, hover=True),
}
FIX = {"fast": dict(think=1.6), "no_strategy": dict(speak=0.7, memory=0.8, use=True),
       "jumpy": dict(order="ltr", memory=0.7, use=True), "repeat": dict(repeat=0.0, memory=0.7)}


class Player:
    def __init__(self, style, rng, responsive=False):
        self.p = dict(STYLES[style]); self.rng = rng; self.responsive = responsive
        self.seen = {}; self.prev_first = None

    def heard(self, scenario):
        if self.responsive and self.rng.random() < 0.8:
            self.p.update(FIX[scenario])

    def knows(self, slot):
        return slot in self.seen and self.rng.random() < self.p["memory"]

    def pick(self, g, first=None):
        p, rng = self.p, self.rng
        open_ = [s for s in g.board.layout if s not in g.matched and s not in g.face_up]
        kind = lambda s: game.kind_of(g.board.layout[s])
        if first is None and self.prev_first in open_ and rng.random() < p["repeat"]:
            return self.prev_first
        if p["use"]:
            if first:
                partner = [s for s in open_ if s in self.seen and self.seen[s] == kind(first) and self.knows(s)]
                if partner: return partner[0]
            else:
                by = collections.defaultdict(list)
                for s in open_:
                    if s in self.seen and self.knows(s): by[self.seen[s]].append(s)
                pair = [v for v in by.values() if len(v) == 2]
                if pair: return pair[0][0]
        unseen = [s for s in open_ if s not in self.seen]
        if p["order"] == "ltr" and unseen: return unseen[0]
        if p["order"] == "random" and unseen: return rng.choice(unseen)
        # 不記得：已知的牌也照翻（避開剛剛知道不合的牌時才有記憶）
        known_bad = [s for s in open_ if first and s in self.seen and self.seen[s] != kind(first) and self.knows(s)]
        pool = [s for s in open_ if s not in known_bad] or open_
        return rng.choice(pool)


def play(style, deck="random8", seed=0, responsive=False, speech=True):
    rng = random.Random(seed)
    g = game.MemoryGame(game.Board.deal(deck, seed))
    pl = Player(style, rng, responsive)
    pr = LivePrompter(g.board.rows, g.board.cols, speech=speech)
    t, sent, said_q, shown = 0.0, 0, [], []
    def step(to):
        nonlocal t, sent
        while t < to:
            t = round(t + 0.05, 3)
            g.poll(t)
            new, sent = g.events[sent:], len(g.events)
            out = []
            for ev in new:
                out += pr.add(ev["event"], ev["slot_id"], ev["card_id"], ev["time_s"],
                              hand_id=ev.get("hand_track_id", ""), duration_s=ev.get("duration_s"))
            for arr, start in [x for x in said_q if x[0] <= t]:
                pr.said(start); said_q.remove((arr, start))
            out += pr.poll(t)
            for p in out:
                last = g.turns[-1] if g.turns else None
                shown.append(dict(scenario=p.scenario, round=len(g.turns), t=t, after_match=bool(last and last.matched),
                                  delay=t - last.time_s if last else 0, mid=len(g.selection) == 1))
                pl.heard(p.scenario)
    def flip(slot):
        think = max(0.15, rng.gauss(pl.p["think"], 0.3 * pl.p["think"]))
        if pl.p["hover"] and think > 0.6:
            step(t + think - 0.5); g.hover_enter(slot, t); step(t + 0.5)
        else:
            step(t + think)
        g.click(slot, t); g.hover_leave(t + 0.01)
        pl.seen[slot] = game.kind_of(g.board.layout[slot])
        if speech and rng.random() < pl.p["speak"]:
            start = t + rng.uniform(0.3, 1.0)
            said_q.append((start + 1.0 + rng.uniform(1.2, 2.5), start))
    while not g.finished and len(g.turns) < 80:
        a = pl.pick(g); flip(a); pl.prev_first = a
        b = pl.pick(g, a); flip(b)
        if not g.turns[-1].matched:
            step(t + max(0.3, rng.gauss(1.2, 0.3)))
            for s in (a, b):
                step(t + 0.3); g.click(s, t)
    step(t + 4)
    return dict(style=style, rounds=len(g.turns), dur=t, shown=shown)


if __name__ == "__main__":
    decks = sys.argv[1].split(",") if len(sys.argv) > 1 else ["random8", "random16"]
    for deck in decks:
        print(f"===== {deck}")
        for responsive in (False, True):
            print("--- 孩子聽提示會改" if responsive else "--- 孩子不理提示")
            for style in STYLES:
                games = [play(style, deck, seed, responsive) for seed in range(20)]
                cnt = collections.Counter(s["scenario"] for gm in games for s in gm["shown"])
                per = statistics.mean(len(gm["shown"]) for gm in games)
                rounds = statistics.mean(gm["rounds"] for gm in games)
                dur = statistics.mean(gm["dur"] for gm in games)
                first = [gm["shown"][0]["round"] for gm in games if gm["shown"]]
                gaps = [b["t"] - a["t"] for gm in games for a, b in zip(gm["shown"], gm["shown"][1:])]
                none = sum(not gm["shown"] for gm in games)
                bad = sum(s["after_match"] for gm in games for s in gm["shown"])
                d = [x["delay"] for gm in games for x in gm["shown"]]
                mid = sum(x["mid"] for gm in games for x in gm["shown"])
                print(f"{style:<12} 回合{rounds:5.1f} {dur:5.0f}s | 每局提示 {per:4.1f}（0 次的局 {none:2}/20）"
                      f" 首次第 {statistics.median(first) if first else '-'} 回合 間隔中位 {statistics.median(gaps) if gaps else 0:4.0f}s"
                      f" | {dict(cnt.most_common())}{'  翻對後提示!' + str(bad) if bad else ''}")
                if d:
                    print(f"{'':<12} 回合完成到提示 中位 {statistics.median(d):.1f}s，下一回合翻了一張才跳 {mid}/{len(d)}")
