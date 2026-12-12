# Handoff: Scenario ③ (`repeat`) Detector, 16-Card Back-Tag Deck & Performance Upgrade

> Audience: Teammates and coding agents integrating Scenario ③, the 16-card duplex AprilTag deck, or real-time hand/card tracking.  
> Branch: `feat/repeat-and-16cards` (branched from `main`)

---

## 1. Scope & File Manifest

| File | Status | Responsibility |
|---|---|---|
| `repeat_detector.py` | Added | Scenario ③ feature extractor (`SessionStateTracker`, `extract_window_features`), ML + rule hybrid `RepeatDetector`, offline `timeline.csv` CLI (`analyze_timeline`) |
| `training/train_repeat_model.py` | Added | Session-grouped 80/20 split + 5-fold CV trainer on `data/sim` (`repeat` vs `normal`), saves `models/repeat_detector.joblib` |
| `models/repeat_detector.joblib` | Added | Trained Random Forest bundle (`rf_d=None_leaf=5`, `threshold = 0.5717`, 16 features) |
| `tools/make_16card_pdf.py` | Added | Extracts 8 cross-category pairs from `../卡牌.pdf`, renders 4-page A4 long-edge duplex PDF with back `tag36h11` (`100–131`), verifies & writes `decks/deck16_mixed.json` |
| `decks/deck16_mixed.json` | Added | Reference outline (`150 DPI` card-local px) and front/back AprilTag corner templates for all 16 cards |
| `card_locator.py` | Modified | Loads `decks/deck16_mixed.json` alongside legacy `CARDS` (`0–15`), adds `back_cards`, optional `upscale` and `roi` cropping, tuned ArUco params (`step=10`, `minMarkerPerimeterRate=0.015`) |
| `board_tracker.py` | Modified | Adds `back_tag` mode to `BoardTracker`, `detect_tag_board()`, `.slot_count`, and dynamic ID-based `CardTagBoardTracker` (no startup wait, movement-tolerant) |
| `hand_tracking.py` | Modified | Adds `--tag-board`, `--rows`, `--cols`, `--deck`, `--tag-scale`, `--repeat-model`, `--no-repeat-prompt`; 640px MediaPipe + ROI AprilTag in parallel + decoupled 30 FPS live preview; integrates `RepeatDetector` into `GamePanel` and `timeline.csv` |
| `memory_game.py` | Modified | Expands `CARD_LABELS` to all 24 card kinds (`FRUIT_LABELS` kept as alias), adds `MemoryGame.set_prompt()`/`clear_prompt()`, redesigns `GamePanel` (`494×682`) to a clean light desktop layout with Scenario ③ hint callout |
| `requirements.txt` | Modified | Adds `scikit-learn>=1.6`, `joblib>=1.4` |
| `README.md` | Modified | Documents 16-card `--tag-board` mode, `repeat_detector.py` CLI, `train_repeat_model.py`, and test command |
| `tests/test_repeat_and_16cards.py` | Added | 11 new unit tests covering 16-card PDF/JSON, `BoardTracker` `back_tag`, `CardTagBoardTracker` incremental & movement tolerance, `upscale`/`roi`, `RepeatDetector`, `build_dataset.py` compat, and `GamePanel` |
| `../卡牌_16張雙面含背面AprilTag.pdf` | Generated (outside repo) | 4-page A4 duplex PDF (`Front1 → Back1 → Front2 → Back2`, columns mirrored for Flip-on-Long-Edge printing) |

---

## 2. 16-Card Deck & AprilTag Allocation (`tag36h11`)

- **Zero tag-ID collision**: Legacy 8 fruit cards in `card_locator.py` (`banana_1/2`, `watermelon_1/2`, `grape_1/2`, `lemon_1/2`) use front IDs `0–15`. The 16-card deck excludes those completely and uses front IDs `24–27, 32–35, 36–43, 48–51, 72–75, 84–91` and back IDs `100–131`.
- **Back layout**: 2 crisp `tag36h11` markers per card (top-left + bottom-right) with white quiet zones, mirrored horizontally (`col 1 <-> col 2`) on duplex back pages (`P2`, `P4`).

| `card_id` | 中文 | Category | Front Tags | Back Tags | Duplex Layout (`Front -> Back`) |
|---|---|---|---|---|---|
| `car_1` | 汽車 | `vehicle` | `[36, 37]` | `[100, 101]` | `P1->P2 R1 C1->2` |
| `car_2` | 汽車 | `vehicle` | `[38, 39]` | `[102, 103]` | `P1->P2 R1 C2->1` |
| `bus_1` | 公車 | `vehicle` | `[40, 41]` | `[104, 105]` | `P1->P2 R2 C1->2` |
| `bus_2` | 公車 | `vehicle` | `[42, 43]` | `[106, 107]` | `P1->P2 R2 C2->1` |
| `airplane_1` | 飛機 | `vehicle` | `[48, 49]` | `[108, 109]` | `P1->P2 R3 C1->2` |
| `airplane_2` | 飛機 | `vehicle` | `[50, 51]` | `[110, 111]` | `P1->P2 R3 C2->1` |
| `frog_1` | 青蛙 | `animal` | `[72, 73]` | `[112, 113]` | `P1->P2 R4 C1->2` |
| `frog_2` | 青蛙 | `animal` | `[74, 75]` | `[114, 115]` | `P1->P2 R4 C2->1` |
| `elephant_1` | 大象 | `animal` | `[84, 85]` | `[116, 117]` | `P3->P4 R1 C1->2` |
| `elephant_2` | 大象 | `animal` | `[86, 87]` | `[118, 119]` | `P3->P4 R1 C2->1` |
| `lion_1` | 獅子 | `animal` | `[88, 89]` | `[120, 121]` | `P3->P4 R2 C1->2` |
| `lion_2` | 獅子 | `animal` | `[90, 91]` | `[122, 123]` | `P3->P4 R2 C2->1` |
| `orange_1` | 橘子 | `fruit` | `[24, 25]` | `[124, 125]` | `P3->P4 R3 C1->2` |
| `orange_2` | 橘子 | `fruit` | `[26, 27]` | `[126, 127]` | `P3->P4 R3 C2->1` |
| `kiwi_1` | 奇異果 | `fruit` | `[32, 33]` | `[128, 129]` | `P3->P4 R4 C1->2` |
| `kiwi_2` | 奇異果 | `fruit` | `[34, 35]` | `[130, 131]` | `P3->P4 R4 C2->1` |

`decks/deck16_mixed.json` stores `outline_px`, `front_tags`, and `back_tags` in card-local pixel coordinates at `150 DPI` (`525.0 × 320.83 px` for `252.0 × 154.0 pt` cards). Regenerate PDF + JSON with:

```powershell
python tools/make_16card_pdf.py
```

---

## 3. Vision, Tracking & Performance Architecture

### `card_locator.py`
- `CardLocator(deck_path=None, upscale=1.0)`: loads legacy `CARDS` (`0–15`) plus `decks/deck16_mixed.json` (if present) by default.
- ArUco detector settings (`DICT_APRILTAG_36h11`): `CORNER_REFINE_SUBPIX`, `minMarkerPerimeterRate=0.015`, `polygonalApproxAccuracyRate=0.05`, `adaptiveThreshWinSizeMin=7`, `adaptiveThreshWinSizeMax=23`, `adaptiveThreshWinSizeStep=10`.
- `locate(frame, upscale=None, roi=None)` returns the original dict keys **plus** `"back_cards"`:
  - `cards`: front-facing cards only (legacy consumers unchanged).
  - `back_cards`: back-facing cards (`side="back"`).
  - `roi=(x1, y1, x2, y2)` crops `gray` before detection and adds `(x1, y1)` back to all tag coordinates so returned `tags`, `cards`, `back_cards`, and `frame_size_px` remain in full-frame coordinates.
  - `upscale > 1.0` runs a supplementary `INTER_CUBIC` upscaled pass and merges newly found `tag_id`s.

### `board_tracker.py`
- **Legacy fixed-slot `BoardTracker(calibration, frame, confirmations=3)`**:
  - Supports `"mode": "back_tag"` (skips white-back contrast checks, confirms `flip_down` via `back_cards` with evidence `back_both_tags` / `back_single_tag`) as well as legacy `"white"` mode.
  - `detect_tag_board(card_result, count, frame_size, rows=None, cols=None)` builds a `back_tag` calibration from `count` detected back cards.
  - Exposes `.slot_count` property (`len(self.slots)`).
- **Dynamic card-ID `CardTagBoardTracker(frame, count=16, rows=None, cols=None, confirmations=3)`**:
  - Starts immediately with `0` pre-calibrated slots (`tracker.slot_count == max(count, len(cards))`, so `MemoryGame(tracker.slot_count)` starts with `goal = 8` pairs right away).
  - Registers cards incrementally as their front or back AprilTags appear, and updates each card's polygon/center whenever unambiguously observed — **nudging/sliding cards during play does not break `flip_down` or fingertip `at(point)` tracking**.
  - Locks `card_id -> slot_id` (`S01..S{N}`) on the first `flip_up` (`_slots_locked = True`); late-arriving cards receive the spatially nearest unused `slot_id`.
  - Uses the same `confirmations = 3` debounce and emits identical `(event, slot_id, card_id, evidence)` tuples.

### `hand_tracking.py` CLI & Live Pipeline
- New flags: `--tag-board`, `--rows`, `--cols`, `--deck`, `--tag-scale` (default `1.0`), `--repeat-model` (default `models/repeat_detector.joblib`), `--no-repeat-prompt`.
- Selecting `--tag-board` (or `--auto-board --slots > 8` when `back_specs` are loaded) activates `CardTagBoardTracker`. Legacy `--auto-board` (`--slots 8`) continues using `detect_board_at_start()` (which also checks `detect_tag_board` with 2× startup upscaling + 3s cross-frame accumulation before falling back to `detect_white_board`).
- **Performance optimizations**:
  - `detect_hands_fast()` resizes frames wider than `HAND_DETECT_WIDTH = 640` via `INTER_AREA` before `MediaPipe` (`HandLandmarker` normalized coordinates map directly back to full resolution).
  - `compute_board_roi(tracker, frame_size, pad=120)` crops AprilTag detection to the card area on 9 of 10 frames (`frame_idx % 10 != 0`), running full-frame every 10th frame.
  - `ThreadPoolExecutor(max_workers=1)` runs `locator.locate` in parallel with `detect_hands_fast`.
  - In `live` camera mode, `vision_loop` runs in a background thread while the main thread polls `LiveCapture.get_latest()`, overlays the latest detections, renders `GamePanel`/`EventTimeline` under `state_lock`, and refreshes the OpenCV window smoothly at ~30 FPS. Offline video mode remains strictly sequential and deterministic.

---

## 4. Scenario ③ (`repeat`) Detector Specification

### Prompt & Window Contract (`repeat_detector.py`)
- `WINDOW_SIZE = 4` valid two-flip rounds (sliding by 1 valid round).
- Exact `PROMPT_TEXT`:
  > `這樣一直翻同一張，或是同一區的牌容易卡關喔！要不要試試看翻別張或是往其他地方找找看？`

### The 16 `REPEAT_FEATURES`
1. `distinct_slots`: unique slots flipped in the 4-round window (`1..8`)
2. `distinct_ratio`: `distinct_slots / min(8, n_cards)`
3. `max_slot_repeat`: max flips on any single slot in the window (`1..4`)
4. `single_slot_share`: `max_slot_repeat / 8.0`
5. `repeat_slot_flips_in_window`: `8 - distinct_slots`
6. `flip_spread`: mean pairwise Chebyshev distance across the 8 flips ÷ `max(rows - 1, cols - 1)`
7. `bbox_area_ratio`: `((max_r - min_r + 1) * (max_c - min_c + 1)) / n_cards`
8. `consec_round_dist_mean`: mean normalized Chebyshev shift between consecutive rounds in the window
9. `repeats_prev_sum`: sum of `repeats_prev_round` across the 4 rounds
10. `rounds_with_repeat`: count of rounds in window repeating ≥ 1 slot from the previous round
11. `repeat_same_pair`: count of rounds repeating an unordered slot pair that previously mismatched
12. `slot_prev_flips_mean`: mean prior flip count across all 8 flips in the window
13. `first_known_no_partner`: count of rounds whose first card was previously seen without a seen partner
14. `new_card_flips`: count of previously unseen slots flipped in the window (`0..8`)
15. `unseen_available_ratio`: `unseen_after / n_cards` at window end
16. `n_cards`: `rows * cols`

### Hybrid Decision & Guardrails (`RepeatDetector`)
- **Positive trigger**: `(model_score >= threshold)` OR `tight_region_hit`, where:
  - `model_score = predict_proba[:, 1]` from `models/repeat_detector.joblib` (`rf_d=None_leaf=5`, `threshold = 0.5717`).
  - `tight_region_hit = (bbox_area_ratio <= 0.35 and flip_spread <= 0.35 and distinct_ratio <= 0.50 and unseen >= 4)` (catches early 2×2 quadrant fixation on 4×4; empirically hits only `2/450` `normal` vs `134/1054` `repeat` windows in `data/sim`).
- **Guardrails (suppresses trigger if any holds)**:
  - Endgame: `unseen < min_unseen` (`min_unseen = 1`)
  - High match progress: `win_matches > max_matches_in_window` (`max_matches_in_window = 2`)
  - Cooldown: `round_id - last_prompt_round < cooldown_rounds` (`cooldown_rounds = 3`)

### Training & Evaluation Summary (`training/train_repeat_model.py`)
Trained on `data/sim` (`repeat` vs `normal`, 1,504 windows across `2×4`, `2×7`, `3×6`, `4×4`, `6×8`, split strictly by `session_id` 80/20 with per-session equalized `sample_weight`):
- 5-fold CV (train split, `1,185` windows): weighted AP = `0.954`, weighted F1 = `0.887`.
- Held-out test split (`319` windows: `232` pos, `87` neg): window Precision = `0.941`, Recall = `0.828`, F1 = `0.881`, AP = `0.974`, `normal` FPR = `0.138`; session-level TP = `5`, FP = `0`, FN = `1`, TN = `6` (`2×4` F1 = `1.000`, `4×4` P = `0.923` / F1 = `0.769` / FPR = `0.085`).

### Public Python API & Offline CLI
```python
from repeat_detector import RepeatDetector, analyze_timeline

det = RepeatDetector(rows=4, cols=4)  # loads models/repeat_detector.joblib
alerts = det.update_from_events(events, time_ms)  # list[RepeatAlert]
# RepeatAlert: window_id, round_id, time_s, score, threshold, prompt, reason, features
```
```powershell
python repeat_detector.py data/sim/repeat/jyunnnn_20261201-202742
python repeat_detector.py session_16.csv --rows 4 --cols 4 --out repeat_result.csv
```

---

## 5. Data Format & Cross-Module Integration Contracts

- **`timeline.csv` parity with `sim_game`**: `hand_tracking.py --timeline` and `sim_game/storage.py` emit the exact same 11-column CSV header:
  `frame,time_s,event,slot_id,card_id,hand_track_id,handedness,point_started_s,point_last_seen_s,duration_s,evidence`
- **Prompt logging**: When `RepeatDetector` fires in `hand_tracking.py`, it writes a row with `event = "prompt_repeat"` and `evidence = f"score={alert.score:.3f};{alert.reason}"` (`slot_id` and `card_id` blank). `training/build_dataset.py` explicitly filters `FLIP_EVENTS = ("flip_up", "flip_down", "front_seen")` and ignores `prompt_repeat`.
- **Feeding live 4×4 sessions into `training/build_dataset.py`**: `hand_tracking.py` writes standalone CSVs (`--csv`, `--flips`, `--timeline`). To convert a live `4×4` recording via `training/build_dataset.py`, place `timeline.csv` inside a session folder with `meta.json` (`{"rows": 4, "cols": 4}`), otherwise `build_dataset.py` defaults to `2×4`.
- **Integrating with `speech` / external event bus**: Wrap `RepeatDetector(rows, cols)` in a module subscribed to `game.flip` / flip-down events, or feed `round_summary.csv` / `timeline.csv` via `analyze_timeline()`.

---

## 6. UI Changes (`memory_game.py`)

- `CARD_LABELS` (aliased as `FRUIT_LABELS` for backward compatibility) covers all 24 kinds in `sim_game/assets/cards/cards.json`.
- `MemoryGame.set_prompt(text, reason="", hold_turns=2)` displays the Scenario ③ hint banner in `GamePanel` (`494×682`, warm off-white `#f5f4f0` desktop layout) for 2 turns or until a pair matches.

---

## 7. Verification & Invariants ("Do Not Break")

- **Automated tests**: `python -m unittest discover -s tests -v` — **26 / 26 passing** (`test_handoff.py`, `test_sim_training.py`, `test_repeat_and_16cards.py`).
- **CPU latency benchmark** (measured on `1920×1080` desktop image on local Windows CPU): parallel `(640px MediaPipe || ROI fast AprilTag)` = **`37.2 ms / frame` (`26.9 FPS`)**, vs `1,587 ms / frame` (`0.6 FPS`) before optimization.
- **Not yet verified**: full end-to-end live webcam playthrough with the newly printed 16 cards under physical lighting/hand occlusion (offline/synthetic rendering & user screenshot diagnostics were verified).
- **Invariants to preserve**:
  1. Never assign AprilTag IDs `0–15` to new cards (`CARDS` in `card_locator.py` relies on them).
  2. Keep `CardLocator.locate()["cards"]` restricted to front-facing cards (`back_cards` lives in its own key).
  3. Keep `timeline.csv` 11-column header unchanged and ensure `RepeatDetector` training (`train_repeat_model.py`) and inference (`repeat_detector.py`) share `SessionStateTracker` and `extract_window_features`.
  4. Never split overlapping 4-round windows across train/test in `train_repeat_model.py`; always split by `session_id`.
