# Memory Card Detective

**Multimodal Behavioral Scaffolding for Early-Childhood Physical Memory Card Games**

[![Course](https://img.shields.io/badge/NTHU-11510CS460200%20Intro%20to%20ML-blue)](https://github.com/fishhh0710/ML-FinalProject)
[![Track](https://img.shields.io/badge/Track-Interdisciplinary%20(KEE%20100300)-teal)](Group24_Memory_Card_Detective_Report.pdf)
[![Report](https://img.shields.io/badge/Final%20Report-PDF%20(6%20Pages)-red)](Group24_Memory_Card_Detective_Report.pdf)
[![Tests](https://img.shields.io/badge/Tests-156%20Passing-brightgreen)](docs/TESTING.md)

![Physical Tabletop Setup and Live Behavioral Scaffolding](docs/assets/fig0_teaser.png)

## Overview

**Memory Card Detective** is an interdisciplinary system developed for 4–6-year-old early-childhood classrooms. Instead of replacing physical tabletop cards with a tablet app, an overhead webcam and microphone monitor *how* a child plays in real time—tracking card flips, fingertip pointing, and spoken Mandarin card names—to detect four pedagogical strategy failures and deliver gentle, fadeable Mandarin scaffolding hints without giving away answers.

📄 **Full Report:** [Group24_Memory_Card_Detective_Report.pdf](Group24_Memory_Card_Detective_Report.pdf)

### Four Pedagogical Scenarios

| Scenario | Developmental Basis | Real-Time Detector (4-Round Window) | Mandarin Scaffolding Prompt (Gloss) |
|---|---|---|---|
| **(1) Fast Flipping** (`fast`) | Weak inhibitory control; insufficient visual encoding | Pause-time rule (`<= 0.437s` sim / `<= 1.0s` cam) | Slow down, observe color and shape, and try naming it aloud. |
| **(2) Jumpy Flipping** (`jumpy`) | Unsystematic spatial search; visuospatial overload | 9-feature Linear SVM + sweep guard (`order_ratio < 0.85`) | Jumping around makes it hard to remember; flip left-to-right in order. |
| **(3) Repeat / Fixation** (`repeat`) | Perseveration and rigid set-shifting | 16-feature Random Forest + tight-quadrant rule | Flipping the same card or area gets you stuck; try other areas. |
| **(4) No Strategy** (`no_strategy`) | Verbal/gesture production deficiency | Multimodal rule (0 spoken labels, 0 pointing dwells, >= 1 miss) | Say the animal/fruit aloud or point at its spot to remember better. |

---

## Key Results

- **Leakage-Free Evaluation (`benchmark/`):** Evaluated across **120 sessions** (2,940 four-round sliding windows) with human mouse sessions and scripted bot sessions (`Yu`) reported separately. Naive random window splitting leaks 75%-overlapping neighbors and inflates 1-NN F1 by **+0.10** (Fast), **+0.07** (Jumpy), and **+0.04** (Repeat); strict session-grouped splits eliminate this inflation.
- **When Rules Beat ML vs. When ML Is Essential:**

| Scenario | Method | Human F1 | Human AP | Human FPR | Human Sess. F1 | *Yu* F1 |
|---|---|---:|---:|---:|---:|---:|
| **(1) Fast** | **Rule (`<= 0.437s`)** | **0.854** | 0.888 | **17.4%** | **0.889** | 0.833 |
| (1) Fast | Linear SVM (`C=0.1`) | 0.704 | **0.908** | 100.0% | 0.667 | **1.000** |
| **(2) Jumpy** | Rule (`a_rule`, 71% cov.) | **0.786** | 0.829 | 57.1% | 0.727 | **0.989** |
| **(2) Jumpy** | **Linear SVM (`C=1`, 100% cov.)** | 0.764 | **0.873** | **34.8%** | **1.000** | 0.948 |
| **(3) Repeat** | Rule (`rule_owner`) | 0.530 | 0.753 | **2.9%** | 0.400 | 0.968 |
| **(3) Repeat** | **Random Forest (`leaf=5`, 16 feat.)** | **0.842** | **0.935** | 17.4% | **1.000** | **1.000** |

- **42.7× Real-Time CPU Speedup:** Adaptive thresholding tuning, padded board-ROI cropping, 640px MediaPipe resizing, and parallel execution reduce 1080p Windows CPU latency from **1587.5 ms (0.6 FPS)** to **37.2 ms (26.9 FPS)**.
- **Playtest & Automated Verification:** Validated across 8 simulated child personas (`tools/playtest_prompts.py`), **156/156 passing tests** (`119` root `unittest` + `37` `speech` `pytest`), and 12/17 dual-camera physical tabletop demonstrations.

---

## System Architecture

![System Architecture](docs/assets/fig1_system_architecture.png)

## Repository Structure

```text
ML-FinalProject/
├── Group24_Memory_Card_Detective_Report.pdf   # Final 6-page NeurIPS-style project report
├── hand_tracking.py         # Physical tabletop entry point (camera, MediaPipe, AprilTag, UI)
├── board_tracker.py         # Fixed-grid & dynamic CardTagBoardTracker
├── card_locator.py          # Dual-tag homography & single-tag perspective fallback
├── memory_game.py           # Match logic & redesigned light GamePanel scoreboard
├── live_prompts.py          # Conflict-aware LivePrompter (priority, suppression, cooldowns)
├── live_session.py          # Bridges physical tabletop events to LivePrompter & speech
├── local_speech.py          # Built-in microphone VAD + faster-whisper + Pinyin matcher
├── fast_detector.py         # Scenario 1 detector
├── repeat_detector.py       # Scenario 3 Random Forest + tight-quadrant guardrail detector
├── benchmark/               # Session-grouped splits, rule/SVM/RF training & unified evaluation
├── data/sim/                # Recorded simulated sessions (normal, fast, jumpy, repeat)
├── decks/                   # 16-card cross-category duplex deck metadata (deck16_mixed.json)
├── docs/                    # Setup, integrated game, live prompts, testing & audit reports
├── models/                  # Trained Scenario 3 Random Forest model (repeat_detector.joblib)
├── sim_game/                # Desktop mouse-driven memory game simulator
├── speech/                  # Standalone Mandarin ASR, Pinyin fuzzy matcher & Scenario 4 module
├── tests/                   # 119 root unit tests
├── tools/                   # 16-card duplex PDF generator & 8-child playtest simulator
└── training/                # Unified 11-column timeline dataset builder & model trainers
```

---

## Quick Start & Reproduction

### 1. Environment Setup (Windows, Python 3.12+)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Physical Tabletop Mode

- **8-Card White-Back Mode (default deck):**
  ```powershell
  python -u hand_tracking.py --camera 0 --backend dshow --auto-board --csv pointing_hd.csv --timeline session_hd.csv
  ```
- **16-Card Duplex AprilTag Mode (4×4 dynamic tracking, back IDs `100–131`):**
  ```powershell
  python -u hand_tracking.py --camera 0 --backend dshow --tag-board --slots 16 --rows 4 --cols 4 --csv pointing_16.csv --timeline session_16.csv
  ```
- **Enable Built-in Microphone Speech (`--speech`, activates Scenario 4 & spoken-name checks):**
  ```powershell
  python -u hand_tracking.py --camera 0 --backend dshow --tag-board --slots 16 --rows 4 --cols 4 --speech
  ```
- **Regenerate 16-Card A4 Duplex Printable PDF:**
  ```powershell
  python tools/make_16card_pdf.py
  ```

### 3. Desktop Simulator & Offline Analysis

- **Launch Mouse Simulator (supports 2×4, 4×4, etc., with live prompts & mic):**
  ```powershell
  python sim_game/app.py
  ```
- **Evaluate Scenario 3 Offline or Retrain Random Forest:**
  ```powershell
  python repeat_detector.py data/sim/repeat/jyunnnn_20261201-202742
  python training/train_repeat_model.py
  ```
- **Run 8-Child Simulated Playtest:**
  ```powershell
  python tools/playtest_prompts.py
  ```

### 4. Automated Tests

```powershell
python -m unittest discover -s tests -v
```

For the standalone `speech/` test suite (`37` `pytest` tests), see [speech/README.md](speech/README.md).

---

## Documentation

- [Integrated Game Guide (Sim / Physical / Speech)](docs/INTEGRATED_GAME.md)
- [Live Prompts & Arbitration Rules](docs/LIVE_PROMPTS.md)
- [Setup & Camera Troubleshooting](docs/SETUP.md)
- [Scenario 3 & 16-Card Duplex Deck Handoff](docs/SCENARIO3_AND_16CARDS.md)
- [Benchmark Protocol & Results](benchmark/RESULTS.md)
- [Simulator Guide](sim_game/README.md) · [Training Data Pipeline](training/README.md) · [Speech Module](speech/README.md) · [Testing Guide](docs/TESTING.md)

---

## Team & Acknowledgments

**Group 24 — `11510CS460200` Introduction to Machine Learning (National Tsing Hua University)**  
All five CS team members contributed equally (**20% each**):

- **江宇綸 (20%)** — Initial hand tracking, leakage-free benchmark, Scenario 2 rule/SVM detector, simulation data
- **姜語綺 (20%)** — Mouse simulator, `LivePrompter` arbitration, speech integration, unified benchmark, 8-child playtest, scripted data
- **邱宇晨 (20%)** — Offline Mandarin ASR (`VAD + faster-whisper`), Pinyin matcher & negation parser, Scenario 4 detector, web demo, speech tests
- **吳軍皞 (20%)** — Scenario 1 dataset audit, timing vs. context feature ablation, Scenario 1 detector, simulation data
- **陳柏余 (20%)** — Physical card tracking, Scenario 3 Random Forest detector, 16-card duplex deck, 42.7× CPU optimization, light UI, simulation data

We thank **Prof. Po-Chih Kuo** and the course TAs for their guidance, and our Interdisciplinary Track collaborators from the **Department of Early Childhood Education (KEE 100300)** for co-designing the pedagogical scenarios, Mandarin prompts, and classroom poster.
