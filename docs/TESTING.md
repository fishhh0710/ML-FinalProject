# 驗證流程

從含 `hand_tracking.py` 的交接包根目錄執行，並使用 [SETUP](SETUP.md) 安裝過依賴的 Python。

## 可重現測試

```powershell
python -m unittest discover -s tests -v
python hand_tracking.py --help
python card_locator.py --help
python -m tests.make_fixture test-output/board.avi
python hand_tracking.py test-output/board.avi --auto-board --csv test-output/points.csv --flips test-output/flips.csv --timeline test-output/timeline.csv -o test-output/annotated.mp4
Import-Csv test-output/flips.csv | Group-Object event
(Import-Csv test-output/timeline.csv).Count
```

`tests.make_fixture` 用現有 AprilTag 字典與幾何生成 1280×720、8 FPS、36 幀的測試影片。順序為白背、八張正面、空桌、同批正面、白背、再翻開。煙霧測試需要模型。期望 `flip_up` **16 筆**、`flip_down` **8 筆**、時間軸 **24 筆**，空桌再恢復正面的區間不應重複計入翻牌。輸出影片 36 幀，點位 CSV 只有標頭，因為合成素材沒有手。單元測試另外用模擬手部位置驗證停留。

無效校正的負向測試：

```powershell
python hand_tracking.py test-output/board.avi --board test-output/not-created.json
$LASTEXITCODE
```

期望錯誤包含 `Board file not found` 且退出碼為 2。

## 語音模組測試

在 `speech/` 資料夾用該資料夾的虛擬環境（見 [speech/README](../speech/README.md)）：

```bash
python -m pytest tests
```

25 項，ASR 用 mock，不需要模型。涵蓋 24 種牌名比對、唸對檢查（唸對、唸錯、聽不出牌名、沒唸、否定句與翻牌前不算）、肯定／否定句表、兩兩卡名不混淆、`config.json` 與 `sim_game/assets/cards/cards.json` 一致、VAD、WebSocket 端到端。真 Whisper 與麥克風需手動驗證：`python -m mcd.server`，開 http://127.0.0.1:8000。已用電腦合成語音（macOS Meijia）對真 Whisper `base` 測過 24 種牌各兩句（「這是X」「這不是X」），47/48 正確。這不是孩童聲音，也不含環境噪音。

## 2026-11-23 結果

| 項目 | 結果 | 證據 |
|---|---|---|
| 全新虛擬環境 | 通過 | 下載所有 wheels，再以 `--no-index --find-links` 安裝到未繼承系統套件的 Windows x64 Python 3.14.5 虛擬環境。 `pip check` 無套件衝突。 |
| 單元測試 | 5/5 通過 | 16 個 Tag 與八個格位、三幀確認、遮擋與未知、停留事件、回合與面板渲染、預覽開關的狀態處理。 |
| CLI 與錯誤輸入 | 通過 | 兩個 CLI help 能執行。無效校正的退出碼為 2，錯誤提示可操作。 |
| 測試影片與 MediaPipe | 通過 | 全新環境自動下載模型後成功執行。36 幀、16 筆翻開、8 筆蓋回、24 筆時間軸事件。逐筆比對翻牌 CSV 與時間軸的對應欄位一致。 |
| Windows 外接相機 | 此環境開啟失敗 | 以 DirectShow 試開索引 0 回傳關閉，沒有進入實體流程。裝置故障原因未判定。 |
| 真人手、實體牌整局、GUI 鍵盤及校正互動 | 尚未驗證 | 合成驗證覆蓋模組與 CSV，實體遮擋、光照和即時操作須由組員驗收。 |

## 共用設備實跑紀錄

使用者已用 [SETUP](SETUP.md) 的正式指令跑通即時流程。本機核對 `pointing_hd.csv` 有 416 筆手部觀測，`session_hd.csv` 有 44 筆事件（14 次翻開、6 次蓋回，以及各 12 筆停留開始與結束）。這些是程式輸出筆數，未與人工真值比對。實際取圖尺寸需從現場終端機確認，輸出檔不含此資訊。

## 實體驗收

使用 [README](../README.md) 指定的同一台共用相機和同一套八張實體牌，搭配暗色桌面或墊板與 GUI。從 [SETUP](SETUP.md) 的開局指令開始。沿用已跑通的正式指令，不需另外測 640×480。若要比對時間，保存一份與事件可對時的原始影片。交接包只包含合成素材的生成器。

| 手動案例 | 通過標準 |
|---|---|
| 白背自動定位 | 一次找到八格，標號順序及角點包住對應牌。每格先達 `down`。記錄終端機實際取圖尺寸。 |
| 逐張翻開與蓋回 | 八張牌逐張翻開、蓋回並保持到程式確認。人工標註格位與牌號逐筆吻合，維持正面時不重複記錄。 |
| 遮住與移開 | 手遮住正面、牌未翻面，移開不新增翻牌。先看見白背後再翻，才產生新的一次翻開。 |
| 指尖與停留 | 指定格位停超過 400 ms 有成對事件。快掃不計入。牌背可有格位且牌號空白。 |
| 配對與 GUI | 失配後等待蓋回，配對成功計一組。完成顯示 4/4。D 切換事件面板，Q/Esc 或關閉視窗後輸出檔可讀。 |

人工標註至少保留事件類型、格位、牌號和錄影時間。比對時區分首次觀測與程式確認時間。

## 2026-12-12 情境①時間＋盤面模型

本次僅新增離線分析、模型訓練及事件接口，沒有更改影像辨識。最初使用系統 Python 執行 `python -m unittest discover -s tests -v`，因缺 `cv2` 無法載入 `test_handoff`。為保留原環境，在被忽略的 `test-output/fast-env/` 建立繼承現有套件的環境，僅在該環境安裝 OpenCV，再完成全套測試。

```powershell
python -m venv --system-site-packages test-output/fast-env
.\test-output\fast-env\Scripts\python.exe -m pip install "opencv-contrib-python>=4.10,<5"
.\test-output\fast-env\Scripts\python.exe -m unittest discover -s tests -v
python training/audit_fast_data.py --include-remote-data --report docs/FAST_DATA_AUDIT.md
python training/train_fast_model.py --include-remote-data
python fast_detector.py training/output/fast/input_data/sim/fast/bill_20261205-235808 --out training/output/fast/bill_predictions.csv
python fast_detector.py training/output/fast/input_data/sim/normal/bill_20261205-235326 --rows 4 --cols 4 --out training/output/fast/bill_normal_predictions.csv
.\test-output\fast-env\Scripts\python.exe hand_tracking.py --help
.\test-output\fast-env\Scripts\python.exe card_locator.py --help
git diff --check
```

實際結果：

- Python 3.13.9、NumPy 2.3.5、scikit-learn 1.7.2、joblib 1.5.2；隔離環境 OpenCV contrib 4.14.0.94。
- 單元測試 **27/27 通過**，其中新增 9 項情境①測試。涵蓋剩餘配對／未知格、已知配對、單張揭露、第二張新牌號與未來蓋牌不洩漏到特徵、隱藏 layout／最後統計不進特徵、異常後停止、實拍時間代理 opt-in、人工 pause、整局切分和 CV、每局等權與模型訓練。
- 所有遠端資料聯集 **131 局、3,589 回合**，包含本機原 120 局和 sim-game 額外 11 局；全事件時間順序、格位、牌號、labels、回合與配對總計檢查未發現不一致。明細見 [FAST_DATA_AUDIT](FAST_DATA_AUDIT.md)。
- normal/fast 共 66 局、1,350 回合；train 53 局／1,125 回合，test 13 局／225 回合。時間＋盤面 Random Forest 的 test F1 0.816、時間模型 0.827、時間規則 0.840；沒有依 test 改選特徵或門檻。詳見 [FAST_MODEL_REPORT](FAST_MODEL_REPORT.md)。
- fast 場次 CLI 輸出 34 回合、29 筆 flag；normal 場次 CLI 輸出 16 回合、0 筆 flag，兩者無重建異常。這是介面煙霧測試，不能取代保留測試集評估。
- 新增 CLI 的 help、原兩個影像 CLI help 與 `git diff --check` 通過。模型、資料快照和預測檔都留在 git 忽略的本機輸出目錄。

尚待人工驗證：同一局實體影片的翻面起點、正反例標註、確認時間與真實停頓的偏移，以及「已知配對而翻得快」是否應提醒。沒有逐回合真值前，不能宣稱模型已判斷看清楚、記憶或幼兒認知策略。

## 2026-12-12 三情境統一評估

情境①③ 改用 `benchmark/splits.csv` 重新訓練，三個情境用同一支 `benchmark/evaluate.py` 評估。新增 `benchmark/train_detectors.py`、`evaluate.py --separate-scripted`；原 `train_fast_model.py`、`train_repeat_model.py` 沒有改動。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
python training/build_dataset.py data/sim -o training/output
python benchmark/make_datasets.py
python benchmark/rules.py predict
python benchmark/select_features.py --detector jumpy --name jumpy_svm --features lift_over_chance recent_skip_rate known_opportunities flip_spread repeat_same_pair first_known_no_partner slot_prev_flips_mean memory_load_mean n_cards
python benchmark/train_svm.py --data benchmark/datasets/jumpy_svm.csv --detector jumpy --model-out benchmark/models/jumpy_svm.joblib
python benchmark/train_detectors.py
python benchmark/evaluate.py benchmark/output/rule_predictions.csv benchmark/output/svm_predictions.csv benchmark/output/fast_predictions.csv benchmark/output/repeat_predictions.csv --separate-scripted
```

實際結果：

- Python 3.12.5、NumPy 2.4.6、scikit-learn 1.10.0。單元測試 **88/88 通過**，新增 8 項（`tests/test_train_detectors.py`：自造三種情境的局，檢查①③ 預測對得上每個視窗、停頓規則分得開、腳本局分組）。
- 對齊檢查：splits.csv 的 120 局，`fast_detector.load_session` 的回合編號與停頓秒數和 `round_summary.csv` 完全一致；`repeat_detector` 的視窗數和 `behavior_windows.csv` 完全一致。
- 測試集 583 個視窗。真人（SSDViggo、jyunnnn）視窗 F1：① 規則 0.854／模型 0.704；② `a_rule` 0.786／SVM 0.764；③ 規則 0.530／模型 0.842。完整表見 [benchmark/RESULTS.md](../benchmark/RESULTS.md) 的「三情境統一評估」。
- `train_fast_model.specs` 的 `LogisticRegression(C=...)` 在 scikit-learn 1.10 會發 FutureWarning，`train_detectors.py` 已過濾，不影響結果。

尚待：情境①的視窗門檻沒有對應的線上 `FastDetector` 介面；提示觸發要用哪個方法（建議 ① 規則、② SVM 或規則、③ 模型）需要和負責提示的組員確認。

## 2026-12-13 即時提示與實體版接語音

新增 `live_prompts.py`、`live_session.py`；`speech_link.py` 從 `sim_game/` 移到根目錄（模擬遊戲與實體版共用）。`hand_tracking.py` 改用 `LiveSession`（原本只有情境③ 的 `RepeatDetector`），新增 `--speech`、`--speech-url`，`--no-repeat-prompt` 改名 `--no-prompts`（舊名仍可用）。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
cd speech; .\.venv\Scripts\python.exe -m pytest -q; cd ..
python hand_tracking.py --help
python hand_tracking.py game.avi --auto-board --csv pts.csv --timeline timeline.csv -o out.mp4
```

實際結果：

- 根目錄單元測試 **104/104 通過**（新增 `tests/test_live_prompts.py` 9 項），speech 34/34 通過。
- 即時與離線一致：`data/sim` 121 局逐事件重播進 `LivePrompter`，2940 個視窗的情境① 平均停頓與 `all_windows.csv` 完全相同；情境② SVM 分數最大差 0.00015（CSV 四捨五入），標記全部一致；視窗數一致。
- 模擬遊戲實機：真的 Tk 視窗（程式排程點擊）連 `python -m mcd.server --asr mock`。快翻的局第 4、8 回合跳出情境①；略過已知配對牌的局跳出情境②，伺服器同時送來的情境④ 被共用冷卻擋下；邊玩邊送牌名的局伺服器沒有送情境④。三局 `timeline.csv` 都有 `prompt_*` 列、`speech.csv` 都有存。
- 實體版：用 `tests/make_fixture.py` 的牌面合成 9 回合翻牌影片（8 FPS），`hand_tracking.py --auto-board` 認出 8 格、18 次翻開，第 4、8 回合跳出情境①（相機確認間隔 0.62 秒 ≤ 1.0 秒），提示列寫進 `timeline.csv`。

尚待人工驗證：實體版用真相機、真人手和麥克風跑一局（含 `--speech`）；實體情境① 門檻用實拍資料重挑；真 Whisper 下的情境④。

## 2026-12-13 內建語音（不用另開語音伺服器）

`local_speech.py`：遊戲自己開麥克風、跑 Whisper，用 `speech/` 的 EventBus、SpeechModule 和 config.json 的模組；模擬遊戲勾「開麥克風聽牌名」、實體版 `--speech` 預設都用它，`--speech-url` 才改連伺服器。根目錄環境另裝 `faster-whisper==1.2.1`、`pypinyin`（已寫進 requirements.txt）。

```powershell
python -m unittest discover -s tests          # 108 個 OK（新增 tests/test_local_speech.py 4 個）
cd speech; .venv\Scripts\python -m pytest -q tests   # 34 passed
```

- Windows 中文 TTS（Hanhan）合成 7 句，餵進 LocalSpeech（不開麥克風，0.1 秒一段）：真 Whisper 辨識正確，「我看到大象」「我覺得是無尾熊」得到牌名；「車子」辨識正確但 config.json 沒有別名，比對不到「汽車」。
- 延遲：Whisper base 單句辨識在電腦閒時 1.2–1.5 秒（cpu_threads 全開 1.19 秒），電腦忙時 5–9 秒；再加上說完要安靜 0.7 秒才算一句。tiny 模型 0.7 秒但會亂辨識，不能用。
- 沒測：真的麥克風、真的小孩說話。

### 同義詞與加快辨識（同日）

- `speech/config.json`：12 種牌加上口語別名（車子、車車→汽車；巴士→公車；單車、鐵馬→腳踏車；柳丁→橘子；草莓→莓果；哈密瓜→香瓜；考拉→無尾熊……）。「橙子」和「車子」拼音相似度 0.88，被組員的 `test_no_cross_card_confusion` 擋下，沒收；「奇異」怕誤判也沒收。
- `cpu_threads`（新設定，0 = 核心數 − 2、至少 4）；`vad.end_silence_s` 0.7 → 0.5 秒。
- TTS 合成句子餵 LocalSpeech、安靜照真實時間送：說完到收到牌名 1.5–1.6 秒（第一句 2.1 秒暖機）；之前同條件估計 0.7 + 1.55 ≈ 2.3 秒。「車子」「這是一台車子」都比對成汽車。
- 抽樣句子沒有誤判：「不是」「天氣很好」「這次換我」「我覺得是橙色」「我很喜歡」都沒有牌名。
- `speech` pytest：34 passed（3 個別名句子加進 `test_judgement_table` 的 CASES）。根目錄 108 個 OK。

### 剛翻對不提示、語音列（同日）

- `live_prompts.py`：最新有效回合 `matched` 時不顯示提示（含情境④ 的 offer），記在 `suppressed`、不佔冷卻。新測試 `test_no_prompt_right_after_a_match`：第 4 回合翻對時情境① 判斷成立但不顯示，第 5 回合才提示。
- `sim_game/app.py` 語音列：音量條、狀態、聽到的句子。真 Tk 視窗 + 真 Whisper，把 TTS「這是一台車子」照真實速度餵進 LocalSpeech：狀態依序「收音中 → 正在聽… → 辨識中… → 收音中」，顯示「聽到：「這是一台車子」 → 汽車」。

### 語音時間改用開始說話的時間（同日）

- `speech/mcd/speech/vad.py` 新增 `push_timed`（回報句子起點樣本）；`SpeechModule.segment` 換算成匯流排時間，`handle_text(t=...)`；`local_speech.py` 在收到聲音的當下記時間。
- `speech/mcd/modules/say_check.py`：牌名比對開始說話時翻著的那張；下一張翻開後，上一張再等 `late_s`（4 秒）才結案。組員原本的測試 `test_say_check_next_flip_closes_previous_card` 依新行為改寫（上一張的 no_answer 改在 4 秒後才記），新增 2 項。
- 重播（LocalSpeech、模擬 Whisper 1.2 秒、聲音照真實時間送）：翻汽車 → 說「這是車子」→ 0.8 秒後翻公車 → 說「公車」。修前：汽車 no_answer、公車 wrong（聽成汽車）再 correct；修後：汽車 correct、公車 correct。說完 3 秒才翻的情況兩者都 correct。
- 提示框拿掉「（情境…）」，情境名稱只記在 timeline.csv 的 event 欄。

### 提示順序改成 ③ → ① → ④ → ②，④ 改在即時提示裡判斷（同日）

- `live_prompts.py`：`PRIORITY = (repeat, fast, no_strategy, jumpy)`；`speech=True` 時用 `speech/mcd/no_strategy.py` 的 NoStrategyTracker 判斷 ④（`said()` 餵聽到牌名的時間）；回合完成後等 3 秒或到下一回合第一張翻開再決定。沒開語音時 ④ 停用。
- 以前 ② 在回合完成當下就提示，④ 晚約 1.5 秒才從語音模組送到，被冷卻擋下，所以排序改了也沒用。
- 真 Tk 視窗重玩「不唸、不指、知道配對也不翻」10 回合（內建語音、mock 辨識）：修前畫面跳 ②（第 4 回合）、③（第 8 回合）；修後跳 ④（第 4 回合）、③（第 8 回合，③ 排在 ④ 前）。
- 新測試 3 個（②④ 同回合成立時跳 ④、每張都唸就不成立、優先順序）；`test_missing_model_disables_scenario`、LiveSession 測試依新行為更新。根目錄 113 個 OK；speech 36 passed。

### 照順序翻不算情境② 亂翻（同日）

- 使用者實玩：由左往右翻（12 → 蓋回 → 23 → 蓋回 → 34…），② 的提示一直出現。原因：SVM 的特徵幾乎只看「有沒有用到記憶」（係數最大的是 slot_prev_flips_mean 2.15、memory_load_mean 2.3、n_cards −2.76；空間跳動 flip_spread 只有 −0.11），訓練資料裡沒有人照順序翻。
- 重播（LivePrompter，只開 ②）：2×4 照順序、不用記憶 37/37 個視窗標 ②；4×4 31/37；全部 48 張 5/37。第二張改翻看過的配對牌時幾乎不標。
- `live_prompts.order_ratio` + `ORDERLY_MIN = 0.85`：照順序就不提示 ②（判斷仍記錄，reason 註明）。加了之後上面三種分別 3/37、0/37、0/37。
- 對既有資料的影響（training/output 的視窗 × benchmark 的 SVM 預測）：標成 ② 且答案是 ② 的 717 個視窗只有 1 個照順序；答案是 normal 卻被標 ② 的 131 個有 1 個照順序。對現有評估幾乎沒影響，所以只加在即時提示，benchmark 的數字不變。
- 新測試 2 個（order_ratio、由左往右不算亂翻）。根目錄 115 個 OK。

### 多個情境成立時輪流提示（同日）

- `live_prompts._fire`：排第一的正是上一次提示的情境、且還有別的成立時，改提示第二個。新測試 `test_rotates_when_top_scenario_was_just_shown`。

### 讓四個情境的提示都有機會出現（同日，使用者睡前交代自己跑）

問題：實玩時幾乎只看到 ②。重播 benchmark 的真人局（SSDViggo、jyunnnn；④ 關，因為錄的資料沒有語音），統計每類局實際跳出的提示：

- ② 的 SVM 在真人資料各類視窗的觸發率：jumpy 85%、repeat 76%（test 89%）、fast 54%（test 45%）、normal 28%（test 33%）。它抓的是「沒用到記憶」，幾乎所有不理想的玩法都會成立。
- 先前加的「輪流」反而讓 ② 在 repeat 局裡和 ③ 交替出現。
- 試過提高 ② 的門檻（+0.25～+1.5）、要求略過已知配對牌 ≥ 1／≥ 2：各類觸發率幾乎不變，或連 jumpy 局一起砍掉（「略過 ≥1 且重翻 ≤1」jumpy 只剩 10%）。

改法：
1. `live_prompts._fire`：同一回合有別的情境成立時拿掉 ②（② 只在只有它成立時提示）。
2. 情境④ 的「指認」排除伸手翻牌：停在一張牌上、`reach_s`＝2 秒內就翻開那張的不算（`speech/mcd/no_strategy.py` 的 `reaching()`、`build_dataset.build_windows` 的 `pointing` 欄同規則；回合層的 `point_count`、`pointed_second_before_flip` 不變）。即時判斷在下一回合第一張翻開時先 `note_flip()` 再收視窗，剛剛停在那張牌上才會被排除。`finger_pointing` 事件的 payload 多帶 `slot_id`。

真實程式重播（LivePrompter，冷卻 4、剛翻對不提示、輪流），真人 **test** 局，每類局跳出的提示：

| 局 | 修前 | 修後 |
|---|---|---|
| fast | ① 12、② 7、③ 5（對題 50%） | ① 14、② 5、③ 5（58%） |
| jumpy | ① 11、② 22、③ 3（61%） | ① 16、② 17、③ 3（47%） |
| repeat | ③ 25、② 21、① 9（45%） | ③ 39、② 6、① 10（71%） |
| normal | ② 5、① 5（每 10 回合 0.95 次） | 同左 |
| 合計 | ② 55／125（44%） | ② 33／125（26%）；① 45、③ 47 |

train 局方向相同（③ 對題 43% → 57%、① 59% → 71%、② 59% → 42%）。代價：jumpy 局裡演員也翻得快，① 排在 ② 前面，② 對題下降。

④：模擬「每張牌點之前滑鼠先停 0.5 秒、不唸、知道配對也不翻」10 回合：修前 ④ 一次都不成立（每個視窗都算到 1 次指認），畫面跳 ②（第 4 回合）、③（第 8 回合）；修後 ④ 每個視窗都成立，畫面跳 ④（第 4 回合）、③（第 8 回合）。

新測試：`test_jumpy_only_when_alone`、`test_hover_before_click_is_not_pointing`、speech 的 `test_pointing_at_the_card_about_to_be_flipped_is_reaching_not_pointing`；`test_rotates_when_top_scenario_was_just_shown` 改用 ③①、`test_spoken_names_per_round_and_window` 改成指別張（算）和指要翻的那張（不算）兩種。根目錄 118 個 OK；speech 37 passed。

沒做：training/output、benchmark/output 沒重產（`pointing` 欄只給 ④ 用，①②③ 的模型和 benchmark 數字不受影響）；沒用真麥克風、真相機驗證。

### 提示頻率與時機調整（模擬孩子試玩）

新增 `tools/playtest_prompts.py`：8 種孩子（會記有唸、會記不出聲、翻很快、亂翻、亂翻不出聲、一直翻同一張、不唸不指不記、一般小孩），每種 20 局，用真的 `MemoryGame` + `LivePrompter`（開語音，牌名說完約 2–3.5 秒才送到），分「不理提示」和「聽了會改」。

發現：四句都會出現、會記的孩子幾乎沒有提示、翻對後不會提示；但孩子不理提示時每 19 秒一次（16 張一局最多 14 次），翻很快的孩子在 16 張上每 8 秒一次（上一句剛消失就來下一句）。

改法（`live_prompts._fire`）：
- 兩次提示至少隔 15 秒（`MIN_GAP_S`）。
- 同一句說過 1 次要隔 8 有效回合、2 次以上隔 12 回合（`SAME_BACKOFF_ROUNDS`）。
- 第 3 次提示之後共用冷卻 6 回合、第 4 次之後 8 回合（`GROW_ROUNDS`）。
- ② 只讓給 ③①；和 ④ 一起成立時照常輪流（兩個都是「沒用策略」，一句教唸／指、一句教照順序翻）。

```powershell
.\.venv\Scripts\python.exe tools/playtest_prompts.py random8,random16
.\.venv\Scripts\python.exe tools/playtest_prompts.py all
```

16 張、孩子不理提示：亂翻 13.7 → 6.4 次／局，亂翻不出聲 13.8 → 8.1，不唸不指 13.7 → 8.1，一直翻同一張 3.4 → 2.2，翻很快 2.4 → 1.3（間隔中位 8 → 16 秒）；會記有唸 0、會記不出聲 0.1、一般小孩 0.9（不變）。聽了會改的孩子每局 1.4–1.6 次。提示在回合完成後約 3 秒出現。48 張盤面上亂翻要到第 20 回合左右才判得出來。

一直翻同一張的局也有 ②：多半是 ③ 的終盤防呆（沒有沒看過的牌）擋下（21 次 ② 裡 13 次），屬原作者設計，保留。

真的遊戲視窗（`app.App`，內建語音開著、MockTranscriber 不開麥克風，機器人每張先停 0.5 秒再點、不唸、不記、照順序翻，8 張）：第 4 回合（19.0 秒）跳 ④、第 8 回合（35.2 秒）跳 ②，17 回合 65.7 秒內沒有其他提示，語音無錯誤。截圖失敗（螢幕鎖定，`ImageGrab` screen grab failed）。

真人 benchmark 局重播（無語音）test：提示對題 ① 64%、② 53%、③ 64%，normal 局每 10 回合 0.67 次（前一版 0.95）；train：① 67%、② 42%、③ 60%，normal 0.57。

測試：`test_backoff_and_min_gap`、`test_jumpy_yields_to_repeat_and_fast_but_rotates_with_no_strategy`（取代 `test_jumpy_only_when_alone`）；`test_fast_prompt_and_shared_cooldown`、`test_tap_feeds_prompts_and_speech` 改成同一句不會 4 回合後又出現。根目錄 119 個 OK，speech 37 passed。

新增 [INTEGRATED_GAME](INTEGRATED_GAME.md) 整合版說明。
