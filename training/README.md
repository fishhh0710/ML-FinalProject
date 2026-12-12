# 訓練資料的輸入與輸出

原始事件只保留在 `timeline.csv`，由 `build_dataset.py` 轉成三份資料表。各情境的訓練單位不同：
- **情境①（翻牌太快）**：看單一回合的停頓。
- **情境②（亂翻）**：看連續好幾個回合，有沒有利用已看過的配對牌。
- **情境③（一直翻同一張／同一區）**：看連續好幾個回合，翻的格位是不是一直重複、集中。

```powershell
python training/build_dataset.py data/sim -o training/output
```

程式會往下找所有含 `timeline.csv` 的資料夾，一個資料夾 = 一局。模擬遊戲和實拍用同一套轉換：

| 檔案 | 模擬情境 | 實拍 |
|---|---|---|
| `timeline.csv` | 自動產生 | `hand_tracking.py --timeline` 的輸出 |
| `labels.csv`（`round_id,label`） | 自動產生，整局都是選的情境 | 可選，人工標 |
| `meta.json`（player、rows、cols、source） | 自動產生 | 可選，沒有就當 2×4 |
| `round_annotations.csv` | 不需要 | 可選，人工從影片標：`round_id,second_flip_start_s,first_face_visible_s,pause_label` |

## 1. `flip_events.csv`：一列 = 一次翻牌觀測

保留原始欄位，只多加識別碼和時間來源。

| 欄位 | 說明 |
|---|---|
| `session_id`、`event_id` | 哪一局、這一局的第幾筆事件（對應 timeline.csv 行號） |
| `frame`、`time_s` | 原始欄位；`time_s` 是確認時間 |
| `first_observed_s` | 牌面第一次看得到的時間。模擬 = 點擊時間；實拍要等相機程式輸出，目前空白 |
| `confirmed_s` | 程式確認事件的時間（同 `time_s`，實拍要連續 3 幀才確認） |
| `event`、`slot_id`、`card_id`、`evidence` | 原始欄位：`flip_up` / `flip_down` / `front_seen` |

## 2. `round_summary.csv`：一列 = 一個回合

**回合本身**

| 欄位 | 說明 |
|---|---|
| `session_id`、`player`、`board_rows`、`board_cols`、`round_id` | 識別欄，不是特徵 |
| `first_event_id`、`second_event_id` | 兩次有效翻開對應的 flip_events |
| `first_slot_id`、`second_slot_id`、`first_card_id`、`second_card_id` | 實際翻牌順序 |
| `matched` | 0/1 |
| `round_valid`、`invalid_reason` | 有 `front_seen`、上一回合沒蓋好又翻（`extra_flip_before_cover`）、缺牌號時標無效。模擬遊戲照規則走，通常都有效 |

**情境①：停頓**

`pause_s = second_flip_start_s − first_face_visible_s`，也就是第一張看得到之後，過多久才開始翻第二張。只比同一回合的兩張牌，不混進蓋牌、整理桌面的時間。

| 欄位 | 說明 |
|---|---|
| `first_face_visible_s` | 第一張正面第一次清楚可見 |
| `second_flip_start_s` | 開始翻第二張。模擬 = 點擊時間；實拍第一版靠人工標 |
| `pause_s` | 上面兩者相減；缺任一個就空白 |
| `pause_source` | `sim_click`（模擬）、`manual`（人工標）或空白 |
| `first_confirmed_s`、`second_confirmed_s`、`confirmed_gap_s` | 程式確認時間和兩者差。包含手的移動和辨識延遲，只能當參考，不等於停頓 |
| `second_look_s` | 第二張翻開到開始蓋回（失配時才有） |
| `pause_label` | `fast` / `normal` / `uncertain`。模擬時由「翻牌太快」「正常玩」情境自動給；實拍時手遮住、起點看不清、漏讀標 `uncertain`，不當正常樣本 |

**情境②：已揭露的資訊有沒有被利用**

每回合翻開第一張後、翻第二張前，先看它的配對牌這局有沒有出現過、現在還能不能翻，再看玩家選了哪一格。

| 欄位 | 說明 |
|---|---|
| `first_is_new`、`second_is_new` | 這張是不是這局第一次翻開 |
| `known_partner_slot_before_second` | 選第二張前，已揭露、還沒配對的正確格位；沒看過就空白 |
| `used_known_partner` | 有已知配對牌時，是否選中該格（0/1）。沒有機會時空白，合理的探索不算失誤 |
| `repeated_known_miss` | 第二張是否選了以前看過、而且已知和第一張不同的牌（0/1） |

**情境③：一直翻同一張／同一區**

| 欄位 | 說明 |
|---|---|
| `first_slot_prev_flips`、`second_slot_prev_flips` | 這一格在這局之前已經被翻開過幾次 |
| `repeats_prev_round` | 這回合翻的格位，有幾格跟上一回合相同（0/1/2） |

情境②看的是「知道配對牌在哪卻不翻」；情境③看的是「不管記不記得，一直卡在同一張或同一區」。

**其他**

| 欄位 | 說明 |
|---|---|
| `point_count`、`point_dwell_s` | 這回合（上一回合結束後到這回合結束）手指停留的次數和總秒數 |
| `pointed_second_before_flip` | 翻第二張前 1 秒內有沒有指著那格 |
| `spoken_names` | 情境④：這回合第一張翻開到下一回合第一張翻開之間，唸出牌名的次數（`speech.csv` 的 `speech.label`，否定句也算有唸）。這局沒有 `speech.csv` 時空白，不是 0 |
| `pairs_before`、`unseen_before` | 這回合開始前已配對幾組、還有幾張沒翻過 |
| `scenario`、`label_source` | 情境標註（`normal` / `fast` / `jumpy` / `repeat` / `no_strategy`）與來源（`sim_scenario` / `manual`） |

## 3. `behavior_windows.csv`：一列 = 連續 4 個有效回合

用來訓練或評估情境②和③。視窗每次往後滑一回合，彼此會重疊。

| 欄位 | 說明 |
|---|---|
| `session_id`、`player`、`window_id`、`start_round_id`、`end_round_id`、`n_rounds` | 識別欄 |
| `known_opportunities` | 視窗內有已知配對機會的回合數 |
| `used_known`、`skipped_known` | 有機會時選中／略過配對牌的次數 |
| `repeated_known_misses` | 重翻已知不合的牌的次數 |
| `new_card_flips` | 翻開新牌的張數（探索） |
| `matches` | 配對成功次數 |
| `rule_flag` | 情境②的規則基準：已知機會少於 3 → `insufficient`（資料不足）；略過 ≥ 2 且重翻 ≥ 1 → `suspected`（疑似沒利用已揭露資訊，交人工回看）；其餘 `normal` |
| `distinct_slots` | 情境③：視窗內翻過幾個不同格位（4 回合最多 8 格） |
| `max_slot_repeat` | 情境③：視窗內同一格最多被翻幾次 |
| `flip_spread` | 情境③：翻過的格位散多開，0–1。算法是 8 次翻牌兩兩格子距離（切比雪夫）的平均 ÷ 盤面最大距離；0 = 全翻同一格，越小越集中 |
| `unseen_available` | 情境③：視窗結束時還有幾張沒翻過的牌。0 代表已經沒別處可找，重複翻是不得不的，訓練時要排除或另外處理 |
| `speech_logged` | 情境④：這局有沒有語音紀錄（0/1） |
| `spoken_names` | 情境④：視窗第一張翻開到下一回合第一張翻開之間唸出牌名的次數；沒有語音紀錄時空白 |
| `pointing` | 情境④：同一段時間內指認（`point_start`）的次數；指著的那張在 2 秒內就被翻開的不算（伸手翻牌，`REACH_S`，同 speech/config.json 的 `reach_s`）。回合層的 `point_count` 等欄位不變 |
| `window_label` | 視窗內回合的情境標註；不一致時為 `mixed` |
| `label_source` | 標註來源 |

視窗大小和規則門檻可以調：`--window 4 --min-opportunities 3 --min-skips 2 --min-repeats 1`。

情境④的判斷規則在 `speech/mcd/no_strategy.py`：同一個視窗裡 `spoken_names`、`pointing`、`used_known` 都是 0，且 `known_opportunities` ≥ 1 就標記。它和這裡的視窗欄位用同樣的時間範圍與定義，`python speech/mcd/no_strategy.py <一局的資料夾>` 可離線重播一局。

## 訓練與評估

- **先跑規則基準**：情境①用 `pause_s` 門檻（第一版試 0.6 秒，沒有教育或臨床意義），情境②用 `rule_flag`。情境③的規則由負責的組員訂門檻，再拿 `max_slot_repeat`、`distinct_slots`、`flip_spread` 套用。模型要贏過規則才值得用。如果最後的定義完全取決於一個秒數門檻，直接用規則就好。
- **依玩家切訓練／測試集**：同一位玩家的回合和重疊視窗都放在同一邊，不要隨機切列。
- **每個標籤分開報** precision、recall、F1。

## 限制

- 模擬時標籤是演的人自己選的，資料適合用來驗證流程、校準門檻，不能代表真實兒童。
- 滑鼠點擊沒有伸手、翻面的時間，所以模擬的 `pause_s` 會比實體版短。
- `used_known_partner` 只能說明「已揭露的資訊可以用卻沒用」，不能證明玩家當時記得什麼。

## Case 1 規則與模型實驗

```powershell
python -m pip install -r training/requirements-case1.txt
python training/run_case1.py --seed 113062213
```

沿用 `build_dataset.py` 重建全部三份資料表，只取 `fast`／`normal` 的有效回合，包含 scripted bot。唯一特徵是 `pause_s`，標籤不依秒數改寫。以回合隨機分層切成約 60% train、20% validation、20% test，不依玩家分組；StandardScaler 與 Logistic Regression 只使用 train 擬合，規則門檻只由 validation 的 fast F1 決定，test 留到最後評分。門檻搜尋 0.05–1.50 秒、步長 0.01 秒；同分優先 precision，再選較短門檻。

輸出明細位於 `training/output/case1/`（留在本機），短報告與圖會更新至 [CASE1_REPORT](../docs/CASE1_REPORT.md)。`metrics.json` 保存 seed、資料和程式 SHA256、套件版本及分數；`splits.csv` 保存實際切分，`model.json` 保存標準化參數及模型係數。資料不變時，用相同程式、套件與 seed 可重現實驗。可用 `--data`、`--out`、`--report` 指定其他路徑。

## 情境①時間＋盤面狀態模型

新版獨立於上述舊實驗。每回合完成第二次翻牌時，用時間與當時已知盤面狀態預測 fast；剩餘未配對對數、未看過張數、已揭露牌的位置與已知配對機會都能從事件重建。完整盤點見 [FAST_DATA_AUDIT](../docs/FAST_DATA_AUDIT.md)，模型與實際結果見 [FAST_MODEL_REPORT](../docs/FAST_MODEL_REPORT.md)。

```powershell
python -m pip install -r training/requirements-fast.txt
git fetch origin --prune
python training/train_fast_model.py --include-remote-data
python fast_detector.py training/output/fast/input_data/sim/fast/bill_20261205-235808 --out training/output/fast/predictions.csv
```

`--include-remote-data` 會將本機 `data/` 與各遠端分支 `data/` 的聯集複製到本機輸出資料夾；不修改原始資料，也不合併其他分支的程式。同路徑內容衝突會報錯。可只盤點：`python training/audit_fast_data.py --include-remote-data --report docs/FAST_DATA_AUDIT.md`。自備資料使用 `--data PATH`，不帶 `--include-remote-data`。輸出資料夾若含舊場次則須另選 `--out`，避免混入已刪除資料。

normal/fast 的有效回合用於訓練，其餘情境保留為觸發率分析，不擅自改成正常標籤。主評估按整局切分，訓練內以整局隔離的 5 折選模與門檻。另比較時間規則、時間模型、盤面模型與時間＋盤面模型，scripted bot 分開報分。

模型與所有輸出位於 `training/output/fast/`，由 git 忽略。根目錄 `fast_detector.py` 同時提供 CSV CLI 及 `FastDetector` 增量接口。相機確認間隔不等於看牌停頓，因此沒有人工起點時預設不評分；`--allow-confirmed-proxy` 可明示允許探索性測試。沒有修改相機 CLI、牌面辨識或原事件格式。
