# 資料格式

目前沒有額外的 schema 版本欄或場次 ID。以下契約對應交接版原始碼。

## 共用座標與時間

- 像素原點在影像左上角，x 向右，y 向下。使用輸入原影格座標，與預覽縮放無關。影格尺寸順序為 `[width, height]`。
- `frame` 從 0 開始，是**已處理影格序號**。即時取圖可能跳過舊影格。影片模式以影格序號和 FPS 估算相對時間，缺失或無效 FPS 使用 30。未使用影片 PTS。
- `time_s` 以秒表示、三位小數。即時模式在開局校正完成後開始計時，來源是處理迴圈的單調時鐘。事件時間為確認或記錄時間。
- `slot_id` 是固定桌面格位。自動模式依排、由左到右編為 `S01–S08`。手動模式以點選次序為準。 `card_id` 是實體牌識別碼。同水果的兩張牌有不同 ID。

## 輸入

| 類型 | 格式或條件 |
|---|---|
| 相機或影片 | OpenCV 可讀 BGR 影格。自動定位的輸入首幀或開局預覽需看見兩排白背。 |
| 校正 JSON | 根物件有 `frame_size_px` 和 `slots`。每格含 `slot_id`、順時針 TL/TR/BR/BL 的 `corners_px`、`white_level` 和 `contrast`。亮度以 0–255 灰階衡量，對比是內部亮度中位數減外環第 25 百分位。 |
| 手部模型 | MediaPipe Hand Landmarker `.task`，放置位置見 [SETUP](SETUP.md)。 |

正面 Tag 對照隨程式的 `CARDS` 固定。

| 水果 | 牌 ID 與標記 |
|---|---|
| 香蕉 | `banana_1` (12, 13)，`banana_2` (14, 15) |
| 葡萄 | `grape_1` (4, 5)，`grape_2` (6, 7) |
| 檸檬 | `lemon_1` (0, 1)，`lemon_2` (2, 3) |
| 西瓜 | `watermelon_1` (8, 9)，`watermelon_2` (10, 11) |

## 輸出

**點位 CSV（`--csv`）**：每個偵測到的手一列；無手影格不產生資料列。未指定時，相機為 `pointing.csv`，影片為同目錄 `<stem>_hands.csv`。

- 基本欄：`frame,time_s,hand_idx,handedness,score`。 `hand_idx` 是當幀 MediaPipe 回傳順序，`score` 是 handedness 分數。
- 21 組關鍵點：`x0,y0,z0` 至 `x20,y20,z20`。x/y 為整數像素，z 為 MediaPipe 原始模型相對深度值。
- 指尖：`point_x_px,point_y_px,card_id,fruit,card_pose_source,point_status`。 `point_status` 可為 `matched`、`no_card`、`ambiguous`、`outside_frame`。牌面資訊可空白。
- 啟用格位才附加 `slot_id,slot_observation,slot_last_seen_card_id`。 `slot_observation` 為當幀 `up`、`down` 或 `unknown`。上次看到的牌號可能是歷史資訊，首次翻開前可空白。

**翻牌 CSV（`--flips`）**：只在 `--board` 或 `--auto-board` 產生，預設 `<點位檔名>_flips.csv`（去除 .csv 再加後綴）。欄名依序為 `frame,time_s,event,slot_id,card_id,evidence`。

| event | 代表 |
|---|---|
| `flip_up` | 已確認的白背格，轉成已確認的正面。 |
| `flip_down` | 確認從正面轉回白背，牌號沿用上次看到的牌。 |
| `front_seen` | 未從穩定 `down` 狀態轉入的已確認正面，例如開局已朝上或未經蓋回就換了牌。 |

翻開的 `evidence` 為 `both_tags` 或 `single_tag`，蓋回為 `white_back`。

**時間軸 CSV（`--timeline`）**：需要格位模式，預設 `<點位前綴>_timeline.csv`。欄位依序為 `frame,time_s,event,slot_id,card_id,hand_track_id,handedness,point_started_s,point_last_seen_s,duration_s,evidence`。翻牌事件與上表相同，手部欄留空。停留事件為 `point_start` 和 `point_end`，以場次內 `hand_track_id` 關聯。`point_started_s` 是第一次觀測到同格，`point_last_seen_s` 是最後一次，`duration_s` 是兩者差值。停留證據包括 `dwell_threshold`、`hand_lost`、`slot_lost`、`slot_changed`、`session_end`，牌號可空白。即時提示事件為 `prompt_fast`、`prompt_jumpy`、`prompt_repeat`、`prompt_no_strategy`，格位與牌號空白，`evidence` 為 `score=<分數>;<原因>`（見 [LIVE_PROMPTS](LIVE_PROMPTS.md)）；離線轉換會忽略這些列。`--speech` 時語音事件另存 `speech.csv`，格式同下方模擬遊戲的 `speech.csv`。

**Tag 偵測 JSON**：`CardLocator.locate()` 及靜態圖 CLI 輸出 `tag_family`、`frame_size_px`、`detected_marker_ids`、`duplicate_marker_ids`、`tags`、`cards`。每個 `tag` 有 `tag_id,corners_px`，角點按解碼方向排列。每個 `card` 有 `card_id,fruit,marker_ids,visible_marker_ids,pose_source,center_px,corners_px,angle_deg`。牌的四角順序來自參考牌面 TL、TR、BR、BL。角度是投影上緣方向，單位度。

**標註影片**：`--output`／`-o` 可設定輸出路徑，影片輸入預設 `<stem>_hands.mp4`，相機需明示。`mp4v` 編碼，以影格寫入，不含音訊或右側回合/除錯面板。

## 語音模組匯出（`speech/`）

語音 demo 只在使用者按網頁的下載按鈕（或開 `/api/export.csv`、`/api/export.json`）時才產生，不會自動寫檔，也不是 `timeline.csv` 的格式。`.gitignore` 預設會擋 `*.csv`。

- `strategies.csv`：欄位 `t,module,strategy,confidence,evidence`。`t` 是語音伺服器啟動或按「開始／重設」後的秒數，**與 `time_s` 不同源**，合併兩邊要先離線對時。
- `session.json`：完整事件陣列，每筆 `{t, module, type, payload}`。`speech.label` 的 payload 有 `label`（例如 `大象`、`非斑馬`）、`card_id`（牌種類，如 `elephant`，**沒有** `_1`、`_2` 尾碼）、`negated`、`question`、`rhetorical`、`heard`、`score`、`text`。
- 模擬遊戲接語音時用 HTTP：`POST /api/reset`（body 成為 `game.start` 的 payload）、`POST /api/event`（`{module,type,payload}`）、`GET /api/events?since=N`（回傳 `epoch`、`next`、`events`；`epoch` 變了代表伺服器被重設）。情境④模組每個視窗送 `scenario.window`（`detector,window_id,end_round,start_t,end_t,spoken,pointing,opportunities,used,score,flag,reason`），標記時送 `prompt`（`text,scenario,reason`）。
- `say_check.csv`（`/api/export_say.csv`）：網頁 demo 的唸牌測驗結果，欄位 `t,flip_t,expected_card_id,result,heard_card_id,heard_name,heard_text,latency_s`。`result` 為 `correct`、`wrong`、`unrecognized`、`no_answer`；`t` 與 `flip_t` 同樣是語音伺服器時間，`t` 是辨識完成時間。`session.json` 內是 `say.check` 事件。只有網頁 demo 的 `game.flip` 會觸發，實體牌的 `timeline.csv` 尚未接上。

## 模擬遊戲與訓練資料表

**模擬情境紀錄**：`sim_game/app.py` 的「模擬情境」模式，每局存成 `data/sim/<情境>/<玩家>_<日期-時間>/`。情境資料夾為 `normal`、`fast`、`jumpy`、`repeat`、`no_strategy`（情境④，要接語音）。

| 檔案 | 內容 |
|---|---|
| `timeline.csv` | 欄位與上方時間軸 CSV 相同。`frame` 由 `time_s × 30` 換算，翻開的 `evidence` 一律 `both_tags`；滑鼠停在牌上 ≥ 0.4 秒記為 `point_start`／`point_end`，`hand_track_id` 固定 1 |
| `labels.csv` | `round_id,label`，模擬時整局都是選定的情境 |
| `meta.json` | `player`、`scenario`、`deck`、`seed`、`rows`、`cols`、`layout`（格位 → 牌號）、`turns`、`pairs_found`、`finished`、`duration_s`、`created`、`source`、`speech_logged` |
| `speech.csv` | 有接語音才有。欄位 `time_s,server_t,module,type,label,card_id,text,payload`：語音伺服器回傳的事件（`speech.transcript`、`speech.label`、`strategy`、`say.check`、`scenario.window`、`prompt`），不含遊戲自己送出的翻牌與指認。`time_s` 已換算成和 `timeline.csv` 同一個時間軸（開局重設伺服器時對齊，誤差約一次本機 HTTP 往返）；`server_t` 是語音伺服器原本的時間；`payload` 是完整 JSON。沒有這個檔代表沒錄語音，不能當成沒說話 |

格位同樣由上到下、由左到右編為 `S01` 起。模擬牌組除了上表四種水果，還有動物、交通工具等，牌號格式相同（例如 `koala_1`）。

**訓練資料表**：`training/build_dataset.py` 把任一個含 `timeline.csv` 的資料夾（模擬或實拍）轉成三份表，欄位定義見 [training/README.md](../training/README.md)。

| 檔案 | 一列 |
|---|---|
| `flip_events.csv` | 一次翻牌觀測，保留原始欄位，加 `session_id`、`event_id`、`first_observed_s`、`confirmed_s` |
| `round_summary.csv` | 一個回合，含情境①停頓、情境②已揭露資訊、情境③重複翻格、情境④唸牌次數的欄位 |
| `behavior_windows.csv` | 連續 4 個有效回合，含情境②③的視窗統計與情境④的唸牌、指認次數 |

實拍資料可在同一資料夾加 `round_annotations.csv`（`round_id,second_flip_start_s,first_face_visible_s,pause_label`）提供人工標註的翻面起點。

## 比較基準

`benchmark/` 讓規則與模型用同一份切分、同一種預測格式比較，欄位與計分方式見 [benchmark/README.md](../benchmark/README.md)。

| 檔案 | 一列 | 欄位 |
|---|---|---|
| `benchmark/splits.csv`（進 repo） | 一局 | `session_id,player,population,source,scenario,deck,board,est_windows,split,fold`；`population` 預設全為 `human`，`split` 為 `train`／`test`，`fold` 為訓練局的 `0`–`4`、測試局空白 |
| `benchmark/datasets/{fast,jumpy,repeat}.csv`（不進 repo） | 一個 4 回合視窗 | 識別欄、`split`、`fold`、`y`（該異常情境 = 1，normal = 0）、`sample_weight`（每局份量相同，同 split 平均 1）與視窗特徵 |
| `benchmark/datasets/all_windows.csv`（不進 repo） | 一個 4 回合視窗（所有情境） | 同上，`y`、`sample_weight` 空白 |
| `benchmark/datasets/<name>.csv`、`<name>_all.csv`（`select_features.py`，不進 repo） | 一個 4 回合視窗 | `session_id,player,window_id,scenario,split,fold`、（僅前者）`y,sample_weight`，加上選的特徵，缺值已補固定值 |
| 預測檔（規則或模型產生） | 一個偵測器對一個視窗的判斷 | `detector,method,session_id,window_id,score,flag`；`detector` 為 `fast`／`jumpy`／`repeat`，`flag` 為 `1`／`0`／空白（資料不足） |
| `benchmark/rules_config.json`（進 repo） | — | 規則參數：`jumpy.variants.<變體>` 為 `min_opportunities, min_skip_rate, min_skipped, min_misses, recency, min_distinct`，`jumpy.tuning` 記錄選門檻的交叉驗證成績 |
| `rule_predictions.csv`（`rules.py predict`，不進 repo） | 一個規則變體對一個視窗的判斷 | 預測檔欄位，另加 `reason`（中文判斷理由） |
| `metrics.csv`、`cross_trigger.csv`、`errors.csv` | 評估輸出（不進 repo） | 視窗與整局層的 precision／recall／F1／AP、各標籤觸發率、判錯清單 |

## Case 1 實驗輸出

`training/run_case1.py` 沿用上述資料表，不變更原始事件格式。預設輸出到 `training/output/case1/`：

- `dataset/`：由既有 `build_dataset.py` 重建的三份完整資料表。
- `splits.csv`：`session_id,round_id,player,source,pause_s,label,split`，一列為 Case 1 有效回合；`label` 為 `normal` 或 `fast`，`split` 為 `train`、`validation` 或 `test`。
- `test_predictions.csv`：上述回合識別與資料欄，加 `baseline_prediction,model_prediction,model_probability_fast`；一列為一個 test 回合，機率代表 fast。
- `baseline_candidates.csv`：`threshold_s,f1_fast,precision_fast`，僅記錄 validation 的各候選規則結果。
- `metrics.json`：seed、來源與類別數量、切分數量、輸入與程式 SHA256、版本、門檻，以及 validation／test 的 Accuracy、fast Precision／Recall／F1 與各類別明細。混淆矩陣列為真值、欄為預測，順序均為 `[normal, fast]`。
- `model.json`：輸入欄、標準化 mean／scale、Logistic Regression coefficient／intercept、機率門檻及計算公式。

玩家和場次欄只供追溯，不輸入模型。預設 seed 為 `113062213`，以回合隨機分層切分約 60%／20%／20%。實驗產物留在本機；方法和分數摘要見 [CASE1_REPORT](CASE1_REPORT.md)。

## 情境①時間＋盤面狀態模型輸出

此版本由 `training/train_fast_model.py` 產生，與上方舊 Case 1 分開保存。原始事件與上述三份 `build_dataset.py` 表格不變。預設輸出在 `training/output/fast/`，模型及執行產物留在本機。

| 檔案 | 一列／內容 |
|---|---|
| `input_data/` | 本機與選定遠端分支資料的去重快照；不修改原始 `data/` |
| `source_manifest.json`、`audit.json` | 每檔來源、Git ref commit、SHA256，以及全場次欄位／事件／回合品質盤點 |
| `session_inventory.csv` | 一局：`session_id,player,source,scenario,board,events,rounds,known_partner_rounds,seen_second_rounds,issues,timeline_sha256` |
| `round_features.csv` | 一個成功重建的兩翻回合，包含下方 17 個特徵及回合追溯欄 |
| `splits.csv` | normal/fast 回合，加 `split`（train/test）及 `fold`（僅 train 為 0–4） |
| `oof_predictions.csv` | 訓練折外預測：`variant,session_id,round_id,label,score,threshold` |
| `test_predictions.csv` | 測試回合及各方法的 `<variant>_score,<variant>_flag`，另有 `time_rule_flag` |
| `cross_predictions.csv` | jumpy/repeat 回合，加完整模型的 `score,flag`；無速度真值，不計準確率 |
| `metrics.json`、`cv_candidates.json` | 選模、門檻、切分、測試與子群分數、版本、輸入及程式指紋 |
| `fast_model.joblib` | schema_version=1、detector=fast、model、features、threshold、score_kind、training_timing_sources、seed、input_sha256、report |

追溯欄為 `round_id,time_s,first_slot_id,second_slot_id,timing_source,session_id,player,source,board,scenario,label`，不直接輸入模型。`timing_source` 是 `sim_click`、`manual` 或 `confirmed_gap`；前兩者可用於訓練，後者只是相機確認時間差的代理量。

17 個特徵：

- `pause_s`：模擬點擊差或人工起點差，秒。相機沒有起點時僅能取得確認差；須明示 opt-in 才評分。
- `n_cards,remaining_pairs,remaining_pair_ratio`：總張數、尚未配對對數、尚未配對張數占比。
- `unseen_cards,unseen_ratio`：第一張揭露後仍未看過的張數與比例。
- `known_unmatched_cards,known_pairs_available`：已看過且未配對張數、其中種類完整成對的組數。
- `known_partner_available`：第一張的配對格位是否已知，0/1。
- `first_seen_before,first_prev_flips`：第一張在這次揭露前是否看過及翻過次數。
- `second_seen_before,second_prev_flips`：第二格在這次揭露前是否看過及翻過次數。
- `used_known_partner,chose_known_nonpartner`：此次是否選中已知配對格位、是否選了已知不合的格位，0/1；沒有配對機會時前者為 0，須搭配 `known_partner_available` 解讀。
- `partner_age_rounds`：已知配對牌上次出現距今幾回合，沒有已知配對時為 0。
- `slot_distance`：兩格的切比雪夫距離除以盤面最大距離，0–1。

盤面特徵在第一張揭露後、第二張新牌面加入歷史前計算。第二張牌的配對結果、後續蓋牌、隱藏 layout 與最後遊戲總計不作特徵。只翻一張就蓋回不成回合，但已看過的牌仍保留在已知歷史。輸出時間為第二張確認時間；沒有更動既有時間原點。

`fast_detector.py` 的獨立預測 CSV 欄位為 `session_id,round_id,time_s,timing_source,prediction_available,score,threshold,flag,reason` 加上述 17 個特徵（`pause_s` 僅出現一次）。`score_kind` 由模型 bundle 說明；Random Forest 為 fast 機率，SVM 為決策分數，`flag = score >= threshold`。未允許確認時間代理時，`prediction_available=0`，`score,flag` 留空並註明原因。

欄位與回合重建遇到時間逆序、缺牌號、未蓋回就翻、格位牌號變更等異常時會停止後續有效輸出，原因見 tracker.issues／盤點檔；不把資料不足當成正常。詳見 [FAST_MODEL_REPORT](FAST_MODEL_REPORT.md)。
