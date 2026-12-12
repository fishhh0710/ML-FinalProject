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

**時間軸 CSV（`--timeline`）**：需要格位模式，預設 `<點位前綴>_timeline.csv`。欄位依序為 `frame,time_s,event,slot_id,card_id,hand_track_id,handedness,point_started_s,point_last_seen_s,duration_s,evidence`。翻牌事件與上表相同，手部欄留空。停留事件為 `point_start` 和 `point_end`，以場次內 `hand_track_id` 關聯。`point_started_s` 是第一次觀測到同格，`point_last_seen_s` 是最後一次，`duration_s` 是兩者差值。停留證據包括 `dwell_threshold`、`hand_lost`、`slot_lost`、`slot_changed`、`session_end`，牌號可空白。

**Tag 偵測 JSON**：`CardLocator.locate()` 及靜態圖 CLI 輸出 `tag_family`、`frame_size_px`、`detected_marker_ids`、`duplicate_marker_ids`、`tags`、`cards`。每個 `tag` 有 `tag_id,corners_px`，角點按解碼方向排列。每個 `card` 有 `card_id,fruit,marker_ids,visible_marker_ids,pose_source,center_px,corners_px,angle_deg`。牌的四角順序來自參考牌面 TL、TR、BR、BL。角度是投影上緣方向，單位度。

**標註影片**：`--output`／`-o` 可設定輸出路徑，影片輸入預設 `<stem>_hands.mp4`，相機需明示。`mp4v` 編碼，以影格寫入，不含音訊或右側回合/除錯面板。

## 模擬遊戲與訓練資料表

**模擬情境紀錄**：`sim_game/app.py` 的「模擬情境」模式，每局存成 `data/sim/<情境>/<玩家>_<日期-時間>/`。情境資料夾為 `normal`、`fast`、`jumpy`、`repeat`。

| 檔案 | 內容 |
|---|---|
| `timeline.csv` | 欄位與上方時間軸 CSV 相同。`frame` 由 `time_s × 30` 換算，翻開的 `evidence` 一律 `both_tags`；滑鼠停在牌上 ≥ 0.4 秒記為 `point_start`／`point_end`，`hand_track_id` 固定 1 |
| `labels.csv` | `round_id,label`，模擬時整局都是選定的情境 |
| `meta.json` | `player`、`scenario`、`deck`、`seed`、`rows`、`cols`、`layout`（格位 → 牌號）、`turns`、`pairs_found`、`finished`、`duration_s`、`created`、`source` |

格位同樣由上到下、由左到右編為 `S01` 起。模擬牌組除了上表四種水果，還有動物、交通工具等，牌號格式相同（例如 `koala_1`）。

**訓練資料表**：`training/build_dataset.py` 把任一個含 `timeline.csv` 的資料夾（模擬或實拍）轉成三份表，欄位定義見 [training/README.md](../training/README.md)。

| 檔案 | 一列 |
|---|---|
| `flip_events.csv` | 一次翻牌觀測，保留原始欄位，加 `session_id`、`event_id`、`first_observed_s`、`confirmed_s` |
| `round_summary.csv` | 一個回合，含情境①停頓、情境②已揭露資訊、情境③重複翻格的欄位 |
| `behavior_windows.csv` | 連續 4 個有效回合，含情境②③的視窗統計 |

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
