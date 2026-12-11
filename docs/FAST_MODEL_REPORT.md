# 情境①時間與盤面狀態模型

加入盤面狀態沒有提高這次保留測試集的 F1：時間模型 **0.827**，時間＋盤面 **0.816**。這是模擬情境標籤的辨識，不是看清楚、記住牌面或幼兒策略的驗證。原 `run_case1.py` 與 `CASE1_REPORT.md` 保留為舊版單時間、隨機回合切分實驗；兩版切分不同，分數不能直接比較。

## 資料與決策時點

全部 data 盤點見 [FAST_DATA_AUDIT](FAST_DATA_AUDIT.md)。使用 66 局 normal/fast、1350 回合；另完整處理 jumpy/repeat，但不把它們擅自標成速度正常。scripted bot 有納入且分開報告。盤面欄位在第一張揭露後、第二張牌面加入歷史前取得，輸出在第二次翻牌確認時產生，每回合一次。

輸入特徵：`pause_s, n_cards, remaining_pairs, remaining_pair_ratio, unseen_cards, unseen_ratio, known_unmatched_cards, known_pairs_available, known_partner_available, first_seen_before, first_prev_flips, second_seen_before, second_prev_flips, used_known_partner, chose_known_nonpartner, partner_age_rounds, slot_distance`。

- `remaining_pairs` 是尚未配對的對數；`unseen_cards` 是未看過的張數，兩者不同。
- 已知未配對牌數、已知完整配對數、第一張是否有已知配對、兩張是否曾看過、之前翻過次數、配對牌多久前看過、是否選中已知配對及格位距離，都由歷史事件重建。
- 不使用玩家、來源、牌 ID／隱藏 layout、情境標籤、最後總回合數、配對結果或後來蓋回耗時作輸入。
- 真正 pause 來源僅接受 `sim_click` 或人工翻面起點 `manual`。相機確認間隔是另一種量；無人工起點時接口預設不評分，`--allow-confirmed-proxy` 才允許探索性測試，不能直接沿用模擬成績。

## 切分、選模與基準

seed=113062213。在每個「玩家×情境」組內保留約 20% 的**整局**作 test，其餘整局作 train；只有一局的組留在 train。train 1125 回合、53 局；test 225 回合、13 局。相同場次不跨集合。bill 的 fast 只有一局，因此不能單獨評估其 fast 泛化。

訓練內以 StratifiedGroupKFold 做 5 折，每折按 session 隔離，權重使每局總份量相同。每個特徵組各比較 6 組 Logistic Regression、線性 SVM、Random Forest，以折外的加權 AP 選模型，僅用折外分數選加權 F1 最高的門檻。時間規則也僅由訓練折外資料選門檻，test 不參與選模、特徵刪選或調門檻。時間／盤面兩種消融比較是預先指定的。

時間＋盤面選用 **rf_depthNone_leaf5**，門檻 **0.336844**；訓練折外加權 AP **0.656**、F1 **0.681**。時間規則為 pause_s ≤ 0.495000 秒。

## 保留測試集結果

fast 為正類。左側為逐回合分數，右側另以每局總權重相同評分；FPR 為 normal 的誤報率。

| 方法 | Precision | Recall | F1 | normal FPR | 每局等權 F1 |
|---|---:|---:|---:|---:|---:|
| time_only | 0.802 | 0.854 | 0.827 | 25.5% | 0.767 |
| context_only | 0.547 | 1.000 | 0.707 | 100.0% | 0.632 |
| time_context | 0.723 | 0.935 | 0.816 | 43.1% | 0.749 |
| time_rule | 0.806 | 0.878 | 0.840 | 25.5% | 0.792 |

只有盤面資訊的結果若很高，可能學到演出風格、盤面或進度的差異，不能解讀成識別到了翻牌速度。即使時間＋盤面分數較好，現有整局情境標籤也不能證實「已知位置的快速翻牌應被豁免」；需人工補標這種反例。

| 測試子群 | 局數 | 回合 | fast | normal | F1 | normal FPR |
|---|---:|---:|---:|---:|---:|---:|
| player: SSDViggo | 4 | 95 | 59 | 36 | 0.864 | 44.4% |
| player: Yu | 4 | 71 | 47 | 24 | 0.935 | 8.3% |
| player: bill | 1 | 19 | 0 | 19 | 0.000 | 47.4% |
| player: jyunnnn | 4 | 40 | 17 | 23 | 0.612 | 73.9% |
| source: sim_game (mouse) | 9 | 154 | 76 | 78 | 0.758 | 53.8% |
| source: sim_game (scripted bot) | 4 | 71 | 47 | 24 | 0.935 | 8.3% |
| board: 2x4 | 4 | 34 | 17 | 17 | 0.750 | 47.1% |
| board: 2x7 | 1 | 15 | 0 | 15 | 0.000 | 73.3% |
| board: 3x6 | 1 | 22 | 22 | 0 | 0.977 | — |
| board: 4x4 | 7 | 154 | 84 | 70 | 0.840 | 35.7% |
| known_partner_available: 0 | 13 | 59 | 27 | 32 | 0.793 | 25.0% |
| known_partner_available: 1 | 13 | 166 | 96 | 70 | 0.821 | 51.4% |

子群只有一種類別時，F1 不能當成完整辨識能力，沒有 normal 時不計 FPR。玩家可同時出現在 train/test；這次不是新玩家測試，少量局數也使分數不穩定。

## 其他情境的觸發

| 原情境 | 回合 | 判 fast | 觸發率 |
|---|---:|---:|---:|
| jumpy | 1034 | 898 | 86.8% |
| repeat | 1205 | 1069 | 88.7% |

jumpy/repeat 沒有逐回合「速度是否合理」真值，因此這是觸發率，不是誤報率。

## 使用與交付

```powershell
python -m pip install -r training/requirements-fast.txt
git fetch origin --prune
python training/train_fast_model.py --include-remote-data
python fast_detector.py training/output/fast/input_data/sim/fast/bill_20261205-235808 --out training/output/fast/bill_predictions.csv
```

模型：`training/output/fast/fast_model.joblib`（留在本機）。包含 model、features、threshold、score_kind、schema_version=1 與資料指紋。`fast_detector.FastDetector` 提供逐事件 `process_event(...)`、逐影格 `update_from_events(events, time_ms)`；後者接受既有 BoardTracker 的 `(event, slot_id, card_id, evidence)`。

機器可查結果：`audit.json`、`source_manifest.json`、`session_inventory.csv`、`round_features.csv`、`splits.csv`、`cv_candidates.json`、`oof_predictions.csv`、`test_predictions.csv`、`cross_predictions.csv`、`metrics.json`。原相機、事件 CSV 與舊實驗均不改動；尚未將情境①提示接到相機面板。

## 驗證與限制

可重現測試及本次實際命令、結果見 [TESTING](TESTING.md) 的「2026-12-12 情境①」紀錄。測試全部使用自造資料；CLI 另跑資料盤點、訓練與既有模擬場次預測。

目前全為模擬資料，沒有真人實體翻面起點、人工逐回合判斷「太快」或幼兒資料。實體版驗收需同一段有人工真值的影片，核對 Tag、格位、事件及翻面時間；本次沒有更改影像辨識，不宣稱實拍成效。固定盤面與每種圖案兩張是狀態重建的前提；漏蓋回、缺牌號、格位換牌或時間逆序後會停止產生後續有效特徵，須重新建立 tracker。

資料 SHA256：`a4457a2dc115d029bba91d845a518e0e9dc83ae6ce750014e4f076899be97482`。執行版本：`{'python': '3.13.9', 'numpy': '2.3.5', 'sklearn': '1.7.2', 'joblib': '1.5.2'}`。更換資料、切分、特徵或標註後，重新訓練並重新保留測試集；不要靠反覆看本次 test 調整模型。
