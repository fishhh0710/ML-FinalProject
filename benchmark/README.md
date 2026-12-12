# 情境偵測的比較基準

規則（B）和模型（C）用**同一份切分、同一份訓練資料、同一種預測格式、同一支評估程式**比較。模型要贏過規則才值得用。

```powershell
python training/build_dataset.py data/sim -o training/output     # 回合表、視窗表
python benchmark/make_splits.py data/sim                          # → benchmark/splits.csv
python benchmark/make_datasets.py                                 # → benchmark/datasets/{fast,jumpy,repeat}.csv
python benchmark/rules.py predict                                 # 規則判斷 → benchmark/output/rule_predictions.csv
python benchmark/evaluate.py my_predictions.csv                   # → benchmark/output/
```

三個情境一起比（結果見 [RESULTS.md](RESULTS.md) 的「三情境統一評估」）：

```powershell
python training/build_dataset.py data/sim -o training/output
python benchmark/make_datasets.py
python benchmark/rules.py predict                                  # ② 規則
python benchmark/select_features.py --detector jumpy --name jumpy_svm `
    --features lift_over_chance recent_skip_rate known_opportunities flip_spread `
               repeat_same_pair first_known_no_partner slot_prev_flips_mean memory_load_mean n_cards
python benchmark/train_svm.py --data benchmark/datasets/jumpy_svm.csv --detector jumpy `
    --model-out benchmark/models/jumpy_svm.joblib                  # ② SVM
python benchmark/train_detectors.py                                # ①③ 模型與規則
python benchmark/evaluate.py benchmark/output/rule_predictions.csv benchmark/output/svm_predictions.csv `
    benchmark/output/fast_predictions.csv benchmark/output/repeat_predictions.csv --separate-scripted
```

資料切分與 SVM 的結果見 [RESULTS.md](RESULTS.md)。

## 流程

1. **切分**：`splits.csv` 已放進 repo，大家用同一份。新增資料後重跑 `make_splits.py` 並 commit。
2. **訓練、調門檻**：只用 `split=train` 的列，以 `fold` 做 5 折交叉驗證。
3. **測試**：模型和門檻定好後，對 `split=test` 跑一次 `evaluate.py`，報告這份結果。不要看了測試成績再回頭改。

## 規則判斷：`rules.py`（目前只有情境② 亂序翻牌）

判斷單位是 4 個有效回合的視窗（與 `behavior_windows.csv` 同編號）。只看「翻第二張時有沒有利用已揭露的牌」，不看翻的位置跳多遠。

| 判斷 | 條件（參數在 `rules_config.json`） |
|---|---|
| 資料不足 | 視窗內「配對牌已翻過、還能翻」的回合（機會）少於 `min_opportunities` |
| 疑似亂序 | 略過比例 ≥ `min_skip_rate`、略過次數 ≥ `min_skipped`、重翻已知不合的牌 ≥ `min_misses`，且 4 回合翻過的不同格位 ≥ `min_distinct` |
| `recency` | > 0 時只把配對牌在最近幾回合內翻開過的回合算成機會；0 = 不限 |

分數 = 略過比例 + 重翻次數 ÷ 回合數，越大越像亂序。`rules_config.json` 放了五個變體（`a_rule` 是 A 原本的 `rule_flag`），`predict` 會全部輸出，`method` 為 `rule_<變體>`。

```powershell
python benchmark/rules.py tune                                     # 只用訓練集 5 折選門檻 → rules_config.json
python benchmark/rules.py predict                                  # 讀 training/output/round_summary.csv
python benchmark/rules.py predict --sessions data/sim/jumpy/某一局   # 直接從含 timeline.csv 的資料夾
```

輸出就是下方的預測檔格式，另多一欄 `reason`（給老師或提示用的中文說明，`evaluate.py` 會忽略）。即時使用時，E 可以每回合呼叫 `rules.judge(到目前為止的回合, params)`，回合是 `round_summary` 的列，回傳最近一個視窗的 `score`、`flag`、`reason`。

## `splits.csv`：一列 = 一局

| 欄位 | 說明 |
|---|---|
| `session_id` | 同 `training/build_dataset.py`（資料夾名稱） |
| `player` | 玩家代號 |
| `population` | 預設一律 `human`（三位玩家的資料都當真人）。加 `--separate-scripted` 時，`source` 含 `scripted` 的局標 `scripted`，自成一組、分開報 |
| `source`、`scenario`、`deck`、`board` | 取自 `meta.json`；沒有 meta 時 `scenario` 用 `labels.csv` 最常見的標籤 |
| `est_windows` | 約略的視窗數（翻開次數 ÷ 2 − 3），只用來平衡切分 |
| `split` | `train` / `test` |
| `fold` | 訓練局的折號 `0`–`4`；測試局空白 |

**依局切（預設 0.8 / 0.2、5 折）**：同一局的回合與視窗都在同一邊、同一折，避免重疊視窗把答案洩漏到測試集。

- 每個「玩家 × 情境」組內取 `round(n × 0.2)` 局當測試（每組 10 局 → 2 局）。各局長度差很多（6×8 盤面一局可有上百個視窗），所以在所有組合中挑「測試視窗數最接近全組 20%」的那組局。
- 訓練局由長到短分到 5 折：每組在各折的局數最多差 1，同情境各折視窗數盡量平均。
- 參數：`--test-frac`、`--folds`、`--seed`、`--window`。

**依玩家切**：`--by player --test-players jyunnnn`，整位玩家放進測試集，其餘玩家照上面分折。用來看換人後是否還準。

## 三份訓練資料：`benchmark/datasets/{fast,jumpy,repeat}.csv`

一列 = 一個 4 回合視窗。每份只含兩種局：

| 檔案 | 正例 `y=1` | 負例 `y=0` |
|---|---|---|
| `fast.csv` | 情境① 翻牌太快（`fast`）的局 | `normal` 的局 |
| `jumpy.csv` | 情境② 亂翻（`jumpy`）的局 | `normal` 的局 |
| `repeat.csv` | 情境③ 一直翻同一張（`repeat`）的局 | `normal` 的局 |

其他異常情境的局不放進來。三份的 `normal` 視窗相同，特徵欄也相同，各模型自己挑要用哪些。

**識別欄（不是特徵）**：`session_id, player, deck, board, window_id, start_round_id, end_round_id, scenario, split, fold, y, sample_weight`

**`sample_weight`**：讓每一局份量相同。6×8 盤面的長局一局可有上百個視窗，不加權時模型會被這幾局主導。同一 split 內，某局每個視窗的權重 = 該 split 視窗總數 ÷（局數 × 該局視窗數），所以每局總權重相同、平均權重為 1。scikit-learn 用 `model.fit(X, y, sample_weight=df.sample_weight)`；交叉驗證時直接取訓練折那幾列的權重即可。

**特徵欄**（來自 `behavior_windows.csv` 與視窗內各回合的 `round_summary.csv`；缺值空白）：

| 類別 | 欄位 |
|---|---|
| 盤面與進度 | `n_cards`、`pairs_before_start`、`unseen_before_start`（視窗第一回合開始前） |
| 情境① 停頓 | `pause_n`、`pause_mean`、`pause_median`、`pause_min`、`pause_max`、`pause_std`（4 回合的 `pause_s`）、`confirmed_gap_median`、`second_look_median` |
| 情境② 已揭露資訊 | `known_opportunities`、`used_known`、`skipped_known`、`skip_rate`（略過 ÷ 機會）、`repeated_known_misses`、`new_card_flips`、`matches` |
| 情境③ 重複翻格 | `distinct_slots`、`max_slot_repeat`、`flip_spread`、`unseen_available`、`repeats_prev_sum`、`rounds_with_repeat`（有重複上回合格位的回合數）、`slot_prev_flips_mean` |
| 指認 | `point_count_sum`、`point_dwell_sum`、`pointed_before_flip_sum` |
| 情境② 亂翻（依回合順序重播盤面算出） | 見下表 |

| 欄位 | 定義 | 缺值 |
|---|---|---|
| `lift_over_chance` | 有已知配對牌的回合中，翻中配對牌的比例 − 隨機亂翻會翻中的期望（1 ÷ 第二張能選的格數）。越低越像亂翻 | 沒有機會時空白 |
| `recent_opportunities` | 配對牌在最近 2 回合內翻開過的機會數 | — |
| `recent_skip_rate` | 上述機會中略過配對牌的比例。最近才看過還略過，最可疑 | 沒有最近的機會時空白 |
| `repeat_same_pair` | 翻了和之前某次失配一模一樣的兩張的回合數（偏向情境③） | — |
| `first_known_no_partner` | 第一張翻了看過、但配對牌還沒看過的牌的回合數（浪費一次翻牌，偏向情境③） | — |
| `memory_load_mean` | 回合開始前，看過但還沒配對的牌數的平均。只當脈絡：一直配不到時它也會變大 | — |

`behavior_windows.csv` 的 `rule_flag` 是規則輸出，刻意不放進特徵，讓模型和規則分開比。`--deck random16` 可只用某個牌組。

另有 **`all_windows.csv`**：所有情境（含 fast、repeat）的視窗與同樣的特徵，`y`、`sample_weight` 空白。模型訓練完要預測這份，才能算誤觸表。

## 挑特徵給模型：`select_features.py`

```powershell
python benchmark/select_features.py --detector jumpy --name jumpy_svm `
    --features lift_over_chance recent_skip_rate known_opportunities flip_spread `
               repeat_same_pair first_known_no_partner slot_prev_flips_mean memory_load_mean n_cards
```

輸出 `benchmark/datasets/<name>.csv`（`session_id, player, window_id, scenario, split, fold, y, sample_weight` 加上選的特徵）與 `<name>_all.csv`（全部視窗，沒有 `y`、`sample_weight`）。缺值補固定值（`--fill`，預設 0），不依資料計算，不會洩漏。**不做標準化**：SVM 這類對尺度敏感的模型，要把 `StandardScaler` 放進 Pipeline，在每一折只用訓練部分配適。

## 訓練 SVM：`train_svm.py`

需要 scikit-learn：`python -m pip install -r benchmark/requirements.txt`。

```powershell
python benchmark/train_svm.py --data benchmark/datasets/jumpy_svm.csv --detector jumpy
python benchmark/evaluate.py benchmark/output/svm_predictions.csv benchmark/output/rule_predictions.csv
```

只用 `split=train`：每組參數（線性核 `C`；RBF 核 `C` × `gamma`，共 20 組）以 `fold` 做 5 折交叉驗證，每折重新配適 `StandardScaler` + `SVC` 並帶入 `sample_weight`；以折外分數的加權 AP 選參數，再挑加權 F1 最高的門檻；最後用全部訓練集重訓，預測 `<name>_all.csv` 的全部視窗。`score` 是 SVM 的 `decision_function`，`flag` = `score ≥ 門檻`。線性核會印出標準化後的權重。模型存在 `benchmark/models/<method>.joblib`（不進 repo）。`--features` 可只用部分特徵，`--method` 改預測檔裡的名稱。

## 情境①③：`train_detectors.py`

把情境①（`fast_detector.py`、`training/train_fast_model.py`）和情境③（`repeat_detector.py`、`training/train_repeat_model.py`）的模型，改用這裡的切分重新訓練，輸出上面的預測檔格式。特徵和候選模型沿用原作者的程式，只換掉切分與判斷單位：

| | 情境① 翻牌太快 | 情境③ 一直翻同一張 |
|---|---|---|
| 特徵 | 逐回合：`pause_s` + 16 個盤面狀態（`FAST_FEATURES`） | 4 回合視窗：16 個（`REPEAT_FEATURES`） |
| 候選模型 | `train_fast_model.specs`（6 種） | `train_repeat_model.candidate_specs`（22 種） |
| 視窗分數 | 視窗內 4 回合模型分數的平均 | 模型分數 |
| 規則基準 `method` | `rule_pause`：4 回合平均停頓 ≤ 門檻，分數 = −平均停頓 | `rule_owner`：`RepeatDetector` 沒有模型檔時的備用規則，分數 = 0/1 |

- 只用 `split=train` 的 fast/repeat 與 normal 局，依 `fold` 做 5 折；折外分數的加權 AP 選模型、加權 F1 挑門檻（規則的門檻也一樣），權重讓每局總份量相同。
- 視窗用 `behavior_windows.csv` 的 `start_round_id`–`end_round_id`；情境①的回合編號與 `round_summary.csv` 相同。
- 輸出 `benchmark/output/{fast,repeat}_predictions.csv`（`method` 為 `model_<候選名>` 與規則），模型存 `benchmark/models/{fast,repeat}.joblib`（不進 repo）。情境①的模型檔門檻是視窗門檻（`window_threshold`），不能直接給 `FastDetector` 逐回合用。
- 原作者的 `train_fast_model.py`、`train_repeat_model.py` 與報告保留，是各自切分的舊實驗，分數不能和這裡直接比。

## 預測檔：一列 = 一個偵測器對一個視窗的判斷

```
detector,method,session_id,window_id,score,flag
fast,rule_v1,SSDViggo_20261202-232333,3,0.82,1
fast,model_lr,SSDViggo_20261202-232333,3,0.91,1
jumpy,rule_v1,SSDViggo_20261202-232333,3,,
```

| 欄位 | 說明 |
|---|---|
| `detector` | `fast`（情境①）、`jumpy`（情境②）、`repeat`（情境③） |
| `method` | 自訂名稱，例如 `rule_v1`、`model_rf`。同一檔可放多種方法 |
| `session_id`、`window_id` | 對應 `behavior_windows.csv`；視窗參數（預設 4 回合）要和產生真值時相同 |
| `score` | 越大越像該情境；可空白。用來算 AP，規則的分數也請給連續值（例如停頓秒數取負號），模型給機率 |
| `flag` | `1` 是、`0` 否、**空白 = 資料不足不判斷** |

同一個 `(detector, method, session_id, window_id)` 只能出現一次。可以只給測試集的視窗；評估範圍內沒給預測的視窗當作不判斷，並記在 `n_missing`。

## 計分

每個偵測器是一個二元判斷，和訓練資料一致：**該情境的視窗 = 正例，`normal` 視窗 = 負例**。其他情境的視窗不進主要成績，改列在誤觸表。真值取 `behavior_windows.csv` 的 `window_label`（模擬資料是整局同一個標籤）。

`evaluate.py` 預設評估 `--split test`、全部牌組；`--deck random16` 只評估某個牌組。輸出三個檔：

**`metrics.csv`**：`level` × `group` × `detector` × `method` 一列。

| 欄位 | 說明 |
|---|---|
| `level` | `window`：每個視窗一筆。`session`：一局中被判斷的視窗裡，標記比例 ≥ `--session-threshold`（預設 0.5）就算這局有該情境，真值用整局情境 |
| `group` | `population`（預設只有 `human`），以及逐玩家 `human/SSDViggo` 等。加 `--separate-scripted` 時，`source` 含 `scripted` 的局（Yu）改列 `scripted`，另加全部合計的 `all` |
| `n_pos`、`n_neg` | 正例、負例數 |
| `n_missing` | 沒有預測的視窗數（只在 window 層） |
| `abstain_pos`、`abstain_neg`、`coverage` | 資料不足的數量；有判斷的比例 |
| `tp`、`fp`、`fn`、`tn` | 只算有判斷的視窗 |
| `precision`、`recall`、`f1`、`fpr` | 只算有判斷的視窗 |
| `recall_all` | `tp ÷ 全部正例`，資料不足也算漏報 |
| `ap` | 用 `score` 算的 average precision（PR 曲線下面積），只算有分數的視窗；同分一起計 |

**`cross_trigger.csv`**：每個偵測器在各真值標籤（包含其他情境）上的觸發率。用來看偵測器抓的是不是目標行為，例如「翻太快」偵測器在 repeat 局也大量觸發，代表它可能只抓到「整體動作快」。

**`errors.csv`**：判錯的視窗（`FP` / `FN`）和分數，給誤判分析與回看影片用。

## 限制

- 模擬標籤是演的人整局自選，一局裡也有看起來正常的視窗，視窗層的成績會被這些雜訊拉低；整局層比較穩，但局數少。
- Yu 的 40 局是腳本產生（`source` = `sim_game (scripted bot)`），目前依要求當真人資料使用；`make_splits.py --separate-scripted` 可分開切，`evaluate.py --separate-scripted` 只在評估時分開列。
- 少數 6×8 盤面的局視窗特別多（單局可達 230 個），會讓某一折的視窗數偏多。訓練用 `sample_weight` 抵銷；`evaluate.py` 的視窗層成績目前不加權，長局的影響仍在，整局層成績不受影響。
- 切分必須以局為單位。依視窗隨機切時，測試視窗的最近鄰有 52–67% 來自同一局（相鄰視窗重疊 3 回合），1-NN 的 F1 會虛高 0.04–0.09。
