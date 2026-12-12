# 資料切分與 SVM 結果

資料是 `data/sim` 的模擬遊戲紀錄。模擬資料只用來驗證流程：滑鼠沒有伸手時間、沒有辨識雜訊，標籤是組員整局自選的演出意圖，**成績不能代表實體版或幼兒**。

```powershell
python training/build_dataset.py data/sim -o training/output
python benchmark/make_splits.py
python benchmark/make_datasets.py
python benchmark/select_features.py --detector jumpy --name jumpy_svm `
    --features lift_over_chance recent_skip_rate known_opportunities flip_spread `
               repeat_same_pair first_known_no_partner slot_prev_flips_mean memory_load_mean n_cards
python benchmark/train_svm.py --data benchmark/datasets/jumpy_svm.csv --detector jumpy
python benchmark/evaluate.py benchmark/output/svm_predictions.csv
```

## 資料切分（2026-12-04）

**來源**：120 局，SSDViggo、jyunnnn、Yu 三位玩家 × normal、fast、jumpy、repeat 四種情境 × 各 10 局。三人都當真人資料（Yu 的 40 局其實是腳本產生）。盤面有 2×4、2×7、3×6、4×4、6×8。

**單位**：一列是一個 4 回合視窗，每次往後滑一回合。共 2940 個視窗。

**切法**：依局切，同一局的所有視窗都在同一邊、同一折。

| 步驟 | 做法 |
|---|---|
| 測試集 | 每個「玩家 × 情境」組內取 2 局（20%），共 24 局。在所有組合中挑測試視窗數最接近全組 20% 的那 2 局 |
| 訓練集 | 其餘 96 局，分成 5 折（每折 19–20 局）。由長到短分配，讓同情境各折的視窗數盡量平均 |
| 權重 | `sample_weight`：同一 split 內每局總權重相同，平均為 1 |

**各份資料的視窗數**（正例 / 負例；負例一律是 normal）：

| 資料集 | 訓練 | 測試 |
|---|---|---|
| fast | 486 / 363 | 110 / 87 |
| jumpy | 686 / 363 | 154 / 87 |
| repeat | 822 / 363 | 232 / 87 |

**為什麼不能依視窗隨機切**：相鄰視窗有 3 回合重疊。依視窗隨機切 8:2 時，測試視窗的最近鄰有 52–67% 來自同一局，1-NN 的 F1 虛高 0.04–0.09：

| 偵測器 | 依局切 | 依視窗隨機切 |
|---|---|---|
| fast | 0.79 | 0.89 |
| jumpy | 0.87 | 0.94 |
| repeat | 0.91 | 0.95 |

**切分的限制**

- 少數 6×8 局的視窗特別多（單局最多 229 個）。依局切無法完全平均：jumpy 訓練集有一折 307 個正例，其他折約 95 個。加上 `sample_weight` 後，各折的總權重在 175–240 之間。
- 測試集每個偵測器只有 6 局異常對 6 局 normal，整局層的成績不穩定。
- 同一位玩家同時出現在訓練和測試集，成績不代表新玩家。之後真人資料夠多時，改用 `make_splits.py --by player`。

## SVM：情境② 亂翻（2026-12-06）

**任務**：每個 4 回合視窗判斷是不是在亂翻。正例 = jumpy 局的視窗，負例 = normal 局的視窗。

**特徵（9 個）**

| 特徵 | 意義 | 訓練集 jumpy 平均 | normal 平均 |
|---|---|---|---|
| `lift_over_chance` | 翻中已知配對牌的比例 − 隨機亂翻的期望 | 0.10 | 0.39 |
| `recent_skip_rate` | 配對牌最近 2 回合內才看過，卻略過的比例 | 0.64 | 0.19 |
| `known_opportunities` | 配對牌已翻過、還能翻的次數 | 3.4 | 3.0 |
| `flip_spread` | 翻過的格位分散程度 | 0.44 | 0.46 |
| `repeat_same_pair` | 翻了和之前失配一模一樣的兩張 | 0.90 | 0.33 |
| `first_known_no_partner` | 第一張翻了看過、配對牌卻未知的牌 | 0.11 | 0.23 |
| `slot_prev_flips_mean` | 翻的格之前被翻過幾次 | 3.35 | 1.51 |
| `memory_load_mean` | 看過但還沒配對的牌數 | 15.5 | 11.8 |
| `n_cards` | 盤面大小 | 28 | 30 |

缺值補 0：`lift_over_chance` 40 格（沒有機會的視窗）、`recent_skip_rate` 372 格（沒有最近 2 回合內的機會）。

### 特徵怎麼算

**共用定義**（`training/build_dataset.py` 的 `round_summary.csv`，以及 `benchmark/make_datasets.py` 的 `round_context`）

- **回合**：一回合 = 翻開兩張牌（第一張、第二張）。兩張同種就配對成功、留在桌上；不同種就蓋回，再翻下一張就是下一回合。只翻一張就蓋回不算回合；上一回合還沒蓋好就翻牌、或有一張讀不到牌號，這回合記為無效（`round_valid = 0`）。
- **盤面重播**：每一局依回合順序重播，記錄「哪一格翻過、是什麼牌」、「哪些格已配對」、「哪幾組兩格失配過」、「每格最後一次被翻的回合」。重播包含無效回合（例如缺牌號），因為玩家在那些回合也看到了牌。
- **視窗**：連續 4 個**有效**回合（`round_valid = 1`），也就是 8 次翻牌，每次往後滑 1 回合。第 1 個視窗從第 4 個有效回合才有。下面的「每回合值」都用**這回合翻牌之前**的盤面狀態。
- **配對牌（partner）**：翻第二張之前，一個「之前翻過、和第一張同種、不是第一張那格、還沒配對」的格位（`known_partner_slot_before_second`）。
- **機會**：這回合有配對牌（`used_known_partner` 不是空白）。**翻中**：第二張翻的就是配對牌（`used_known_partner = 1`）；**略過**：有機會卻翻了別格（`= 0`）。
- 「同種」指同一種圖案，例如 `lemon_1` 和 `lemon_2`。

| 特徵 | 每回合值 | 視窗值 | 缺值 |
|---|---|---|---|
| `lift_over_chance` | 有機會的回合：翻中 − 隨機翻中的機率。隨機翻中機率 = 1 ÷（盤面總牌數 − 2 × 已配對組數 − 1），分母是翻第二張時還能選的格數 | 有機會回合的平均 | 視窗內沒有機會 → 補 0 |
| `recent_skip_rate` | 有機會的回合中，配對牌「上次被翻開距今 ≤ 2 回合」的才算數；這些回合是否略過 | 略過的比例 | 視窗內沒有這種回合 → 補 0 |
| `known_opportunities` | 這回合是否有機會 | 有機會的回合數（0–4） | 無 |
| `flip_spread` | — | 視窗內 8 次翻牌的格位轉成（列, 行），28 對格位的切比雪夫距離 max(\|Δ列\|, \|Δ行\|) 取平均，再 ÷ max(列數 − 1, 行數 − 1)。0 = 都翻同一格，1 = 都在盤面最遠兩端 | 無 |
| `repeat_same_pair` | 這回合翻的兩格（不分順序）是否和之前某回合「失配的兩格」完全相同 | 加總（0–4） | 無 |
| `first_known_no_partner` | 第一張翻的是「看過、沒配對、但同種的另一張還沒出現過」的牌（翻它不可能配對成功） | 加總（0–4） | 無 |
| `slot_prev_flips_mean` | 兩張牌各自的格位，在之前所有回合被翻過幾次 | 8 個次數的平均 | 無 |
| `memory_load_mean` | 翻過、還沒配對的格數（玩家需要記住的牌數） | 4 回合平均 | 無 |
| `n_cards` | — | 盤面列數 × 行數 | 無 |

**訓練**：只用訓練集。20 組參數（線性核 `C` ∈ {0.01, 0.1, 1, 10}；RBF 核 `C` ∈ {0.1, 1, 10, 100} × `gamma` ∈ {scale, 0.01, 0.1, 1}），每組以 `fold` 做 5 折交叉驗證，每折重新配適 `StandardScaler` + `SVC` 並帶入 `sample_weight`。以折外加權 AP 選參數，再以折外分數挑加權 F1 最高的門檻，最後用全部訓練集重訓。

| 交叉驗證前幾名 | 折外加權 AP |
|---|---|
| 線性核，`C = 1`（選用） | 0.851 |
| 線性核，`C = 10` | 0.851 |
| 線性核，`C = 0.1` | 0.831 |
| 線性核，`C = 0.01` | 0.821 |
| RBF 核，`C = 0.1`、`gamma = 0.01` | 0.820 |

選用參數在門檻 −0.099 時，交叉驗證加權 F1 為 0.817。

**測試集結果**（jumpy 154 個、normal 87 個視窗；A 的原規則 `rule_flag` 列為對照）

| 方法 | 能判斷的比例 | Precision | Recall | F1 | AP | normal 誤報率 | 在 fast 局觸發 | 在 repeat 局觸發 |
|---|---|---|---|---|---|---|---|---|
| A 原規則（對照） | 74% | 0.83 | 0.90 | **0.86** | 0.91 | 46% | 75% | 92% |
| SVM（9 特徵） | **100%** | 0.81 | 0.85 | 0.83 | **0.92** | **34%** | **45%** | 89% |
| SVM（去掉 `memory_load_mean`） | 100% | 0.74 | 0.94 | 0.82 | 0.84 | 60% | 84% | 93% |

整局層：SVM 抓到 6/6 jumpy 局，6 局 normal 只標錯 1 局，F1 0.92。

**逐玩家**（SVM，視窗層）

| 玩家 | F1 | normal 誤報率 |
|---|---|---|
| SSDViggo | 0.84 | 20% |
| jyunnnn | 0.70 | 46% |
| Yu（腳本） | 0.95 | 33% |

**線性權重**（標準化後，正 = 越像亂翻）

| 特徵 | 權重 |
|---|---|
| `n_cards` | −2.76 |
| `memory_load_mean` | +2.30 |
| `slot_prev_flips_mean` | +2.15 |
| `lift_over_chance` | −0.64 |
| `recent_skip_rate` | +0.57 |
| `known_opportunities` | −0.36 |
| `first_known_no_partner` | −0.18 |
| `flip_spread` | −0.11 |
| `repeat_same_pair` | +0.09 |

### 結論

1. **F1 沒有贏過 A 的原規則（0.83 對 0.86），但誤報較少、每個視窗都能判斷。** 規則把 26% 的視窗判為資料不足；SVM 全部判斷，召回差不多。normal 誤報從 46% 降到 34%，在 fast 局的誤觸從 75% 降到 45%。
2. **模型主要靠「累積下來的盤面狀態」，不全是「這 4 回合有沒有利用資訊」。** `n_cards` 和 `memory_load_mean` 合起來約等於「看過沒配對的牌佔盤面的比例」，這比較像亂翻的結果（一直配不到，桌上已知牌越積越多）。直接對應定義的 `lift_over_chance`、`recent_skip_rate` 權重較小。去掉 `memory_load_mean`，normal 誤報升到 60%。
3. **和情境③仍分不開。** 在 repeat 局有 89% 被標，`slot_prev_flips_mean` 本身就是③的特徵。
4. **玩家間差異大。** jyunnnn 的 F1 只有 0.70、誤報 46%，Yu 的腳本資料最容易分。

### 使用說明

**1. 安裝**（一次即可）

```powershell
python -m pip install -r benchmark/requirements.txt   # scikit-learn，會一起裝 joblib
```

**2. 訓練**：先照本文最上面的指令產生 `benchmark/datasets/jumpy_svm.csv` 和 `jumpy_svm_all.csv`，再執行

```powershell
python benchmark/train_svm.py --data benchmark/datasets/jumpy_svm.csv --detector jumpy
```

| 選項 | 預設 | 用途 |
|---|---|---|
| `--data` | （必填） | `select_features.py` 輸出的 `<name>.csv`，含 `split`、`fold`、`y`、`sample_weight` |
| `--all` | `<name>_all.csv` | 要預測的全部視窗（含 fast、repeat 局，用來算誤觸） |
| `--detector` | （必填） | `fast`／`jumpy`／`repeat`，寫進預測檔 |
| `--features` | 資料裡全部的特徵欄 | 只用其中幾欄，例如做去掉某特徵的比較 |
| `--method` | `svm` | 預測檔的 `method` 名稱，也是模型檔名；比較多個版本時改名，避免互相覆蓋 |
| `-o` | `benchmark/output/svm_predictions.csv` | 預測檔 |
| `--model-out` | `benchmark/models/<method>.joblib` | 模型檔 |

程式只用 `split = train` 的列選參數、定門檻和重訓，測試集不參與。螢幕會印出交叉驗證前 5 名、選用的參數與門檻、線性權重。

**3. 輸出**

- 預測檔：每個視窗一列，欄位 `detector,method,session_id,window_id,score,flag`。`score` 是 SVM 的 `decision_function`（越大越像亂翻），`flag = 1` 代表 `score ≥ 門檻`。
- 模型檔（joblib 存的 dict）：`benchmark/models/svm.joblib` 已放進 repo，以 scikit-learn 1.9.1 存檔。其他版本載入可能出現警告或失敗，此時照第 2 步重訓。

| key | 內容 |
|---|---|
| `model` | 已訓練的 `StandardScaler` + `SVC` pipeline |
| `features` | 特徵順序，預測時必須照這個順序排 |
| `threshold` | 判為亂翻的門檻（目前 −0.099） |
| `detector` | `jumpy` |
| `report` | 選用參數、交叉驗證 AP 與 F1、訓練視窗數 |

**4. 評估**

```powershell
python benchmark/evaluate.py benchmark/output/svm_predictions.csv benchmark/output/rule_predictions.csv
```

可同時放多個預測檔比較。`--split` 預設 `test`，`--deck` 預設 `all`，`--session-threshold` 預設 0.5（一局能判斷的視窗中有 ≥ 50% 被標，整局才算被標）。結果寫在 `benchmark/output/metrics.csv`、`cross_trigger.csv`、`errors.csv`。

**5. 用存好的模型判斷新的局**

翻牌時間點、翻的是哪一張由影像端（`hand_tracking.py`）產生。這個模型只需要把那些結果整理成下面的格式。

**輸入：一局一個資料夾**

```
games/
  game01/
    timeline.csv   必要：翻牌事件
    meta.json      可選：盤面大小，沒有就當 2×4
  game02/
    ...
```

資料夾名稱就是 `session_id`，輸出會用它標示是哪一局。

**`timeline.csv`**：一列一個翻牌事件，**依時間排序**。只需要這 4 欄，其他欄（例如 `hand_tracking.py --timeline` 多出來的 `frame`、手部欄位）會被忽略：

| 欄位 | 內容 | 例子 |
|---|---|---|
| `time_s` | 事件時間（秒）。只用來排先後，模型不看間隔長短 | `5.30` |
| `event` | `flip_up` = 翻到正面；`flip_down` = 蓋回白背；`front_seen` = 不是從白背翻上來的正面（可省略） | `flip_up` |
| `slot_id` | 格位，`S01` 起，由上到下、由左到右編號；2×4 時上排 `S01`–`S04`、下排 `S05`–`S08` | `S05` |
| `card_id` | 牌號，格式 `<種類>_<編號>`，同種的兩張種類相同；`flip_down` 可空白 | `lemon_2` |

事件的規則：

- 每翻開一張記一筆 `flip_up`，兩筆 `flip_up` 成一回合。
- 失配的兩張蓋回時各記一筆 `flip_down`，**兩筆都不能漏**。程式要等兩張都蓋回才開始下一回合。只要漏一筆，上一回合記為無效，之後所有翻牌都會被當成「還沒蓋好就翻」，整局後面都沒有回合。（實測：上面的例子刪掉第一回合的任一筆 `flip_down`，6 回合只剩 1 個無效回合。）
- 配對成功的牌留在桌上，不用記 `flip_down`。
- 讀不到牌號時 `card_id` 留空白，該回合記為無效，不會猜。
- 指尖停留事件（`point_start`、`point_end`）可以留在檔案裡，這個模型不用。

一個完整的例子（2×4，6 回合全部記得位置，模型判為不是亂翻）：

```csv
time_s,event,slot_id,card_id
1.20,flip_up,S01,lemon_1
2.05,flip_up,S02,grape_1
4.10,flip_down,S01,lemon_1
4.15,flip_down,S02,grape_1
5.30,flip_up,S05,lemon_2
6.40,flip_up,S01,lemon_1
8.00,flip_up,S06,grape_2
9.10,flip_up,S02,grape_1
11.0,flip_up,S03,banana_1
12.2,flip_up,S04,melon_1
14.0,flip_down,S03,banana_1
14.1,flip_down,S04,melon_1
15.5,flip_up,S07,banana_2
16.4,flip_up,S03,banana_1
18.0,flip_up,S08,melon_2
19.0,flip_up,S04,melon_1
```

**`meta.json`**（可選）：`{"rows": 2, "cols": 4}`。實體的八張牌就是 2×4，可以不放。

**執行**：`games/` 放輸入，`tmp/` 放中間檔：

```powershell
# 事件 → 回合、視窗、特徵
python training/build_dataset.py games -o tmp/tables
python benchmark/make_splits.py games -o tmp/splits.csv     # make_datasets 需要；split 欄在這裡用不到
python benchmark/make_datasets.py --rounds tmp/tables/round_summary.csv `
    --windows tmp/tables/behavior_windows.csv --splits tmp/splits.csv -o tmp/ds
python benchmark/select_features.py --detector jumpy --name jumpy_svm --datasets tmp/ds `
    --features lift_over_chance recent_skip_rate known_opportunities flip_spread `
               repeat_same_pair first_known_no_partner slot_prev_flips_mean memory_load_mean n_cards
```

```python
# 特徵 → 判斷
import csv, joblib

saved = joblib.load("benchmark/models/svm.joblib")
with open("tmp/ds/jumpy_svm_all.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
X = [[float(r[name]) for name in saved["features"]] for r in rows]   # 照存檔的特徵順序
scores = saved["model"].decision_function(X)
for r, s in zip(rows, scores):
    print(r["session_id"], r["window_id"], round(float(s), 2), "亂翻" if s >= saved["threshold"] else "")
```

**輸出**：每個 4 回合視窗一個分數，`window_id = 1` 是第 1–4 個有效回合，之後每次往後一回合。上面的例子有 6 個有效回合，所以有 3 個視窗，分數 −1.64、−1.67、−1.03，都低於門檻 −0.099，判為不是亂翻。`tmp/tables/round_summary.csv` 可以查每個回合怎麼配成、哪些回合無效（`invalid_reason`）。

驗證狀況：

- 上面的例子（只有 4 欄）和 `data/sim/jumpy` 的一局（模擬遊戲直接產生的 `timeline.csv`），都能從頭跑到判斷結果。jumpy 那局 25 個視窗中標記 22 個。
- `hand_tracking.py` 對合成測試影片輸出的 `timeline.csv`，`build_dataset.py` 讀得進去，格式相容。
- **還沒有用真的遊戲影片產生的事件跑過。**

**注意**

- 缺值一定要和訓練時一樣補 0（`select_features.py` 預設就是），不能留空或改用平均。
- 一局至少要有 4 個有效回合才有視窗；前 3 回合不會有判斷。
- 重新訓練後門檻會變，以模型檔裡的 `threshold` 為準。
- 一回合要讀到兩張牌號才有效。手遮住、讀不到牌號的回合會變成無效，連帶讓前後的視窗湊不滿 4 個有效回合。
- 實體只有 8 張牌、4 組，回合很少：模擬的 2×4 局中，normal 一局 5–12 個有效回合（2–9 個視窗），jumpy 多半 7–14 回合。8 張牌時 `n_cards` 固定是 8，模型等於少了權重最大的特徵。訓練集的 2×4 局只有 jumpy、normal 各 11 局；測試集各 1 局，這局 normal 的 6 個視窗**全部**被誤標（樣本太少，但值得注意）。
- 模型是用模擬資料訓練的。滑鼠沒有伸手時間、沒有辨識漏讀，換成實拍資料要重新訓練。

## 三情境統一評估（2026-12-12）

三個情境都用同一份 `splits.csv`（96 局訓練、24 局測試）、同一種 4 回合視窗、同一支 `evaluate.py`。情境①③ 用 `train_detectors.py` 重新訓練（見 [README](README.md) 的「情境①③：train_detectors.py」），情境② 是上面的規則與 SVM。指令見 README 開頭「三個情境一起比」。

**真人**只算 SSDViggo、jyunnnn（測試集每情境 4 局異常對 4 局 normal）；**Yu** 是腳本產生的 40 局（測試集 2 對 2），另外列；**全部**是兩者合計。視窗層 F1 / AP；整局層是「被標記視窗 ≥ 50% 就算這局有該情境」的 F1。

| 情境 | 方法 | 真人 視窗 F1 | 真人 AP | 真人 normal 誤報率 | 真人 整局 F1 | Yu 視窗 F1 | 全部 視窗 F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| ① 翻牌太快 | 規則 `rule_pause`（平均停頓 ≤ 0.437 秒） | **0.854** | 0.888 | 17.4% | 0.889 | 0.833 | 0.849 |
| | 模型 `svm_linear_C0.1`（停頓 + 盤面狀態） | 0.704 | **0.908** | 100% | 0.667 | 1.000 | 0.761 |
| ② 亂翻 | 規則 `a_rule`（原 `rule_flag`，覆蓋率 71%） | **0.786** | 0.829 | 57.1% | 0.727 | 0.989 | 0.859 |
| | 規則 `recent_spread`（覆蓋率 85%） | 0.733 | 0.781 | 51.7% | 0.800 | 0.819 | 0.760 |
| | 模型 SVM | 0.764 | **0.873** | 34.8% | **1.000** | 0.948 | 0.832 |
| ③ 一直翻同一張 | 規則 `rule_owner` | 0.530 | 0.753 | 2.9% | 0.400 | 0.968 | 0.779 |
| | 模型 `rf_d=None_leaf=5` | **0.842** | **0.935** | 17.4% | **1.000** | 1.000 | 0.920 |

**解讀**

- **① 規則勝過模型**。模型的排序能力其實不差（AP 0.908），但訓練集折外挑出的門檻幾乎「全部都標」，測試集真人的 normal 視窗全被誤報。和原作者 `docs/FAST_MODEL_REPORT.md` 的結論一致：加了盤面狀態沒有比只看停頓好。提示用 `rule_pause` 就好。
- **② 規則與 SVM 差不多**。SVM 誤報較少、整局層全對，但真人視窗 F1 都只有 0.76–0.79；規則 `a_rule` 有 29% 的視窗資料不足不判斷。
- **③ 模型明顯勝過規則**。規則很少誤報，但漏掉大半（真人 recall 0.37）。
- **Yu 的成績都偏高**（多數接近 1.0）：腳本照固定方式演，比真人好分。報告要以「真人」欄為主，Yu 只當參考。
- 原作者各自切分的舊分數（① time_rule F1 0.840、③ F1 0.881）和這裡的設定不同，不要混在同一張表。③ 的舊切分剛好和這份測試集同樣是 232/87 個視窗，分數相近。

**限制**：測試集真人每情境只有 4 對 4 局，整局層一局就差 0.1 以上；同一位玩家同時在訓練和測試集；全是滑鼠模擬資料。完整數字在 `benchmark/output/metrics.csv`（不進 repo，用上面的指令重跑）。
