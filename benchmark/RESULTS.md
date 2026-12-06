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

### 可以接著試

- 加入 `recent_opportunities`，分開「沒有機會」和「有機會都翻中」（目前兩者都是 `recent_skip_rate = 0`）。
- 用「已知牌 ÷ 盤面大小」一個比例取代 `n_cards` 和 `memory_load_mean`，讓權重比較好解釋。
- 實拍資料到位後，用同一支程式重新訓練。
