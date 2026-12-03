# 情境偵測的比較基準

規則（B）和模型（C）用**同一份切分、同一種預測格式、同一支評估程式**比較。模型要贏過規則才值得用。

```powershell
python training/build_dataset.py data/sim -o training/output     # 視窗與真值
python benchmark/make_splits.py data/sim                          # → benchmark/splits.csv
python benchmark/evaluate.py my_predictions.csv                   # → benchmark/output/
```

## 流程

1. **切分**：`splits.csv` 已放進 repo，大家用同一份。新增資料後重跑 `make_splits.py` 並 commit；同一組既有的局切分不變。
2. **調門檻、訓練**：只看 `split=train` 的局。需要時可用 `evaluate.py --split train` 看訓練集成績。
3. **測試**：門檻定好後跑一次 `--split test`（預設），報告這份結果。不要看了測試成績再回頭改門檻。

## `splits.csv`：一列 = 一局

| 欄位 | 說明 |
|---|---|
| `session_id` | 同 `training/build_dataset.py`（資料夾名稱） |
| `player` | 玩家代號 |
| `population` | `human` 或 `scripted`（`meta.json` 的 `source` 含 `scripted`）。腳本資料一律分開報，不算主要成績 |
| `source`、`scenario`、`deck`、`board` | 取自 `meta.json`；沒有 meta 時 `scenario` 用 `labels.csv` 最常見的標籤 |
| `split` | `train` / `test` |

**依局切（預設）**：在每個「族群 × 玩家 × 牌組 × 情境」組內抽 `round(n × 0.3)` 局當測試。組內至少 2 局時兩邊各至少 1 局；只有 1 局的組全放訓練。同一局的回合與視窗都在同一邊。

**依玩家切**：`--by player --test-players jyunnnn`。等 4×4 隨機牌組有兩位以上真人時改用這個，才能看換人後是否還準。

目前（2026-12-03）4×4 隨機牌組的真人資料只有 SSDViggo 一位：訓練 28 局、測試 12 局（四個情境各 3 局）。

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
| `score` | 越大越像該情境；可空白。用來算 AP，規則的分數也請給連續值（例如停頓秒數取負號） |
| `flag` | `1` 是、`0` 否、**空白 = 資料不足不判斷** |

同一個 `(detector, method, session_id, window_id)` 只能出現一次。可以只給測試集的視窗；評估範圍內沒給預測的視窗當作不判斷，並記在 `n_missing`。

## 計分

每個偵測器是一個二元判斷：**該情境的視窗 = 正例，`normal` 視窗 = 負例**。其他情境的視窗不進主要成績，改列在誤觸表。真值取 `behavior_windows.csv` 的 `window_label`（模擬資料是整局同一個標籤）。

`evaluate.py` 預設只評估 `--split test`、`--deck random16`；`--deck all` 評估全部牌組。輸出三個檔：

**`metrics.csv`**：`level` × `group` × `detector` × `method` 一列。

| 欄位 | 說明 |
|---|---|
| `level` | `window`：每個視窗一筆。`session`：一局中被判斷的視窗裡，標記比例 ≥ `--session-threshold`（預設 0.5）就算這局有該情境，真值用整局情境 |
| `group` | `human`、`scripted`，以及逐玩家 `human/SSDViggo` 等 |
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
- 目前只有一位真人有 4×4 隨機資料，依局切的成績只代表「同一位玩家的其他局」，不代表新玩家。
