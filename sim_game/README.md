# 電腦版翻牌模擬

用滑鼠模擬實體牌局，產生和 `hand_tracking.py --timeline` 同格式的事件，給 [training/](../training/README.md) 轉成訓練資料。

## 第一次使用

切牌面圖（需要 `pymupdf`：`python -m pip install pymupdf`）：

```powershell
python sim_game/extract_cards.py "卡牌.pdf"
```

## 開始

```powershell
python sim_game/app.py
```

開始畫面依序選：

1. **玩家代號**：用在資料夾名稱。
2. **牌組**：全部 48 張、水果 18 張、動物 16 張、交通工具 14 張、實體版 8 張（檸檬、葡萄、西瓜、香蕉），8 張隨機（從 24 組圖隨機挑 4 組，排成 2×4），或 16 張隨機（隨機挑 8 組，排成 4×4）。隨機牌組每局不同，用的種子記在 `meta.json`。
3. **模式**：
   - **自行遊玩**：單純玩，不存任何資料。
   - **模擬情境**：選一個要演的情境，整局照著演。結束時存檔。

遊戲中點白背翻牌，一回合兩張；失配時要把兩張點回去蓋好。滑鼠停在牌上 ≥ 0.4 秒，會記成手指指著那張。全部配對完、按 `Esc` 或關視窗都會結束這局；模擬情境至少翻完一回合才存檔。

## 情境怎麼演

| 情境 | 資料夾 | 演法 |
|---|---|---|
| 正常玩 | `normal` | 看清楚再翻，記得的配對就去翻 |
| 情境① 翻牌太快 | `fast` | 第一張一翻開，馬上翻第二張，不停頓 |
| 情境② 亂翻 | `jumpy` | 不利用看過的牌：知道配對牌在哪也不翻，常常重翻看過、明知不合的牌 |
| 情境③ 一直翻同一張 | `repeat` | 一直翻同一張或同一區 |

## 資料放哪裡

```
data/sim/
  normal/
    A_20261129-101500/
      timeline.csv   原始事件（同 hand_tracking.py --timeline）
      labels.csv     round_id,label
      meta.json      玩家、情境、牌組、盤面、格位 → 牌號、種子、時長
  fast/
  jumpy/
  repeat/
```

一局一個資料夾，依情境分類。要存到別的地方可以用 `--out`，例如 `python sim_game/app.py --out D:/our_data`。牌太大或太小時，用 `--zoom 0.8` 調整。

## 程式結構

| 檔案 | 內容 |
|---|---|
| `app.py` | 視窗：開始畫面、牌桌 |
| `game.py` | 遊戲規則與事件紀錄（不含畫面，回合規則同實體版 `memory_game.py`） |
| `storage.py` | 存檔格式與資料夾位置 |
| `extract_cards.py` | PDF → 牌面圖 |
