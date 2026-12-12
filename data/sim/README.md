# 模擬情境資料

`sim_game/app.py` 的「模擬情境」模式會把每一局存在這裡：`<情境>/<玩家>_<日期-時間>/`。

- `normal/`：正常玩
- `fast/`：情境① 翻牌太快
- `jumpy/`：情境② 亂翻（不利用看過的牌）
- `repeat/`：情境③ 一直翻同一張
- `no_strategy/`：情境④ 全程未使用策略（要接語音錄，局裡會有 `speech.csv`）

轉成訓練資料表：`python training/build_dataset.py data/sim -o training/output`
