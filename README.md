# 實體卡牌記憶遊戲

**整合版（模擬／實體、即時提示、內建語音）怎麼開、怎麼運作，看 [INTEGRATED_GAME](docs/INTEGRATED_GAME.md)。**

把八張卡排成兩排，用相機看你指哪裡、翻哪張。畫面會即時顯示這回合翻到的兩張牌和配對結果，指尖停留與翻牌也會存成 CSV，方便回看。

## 怎麼跑

用 Windows 和 Python 3.14，在專案資料夾執行：

```powershell
python -m pip install -r requirements.txt
python -u hand_tracking.py --camera 0 --backend dshow --auto-board --csv pointing_hd.csv --timeline session_hd.csv
```

用我們共用的 VCS-AR0234-C 相機和原本那八張牌。開局把牌白背朝上放好，等畫面找到八個格位再翻。第一次執行會下載手部模型。`D` 看事件紀錄，`Q` 或 `Esc` 結束。

安裝或相機有問題看 [SETUP](docs/SETUP.md)，要接手開發看 [AGENTS](AGENTS.md) 和 [TODO](docs/TODO.md)；情境③ 與 16 張背面 AprilTag 技術交接見 [SCENARIO3_AND_16CARDS](docs/SCENARIO3_AND_16CARDS.md)。

### 16 張雙面含背面 AprilTag 模式（4×4 動態追蹤）

若使用含背面 `tag36h11`（ID `100–131`）的 16 張牌，可改用 `--tag-board` 依卡片 ID 動態追蹤正反面與位置，不用等開局掃齊全部格位，翻牌時輕微推歪也能自動跟上：

```powershell
python -u hand_tracking.py --camera 0 --backend dshow --tag-board --slots 16 --rows 4 --cols 4 --tag-scale 1.5 --csv pointing_16.csv --timeline session_16.csv
```

- 遠處小 Tag 辨識穩時可省略 `--tag-scale 1.5` 以維持較高幀率。
- 需要重產 A4 雙面列印（長邊翻轉）PDF 與 [decks/deck16_mixed.json](decks/deck16_mixed.json) 時執行：

```powershell
python tools/make_16card_pdf.py
```

### 情境③ 偵測與提示（只盯著同一區或一直翻同一張）

`hand_tracking.py` 預設會透過 [repeat_detector.py](repeat_detector.py)（[models/repeat_detector.joblib](models/repeat_detector.joblib) + 規則護欄）即時偵測情境③，在右側遊戲面板顯示提示並寫入 `--timeline` CSV（`event = prompt_repeat`）；加上 `--no-repeat-prompt` 可關閉。

```powershell
# 離線分析既有紀錄（自動讀取同層 meta.json 或手動指定盤面）
python repeat_detector.py data/sim/repeat/jyunnnn_20261201-202742
python repeat_detector.py session_16.csv --rows 4 --cols 4 --out repeat_result.csv

# 新增模擬資料後重訓情境③模型
python training/train_repeat_model.py
```

### 測試

```powershell
python -m unittest discover -s tests -v
```

沒有相機時，可以用電腦版翻牌模擬蒐集情境資料，見 [sim_game](sim_game/README.md)；把紀錄轉成訓練資料表見 [training](training/README.md)。

語音辨識（孩子有沒有唸出卡名、肯定或否定）是獨立模組，用自己的虛擬環境，見 [speech](speech/README.md)。

遊戲中即時提示（情境①②③ 本機判斷、情境④ 由內建語音判斷），以及實體版 `--speech` 開麥克風，見 [LIVE_PROMPTS](docs/LIVE_PROMPTS.md)。
