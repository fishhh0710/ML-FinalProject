# 驗證流程

從含 `hand_tracking.py` 的交接包根目錄執行，並使用 [SETUP](SETUP.md) 安裝過依賴的 Python。

## 可重現測試

```powershell
python -m unittest discover -s tests -v
python hand_tracking.py --help
python card_locator.py --help
python -m tests.make_fixture test-output/board.avi
python hand_tracking.py test-output/board.avi --auto-board --csv test-output/points.csv --flips test-output/flips.csv --timeline test-output/timeline.csv -o test-output/annotated.mp4
Import-Csv test-output/flips.csv | Group-Object event
(Import-Csv test-output/timeline.csv).Count
```

`tests.make_fixture` 用現有 AprilTag 字典與幾何生成 1280×720、8 FPS、36 幀的測試影片。順序為白背、八張正面、空桌、同批正面、白背、再翻開。煙霧測試需要模型。期望 `flip_up` **16 筆**、`flip_down` **8 筆**、時間軸 **24 筆**，空桌再恢復正面的區間不應重複計入翻牌。輸出影片 36 幀，點位 CSV 只有標頭，因為合成素材沒有手。單元測試另外用模擬手部位置驗證停留。

無效校正的負向測試：

```powershell
python hand_tracking.py test-output/board.avi --board test-output/not-created.json
$LASTEXITCODE
```

期望錯誤包含 `Board file not found` 且退出碼為 2。

## 語音模組測試

在 `speech/` 資料夾用該資料夾的虛擬環境（見 [speech/README](../speech/README.md)）：

```bash
python -m pytest tests
```

25 項，ASR 用 mock，不需要模型。涵蓋 24 種牌名比對、唸對檢查（唸對、唸錯、聽不出牌名、沒唸、否定句與翻牌前不算）、肯定／否定句表、兩兩卡名不混淆、`config.json` 與 `sim_game/assets/cards/cards.json` 一致、VAD、WebSocket 端到端。真 Whisper 與麥克風需手動驗證：`python -m mcd.server`，開 http://127.0.0.1:8000。已用電腦合成語音（macOS Meijia）對真 Whisper `base` 測過 24 種牌各兩句（「這是X」「這不是X」），47/48 正確。這不是孩童聲音，也不含環境噪音。

## 2026-11-23 結果

| 項目 | 結果 | 證據 |
|---|---|---|
| 全新虛擬環境 | 通過 | 下載所有 wheels，再以 `--no-index --find-links` 安裝到未繼承系統套件的 Windows x64 Python 3.14.5 虛擬環境。 `pip check` 無套件衝突。 |
| 單元測試 | 5/5 通過 | 16 個 Tag 與八個格位、三幀確認、遮擋與未知、停留事件、回合與面板渲染、預覽開關的狀態處理。 |
| CLI 與錯誤輸入 | 通過 | 兩個 CLI help 能執行。無效校正的退出碼為 2，錯誤提示可操作。 |
| 測試影片與 MediaPipe | 通過 | 全新環境自動下載模型後成功執行。36 幀、16 筆翻開、8 筆蓋回、24 筆時間軸事件。逐筆比對翻牌 CSV 與時間軸的對應欄位一致。 |
| Windows 外接相機 | 此環境開啟失敗 | 以 DirectShow 試開索引 0 回傳關閉，沒有進入實體流程。裝置故障原因未判定。 |
| 真人手、實體牌整局、GUI 鍵盤及校正互動 | 尚未驗證 | 合成驗證覆蓋模組與 CSV，實體遮擋、光照和即時操作須由組員驗收。 |

## 共用設備實跑紀錄

使用者已用 [SETUP](SETUP.md) 的正式指令跑通即時流程。本機核對 `pointing_hd.csv` 有 416 筆手部觀測，`session_hd.csv` 有 44 筆事件（14 次翻開、6 次蓋回，以及各 12 筆停留開始與結束）。這些是程式輸出筆數，未與人工真值比對。實際取圖尺寸需從現場終端機確認，輸出檔不含此資訊。

## 實體驗收

使用 [README](../README.md) 指定的同一台共用相機和同一套八張實體牌，搭配暗色桌面或墊板與 GUI。從 [SETUP](SETUP.md) 的開局指令開始。沿用已跑通的正式指令，不需另外測 640×480。若要比對時間，保存一份與事件可對時的原始影片。交接包只包含合成素材的生成器。

| 手動案例 | 通過標準 |
|---|---|
| 白背自動定位 | 一次找到八格，標號順序及角點包住對應牌。每格先達 `down`。記錄終端機實際取圖尺寸。 |
| 逐張翻開與蓋回 | 八張牌逐張翻開、蓋回並保持到程式確認。人工標註格位與牌號逐筆吻合，維持正面時不重複記錄。 |
| 遮住與移開 | 手遮住正面、牌未翻面，移開不新增翻牌。先看見白背後再翻，才產生新的一次翻開。 |
| 指尖與停留 | 指定格位停超過 400 ms 有成對事件。快掃不計入。牌背可有格位且牌號空白。 |
| 配對與 GUI | 失配後等待蓋回，配對成功計一組。完成顯示 4/4。D 切換事件面板，Q/Esc 或關閉視窗後輸出檔可讀。 |

人工標註至少保留事件類型、格位、牌號和錄影時間。比對時區分首次觀測與程式確認時間。

## 2026-12-12 情境①時間＋盤面模型

本次僅新增離線分析、模型訓練及事件接口，沒有更改影像辨識。最初使用系統 Python 執行 `python -m unittest discover -s tests -v`，因缺 `cv2` 無法載入 `test_handoff`。為保留原環境，在被忽略的 `test-output/fast-env/` 建立繼承現有套件的環境，僅在該環境安裝 OpenCV，再完成全套測試。

```powershell
python -m venv --system-site-packages test-output/fast-env
.\test-output\fast-env\Scripts\python.exe -m pip install "opencv-contrib-python>=4.10,<5"
.\test-output\fast-env\Scripts\python.exe -m unittest discover -s tests -v
python training/audit_fast_data.py --include-remote-data --report docs/FAST_DATA_AUDIT.md
python training/train_fast_model.py --include-remote-data
python fast_detector.py training/output/fast/input_data/sim/fast/bill_20261205-235808 --out training/output/fast/bill_predictions.csv
python fast_detector.py training/output/fast/input_data/sim/normal/bill_20261205-235326 --rows 4 --cols 4 --out training/output/fast/bill_normal_predictions.csv
.\test-output\fast-env\Scripts\python.exe hand_tracking.py --help
.\test-output\fast-env\Scripts\python.exe card_locator.py --help
git diff --check
```

實際結果：

- Python 3.13.9、NumPy 2.3.5、scikit-learn 1.7.2、joblib 1.5.2；隔離環境 OpenCV contrib 4.14.0.94。
- 單元測試 **27/27 通過**，其中新增 9 項情境①測試。涵蓋剩餘配對／未知格、已知配對、單張揭露、第二張新牌號與未來蓋牌不洩漏到特徵、隱藏 layout／最後統計不進特徵、異常後停止、實拍時間代理 opt-in、人工 pause、整局切分和 CV、每局等權與模型訓練。
- 所有遠端資料聯集 **131 局、3,589 回合**，包含本機原 120 局和 sim-game 額外 11 局；全事件時間順序、格位、牌號、labels、回合與配對總計檢查未發現不一致。明細見 [FAST_DATA_AUDIT](FAST_DATA_AUDIT.md)。
- normal/fast 共 66 局、1,350 回合；train 53 局／1,125 回合，test 13 局／225 回合。時間＋盤面 Random Forest 的 test F1 0.816、時間模型 0.827、時間規則 0.840；沒有依 test 改選特徵或門檻。詳見 [FAST_MODEL_REPORT](FAST_MODEL_REPORT.md)。
- fast 場次 CLI 輸出 34 回合、29 筆 flag；normal 場次 CLI 輸出 16 回合、0 筆 flag，兩者無重建異常。這是介面煙霧測試，不能取代保留測試集評估。
- 新增 CLI 的 help、原兩個影像 CLI help 與 `git diff --check` 通過。模型、資料快照和預測檔都留在 git 忽略的本機輸出目錄。

尚待人工驗證：同一局實體影片的翻面起點、正反例標註、確認時間與真實停頓的偏移，以及「已知配對而翻得快」是否應提醒。沒有逐回合真值前，不能宣稱模型已判斷看清楚、記憶或幼兒認知策略。
