# 記憶翻牌小偵探 – 語音辨識模組 Demo 框架（邱宇晨）

可暫時 demo 的框架；其他組員的模組之後用「事件」接進來即可。

這個資料夾自成一套，不依賴也不修改手部追蹤的程式。依賴放在 `speech/requirements.txt`，和根目錄的 `requirements.txt` 分開，請用獨立的虛擬環境。
卡名清單與 [sim_game/assets/cards/cards.json](../sim_game/assets/cards/cards.json) 一致，測試會檢查。

## 執行
在 `speech/` 資料夾內執行：
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m mcd.server                 # 真 Whisper（第一次會下載模型，base 約 150MB）
python -m mcd.server --asr mock      # 不下載模型，只用「打字模擬說話」
python -m pytest tests               # 測試（與根目錄的 unittest 分開跑）
```
開 http://127.0.0.1:8000 → 按「開始/重設」→ 點牌 → 按「開始收音」說「我看到大象」，
或在輸入框打字。Timeline 會出現 `口說命名`；超過 20 秒沒有任何策略會跳出角色提示。
設定都在 `config.json`（卡名、Whisper 大小 tiny/base/small、VAD 門檻、提示秒數）。
麥克風需要 localhost 或 https。

## 事件格式（所有模組的唯一介面，見 `mcd/events.py`）
`{t, module, type, payload}`

| type | payload | 誰送 |
|---|---|---|
| `game.start` / `game.stop` / `game.flip` | flip: `{card_id,name,row,col}` | 遊戲（江宇綸） |
| `speech.transcript` | `{text}` | 語音（我） |
| `speech.label` | `{label,card_id,negated,question,rhetorical,heard,score,text}`，label 例：`檸檬`、`非葡萄` | 語音（我） |
| `strategy` | `{strategy,confidence,evidence}` | 任何偵測器 |
| `prompt` | `{text}` | prompt trigger（陳柏余） |

`strategy` 的值：`finger_pointing` `verbal_naming` `repeated_looking` `systematic_flip_order`

## 組員怎麼接
1. 寫一個繼承 `mcd.modules.base.Module` 的類別（建構子 `(bus, cfg)`），用
   `self.bus.emit_strategy("hand", "finger_pointing", 0.8, "index finger on card 3")`。
2. 在 `config.json` 的 `modules` 加一行 `"你的套件.檔案:類別名"`。
3. 不想動 repo：從別的程式連 WebSocket `/ws` 送
   `{"type":"inject","event":{"module":"hand","type":"strategy","payload":{...}}}`。
`flip_order.py`、`prompt_trigger.py` 是可直接替換的簡單版本（`prompt_trigger.py` 已由下方情境④模組取代，`config.json` 不再載入）。
4. 沒有 WebSocket 的程式（例如 `sim_game`）用 HTTP：`POST /api/reset`、`POST /api/event`、`GET /api/events?since=N`，格式見 [DATA_FORMAT](../docs/DATA_FORMAT.md)。

## 情境④ 全程未使用策略（`mcd/no_strategy.py`、`mcd/modules/no_strategy_prompt.py`）
每 4 回合一個視窗（一回合 = 依序兩次 `game.flip`），範圍從視窗第一張翻開到下一回合第一張翻開。視窗內：
沒唸牌名（`speech.label` 0 次）、沒指認（`strategy` = `finger_pointing` 0 次；payload 要帶 `slot_id`，停在一張牌上之後 `reach_s`＝2 秒內就翻開那張的不算，那是伸手翻牌）、第一張的配對牌翻過卻一次都沒翻它（至少 1 次機會），三個都成立就標記。
沒有任何機會時是資料不足、不判斷。標記時送 `prompt`，之後 `cooldown_rounds`（預設 4）回合內不再提示。
參數和提示詞在 `config.json` 的 `no_strategy`。每個視窗另送一筆 `scenario.window` 方便記錄。
`no_strategy.py` 只用標準函式庫，`python speech/mcd/no_strategy.py <一局的資料夾>` 可離線重播 `sim_game` 存的一局（要有 `speech.csv`）。
- 限制：網頁沒開收音時，孩子說話也聽不到，會被當成沒唸。提示目前只在 `sim_game` 的視窗顯示；網頁的提示框在隱藏的區塊裡。

## 卡牌與比對（`config.json` 的 `cards`、`mcd/speech/matcher.py`）
共 24 種牌（與 ML-FinalProject `sim_game/assets/cards/cards.json` 的 `kind` 一致，`id` = kind）：
水果 9（檸檬 葡萄 西瓜 香蕉 石榴 香瓜 橘子 莓果 奇異果）、動物 8（袋鼠 無尾熊 青蛙 猴子 豬 大象 獅子 斑馬）、
交通工具 7（汽車 公車 火車 飛機 腳踏車 船 直升機）。除了正式名稱，也收小孩常說的口語別名（`aliases`，比對到別名會回報正式名稱）：例如「車子」「車車」→汽車、「巴士」→公車、「單車」「鐵馬」→腳踏車、「柳丁」→橘子、「草莓」→莓果、「哈密瓜」→香瓜、「考拉」→無尾熊。「橙子」和「車子」拼音太像（0.88），沒有收。網頁牌桌可選類別，每局從所選類別隨機抽 `rows×cols÷2` 種。
- 2 字以上卡名：無聲調拼音比對。完全同音（含簡繁）算 1.0；否則逐音節計分，平均 ≥ `fuzzy_threshold` 且每個音節 ≥ 0.75 才算（例：獅紙→獅子）。
  逐音節計分是因為擴到 24 種後，整串字母比對會讓「不是」(bushi) 命中「巴士」、「天氣很」命中「汽車」。
- 單字卡名（豬、船）：只做字面比對，不比拼音，否則「主要」「穿」會被當成豬、船。Whisper 常輸出簡體，所以「豬」另收「猪」（`matcher.py` 的 `SIMPLIFIED_SINGLE`）。
- 重疊時取分數高、再取較長者。
- `tests/test_all.py` 有「兩兩卡名不可混淆」檢查；之後新增卡名或別名若跑不過，代表它跟別張牌太像。

## 肯定／否定判斷（`mcd/speech/judge.py`）
規則式，逐張被提到的牌判斷：
「這是檸檬」→`檸檬`；「不像葡萄」→`非葡萄`；「不是葡萄，是檸檬」→`非葡萄`+`檸檬`；
單說「檸檬」→`檸檬`；「是不是檸檬／檸檬嗎」→`檸檬`（question=true）；「這不是檸檬嗎」→`檸檬`（反問視為肯定）。
測試句子表在 `tests/test_all.py` 的 `CASES`，把你們錄到的真實句子加進去驗證。
`judge()` 是獨立函式，之後可換成 LLM 判斷而不影響其他部分。已知限制：很口語、結構鬆散的句子可能判錯。

## Demo 介面
逐字稿區只顯示最近 30 秒的句子，每句後面接判讀標籤（綠=肯定、紅=否定）；`web/index.html` 的 `WIN` 可改秒數。Strategy Timeline 仍保留完整紀錄。

## 匯出
CSV/JSON 只有按 UI 下載按鈕或開 `/api/export.csv`、`/api/export.json` 才會產生，不會自動寫檔。

## 測試狀態（誠實版）
- `pytest tests`：36 項通過（2026-12-13 加了語音時間的 2 項）（含 `test_no_strategy.py` 9 項：情境④判斷、提示冷卻、HTTP 介面）。原本的 25 項（24 種卡名、簡繁/同音、肯定否定句表、兩兩卡名不混淆、VAD、語音→策略、prompt、順序偵測、唸對檢查、WebSocket 端到端，ASR 用 mock）。

## 唸牌測驗（唸對檢查）

網頁只顯示「語音輸入」和「唸牌測驗」。原本的遊戲格、模擬其他組員、Strategy Timeline 區塊用 `web/index.html` 的 `class="hid"` 隱藏，拿掉該 class 就會恢復（隱藏時類別固定為全部 24 種）。

網頁的「唸牌測驗」按「出一張牌」會送出 `game.flip`，`mcd/modules/say_check.py` 的 `SayCheck` 在 10 秒內（`config.json` 的 `say_check.window_s`）比對說出的牌名，每張牌輸出 `say.check` 事件：

| result | 意思 |
|---|---|
| `correct` | 唸出翻開的那張牌 |
| `wrong` | 唸成別張牌（每次都記錄，之後改口唸對仍會另記 `correct`） |
| `unrecognized` | 有說話但找不到任何牌名（例如 Whisper 把斑馬聽成白馬） |
| `no_answer` | 整個視窗都沒開口 |

否定句（「這不是大象」）和翻牌前說的話不算。

**時間**：語音事件的時間是**開始說話**的時間（`SpeechModule.segment` 從切句的起點樣本換算），不是 Whisper 辨識完的時間（晚 1–2 秒，電腦忙時更久）。牌名拿去比對**開始說話時正翻著的那張牌**；下一張翻開後，上一張還會再等 `say_check.late_s`（4 秒）收晚到的辨識結果，才記成 no_answer / unrecognized。`latency_s` = 翻牌到開始說話。以前用辨識完的時間，說完不到約 1.5 秒就翻下一張時，會把上一張的牌名拿去比下一張（記成 wrong），上一張記成 no_answer。下載「唸牌 CSV」得到 `say_check.csv`。

- 尚未做：和實體牌的 `timeline.csv` 對時。「唸對」的視窗長度與「唸成別張算不算錯」目前是預設值，尚未經研究設計確認。
- **未驗證**：真實 Whisper 辨識（開發環境抓不到模型）、網頁在真實瀏覽器的表現與麥克風擷取（只檢查了 JS 語法）。
  請先用 `--asr mock` 確認介面，再切真 Whisper；若辨識怪，先把 `model_size` 調成 `small`。
- 已知風險：Whisper 對 4–6 歲童音未驗證（提案已列為風險）；卡名目前是示範用，請改 `config.json`。
