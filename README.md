# CantoneseWhisper v2 — 廣東話字幕轉錄工具

離線語音轉文字工具：揀個音訊 / 影片檔，轉做 SRT 字幕 (可選同時出 TXT)。
用 faster-whisper，預設廣東話 (`yue`)，轉做繁體中文 (香港字形)，可以自訂
每行最多字數、提示詞、熱詞、自訂詞庫，支援智能斷行。

> v2 係由 v1.7 另外開嘅新版本，舊 repo 完全唔郁。
> 預設模型保持 **large-v3** (用戶試過 large-v3-turbo，轉譯效果較差，所以 v2 唔改)。
> v2 改動一覽請睇 [CHANGELOG.md](CHANGELOG.md)。

## 下載 (一般用戶，唔使裝 Python)

1. 去 GitHub Releases 下載最新版：
   - Windows：`CantoneseWhisper-windows-v2.0.x.zip` (例如 `…-v2.0.5.zip`)，
     解壓後雙擊入面嘅 `CantoneseWhisper.exe`。
   - macOS (Apple 晶片)：`CantoneseWhisper-macos-arm64-v2.0.x.zip`，解壓後第一次
     要喺 Terminal 行一次
     `xattr -cr ~/Downloads/CantoneseWhisper.app` 同
     `codesign --force --deep --sign - ~/Downloads/CantoneseWhisper.app`，
     之後就可以雙擊。
2. **唔好淨係抄個 exe 出嚟**：Windows 版要成個 `CantoneseWhisper` 資料夾
   一齊搬，入面嘅 `nobreak_words.txt` / `glossary_example.txt` 係智能斷行
   同詞庫要用嘅詞表，抄漏咗會靜靜哋降級。

## 第一次使用：下載模型 (約 3.1 GB)

預設模型 `large-v3` 第一次使用要下載約 **3.1 GB**，請預留時間同磁碟空間，
下載期間進度條會停喺 0%，程式每 30 秒會喺記錄區報一次「仍在載入…」，
等你知佢未死機，請勿關閉程式。

- 模型會儲存喺 Hugging Face 快取，唔係程式隔籬：
  - Windows：`%USERPROFILE%\.cache\huggingface\hub`
  - macOS / Linux：`~/.cache/huggingface/hub`
- 下載完成後可以離線使用，音訊唔會上傳。
- 搬去第二部機 / USB 要重新下載過；想改快取位置可以設定
  `HF_HUB_CACHE` 環境變數 (改之前要先刪走舊快取，否則會下載多次)。
- 其他模型大約體積：large-v3-turbo 約 1.6 GB、medium 約 1.5 GB、
  small 約 0.5 GB、base 約 0.15 GB。模型越細越快，但轉譯效果越差。

## CPU 定 GPU

- 有 NVIDIA 顯示卡 (Windows)：「運算裝置」揀 `auto`，程式會自動用 CUDA
  (`float16`)，快好多。GPU 載入失敗會自動改用 CPU 繼續。
- 冇顯示卡：用 CPU (`int8`)，large-v3 會慢好多，長錄音請預留時間，
  或者改用 `medium` / `small` 試下效果。
- Apple 晶片 Mac：`auto` 會用 MPS (實驗性質)，途中出錯會自動交畀 CPU
  處理出事嗰段。成個檔案都轉唔到嘅話，只係嗰個檔案改用 CPU 重試，
  下一個檔案照用 MPS。

## 用法

1. 撳「選擇檔案…」，可以一次揀多個音訊 / 影片檔
   (wav、mp3、m4a、aac、flac、mp4、mov、mxf、mkv、avi、webm)。
   解碼靠 PyAV (faster-whisper 自帶)，唔使另外裝 ffmpeg。
2. 揀模型、語言、每行最多字數、Beam size，仲可以揀
   移除標點、轉繁體、VAD 靜音過濾、同時輸出 TXT。
3. 撳「開始轉錄」。中途可以撳「停止」，已轉錄嘅部分會儲存為
   `.partial.srt`。
4. 完成後輸出會寫喺原檔隔籬，同名 `.srt` (例如 `訪問.mp4` →
   `訪問.srt`)。如果同名檔案已經存在，程式會問你覆寫定係另存新檔名
   (`xxx_2.srt`)。

### 提示詞 / 熱詞

- **提示詞**只影響開頭，寫成自然句子 (例如「各位觀眾晚上好，歡迎收看新聞。」)，
  唔好寫指令 (例如「請用繁體中文書寫」)。
- **熱詞**每段都生效，只放人名、地名等專有名詞，用空格分隔。
  熱詞太長 (超過 223 個 token) 會被模型截走，程式會警告你。
  (自訂詞庫正字加入熱詞嗰陣，正字部分另外最多用 100 個 token。)
- 程式會偵測提示詞 / 熱詞有冇洩漏入字幕 (只警告，唔會改輸出)，
  警告會寫喺 `.warnings.txt`。

### 自訂詞庫 / 智能斷行

- 自訂詞庫 (`錯字=正字`，每行一個)：勾「使用自訂詞庫」再揀個詞庫檔，
  格式例子請睇 `glossary_example.txt`。正字可以選擇性加入熱詞。
- 智能斷行：勾選之後會用 `nobreak_words.txt` 入面嘅不可拆詞
  (人名、官職、部門名等)，唔會喺詞中間斷行；每行最多字數可以有 ±1 字浮動。
  詞表可以自己改，改完唔會被程式覆寫。

## 自己由 source code 執行 (開發者)

需要 Python 3.11：

```bat
pip install -r requirements.txt
python cantonese_whisper_gui.py
```

GPU (Windows) 另外要裝：

```bat
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

## 測試

唔使 GPU / 模型都可以跑 (用假模型)：

```bat
python -m unittest discover -s tests -v
```

v2 有 194 個 test (v1.7 係 168 個)，新增嘅包括 `fix_overlaps` 零長度
重疊修正、一個壞檔案唔拖死成批、模型下載資訊同數字格輸入驗證、
模型快取判斷、mps 出錯唔會令成批改用 CPU。
冇 tkinter 嘅環境 (例如部分 Linux) 會有 6 個 self-test 嘅 test 出錯，
GitHub Actions 有 tkinter，唔受影響。

## 打包 (GitHub Actions)

Workflow 喺 `.github/workflows/build-windows-exe.yml`：

- 每次 push / PR 都會自動跑晒啲 test，test 失敗唔會打包。
- push 去 `main`：test 過咗就自動打包 Windows + macOS，上傳去 Releases。
- PR：只跑 test，唔打包、唔掂 release。
- 手動觸發：Actions → Build app → Run workflow，可以揀只打包其中一個平台。
- Windows 同 macOS 打包後都會跑 `--self-test` (tiny 模型轉錄 3 秒靜音 +
  確認介面開得到)，冇 `SELF-TEST OK` 就當失敗，唔會上架。
  Windows 嗰邊亦會檢查 zip 入面真係有 `CantoneseWhisper.exe`。

## 疑難排解

| 問題 | 可能原因 / 點做 |
|---|---|
| 第一次載入模型等好耐，進度條唔郁 | 正常：large-v3 要下載約 3.1 GB。等記錄區每 30 秒嘅提示，唔好關閉。檢查網絡同磁碟空間。 |
| `出錯：…`，某個檔案轉唔到 | v2 會跳過呢個檔案繼續轉下一個，記錄區會寫低邊個檔案失敗。檢查個檔案係咪損壞 / 格式唔支援。 |
| 打錯每行字數 / Beam size 會唔會 crash | v2 唔會：打錯字 / 清咗格會用返預設值 (每行 18 字、Beam 5)。 |
| 改咗設定，關閉程式之後唔見咗 | v2 關閉之前會儲存設定 (轉錄緊嗰陣除外)。如果設定檔資料夾係唯讀，記錄區會有警告。 |
| 喺 Windows 用 GPU 出錯 | 檢查 NVIDIA 驅動同 CUDA 函式庫；程式會自動改用 CPU 繼續，慢啲但轉得到。 |
| 字幕時間重疊 | v2 已修正零長度段嘅重疊問題。如果仲見到，請將個 `.srt` 同原檔一齊報上嚟。 |
| 模型下載失敗 / 磁碟滿 | 清理磁碟空間 (模型要約 3.1 GB，建議預留多 1 GB)，再重新開始。 |
| 提示詞洩漏警告成日出現 | 真新聞錄音用新聞口吻提示詞係會觸發警告，係預期之內；唔係新聞請改用通用提示詞或留空。 |

## 檔案一覽

- `cantonese_whisper_gui.py` — 主程式 (Tkinter GUI + 轉錄)
- `requirements.txt` — 已 pin 嘅依賴版本
- `nobreak_words.txt` — 智能斷行用嘅不可拆詞
- `glossary_example.txt` — 自訂詞庫格式例子
- `tests/` — 194 個 test
- `.github/workflows/build-windows-exe.yml` — CI + 打包 workflow
