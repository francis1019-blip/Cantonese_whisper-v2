# Changelog

## v2.0.5 (2026-11-30) — 修模型快取誤判、mps 壞檔案拖慢成批

預設模型保持 **large-v3** (用戶試過 large-v3-turbo，轉譯效果較差)。

### 改咗乜

1. **模型快取判斷改用完整資料夾名** (`is_model_cached`)
   - 舊版用「資料夾名包含模型名」比對：機入面淨係有 large-v3-turbo，
     都會話 large-v3「已快取，唔使重新下載」，跟住靜靜哋落 3.1 GB，
     下載大小同磁碟空間警告都唔出；small 亦會錯認 distil-small.en。
   - 新增 `model_repo_id()`：模型名 → Hugging Face repo (優先用
     faster-whisper 自己嘅對照表)，快取資料夾名一定要同
     `models--<owner>--<repo>` 完全一樣 (唔分大小寫) 先算。
2. **mps 遇到壞檔案唔再令成批餘下檔案改用 CPU** (`work`)
   - mps 任何錯誤都當 GPU 錯誤 (連壞檔案、格式唔支援都係)。舊版會將
     `cfg` 改做 cpu、換走 mps 模型，之後全部檔案都用 CPU，慢好多倍。
   - 新版：mps 出錯只係嗰個檔案用後備 CPU 模型 (`cpu_model`) 重試，
     mps 模型保留，下一個檔案照用 mps。用時記錄會顯示嗰個檔案實際用
     邊個裝置。
   - CUDA 行為不變：CUDA 錯誤通常係驅動 / 函式庫問題，餘下檔案照舊
     改用 CPU。
   - `transcribe_one` 新增 `device` 參數 (預設跟 `model_key`)。
3. **文件**
   - README：熱詞上限改返正確嘅 223 個 token (100 係詞庫正字嘅上限)；
     下載檔名改做 `v2.0.x`；test 數目更新做 194；講明冇 tkinter 嘅
     環境會有 6 個 self-test test 出錯。
   - Workflow 註解唔再寫死 test 數目同版本號。
   - `save_settings` 嘅註解改返同實際行為一致。
4. **Test**：新增 6 個 (快取誤判、snapshot 未完成、`model_repo_id`、
   mps 壞檔案、mps CPU 重試成功後返回 mps、CUDA 行為不變)；
   VERSION 檢查升做 2.0.5。

### 未驗證到嘅嘢

- 呢部 Linux VM 冇 Apple 晶片，mps 嘅改動只係用假模型測試過；
  真 Mac 上面一個壞檔案 + 幾個正常檔案一齊轉，先係真正驗證。

## v2.0.4 (2026-11-30) — 加 concurrency，中間嘅 push 唔再當失敗

v2.0.3 最終 run #13 (commit de8fe97) 已經全過：test、release、
Windows、macOS 全部 pass，self-test 同 zip 檢查都過埋，成功上架。
但係推 v2.0.3 嗰陣收到嘅失敗通知，係中間 #10 至 #12 嗰幾次 run：
每推一個檔案上 main，GitHub 就觸發一次完整 run，推到一半嗰陣
repo 未齊，嗰次 run 一定失敗，仲會每次都 send 失敗通知。

預設模型保持 **large-v3** (用戶試過 large-v3-turbo，轉譯效果較差)。

### 改咗乜

1. **Workflow 加 `concurrency`**
   - `group: build-app-${{ github.ref }}`，
     `cancel-in-progress: true`。
   - 之後逐個檔案推嗰陣，新 push 會取消緊跑緊嗰個舊 run (變成
     cancelled，唔係 failure，唔會 send 失敗通知)，淨係跑最新
     嗰次。程式本身、self-test、zip 檢查、build、release、macOS
     全部冇郁。
2. **Test**
   - `tests/test_selftest.py` 新增 workflow 檢查：一定要有
     `concurrency` 並且 `cancel-in-progress: true`；VERSION
     檢查升做 2.0.4。

### 未驗證到嘅嘢

- 呢部 Linux VM 冇 GitHub Actions，跑唔到真正嘅 concurrency 行為。
  下一個逐個檔案推嗰陣，中間嘅 run 應該顯示 cancelled 而唔係
  failure，先至係真正嘅驗證。

## v2.0.3 (2026-11-30) — 修 Windows「Verify zip contains the exe」誤判

GitHub Actions run #9 (v2.0.2，commit ca8c2ec)：test 過咗、macOS 過咗、
release 過咗，Windows 嘅 self-test 都過埋 (exit code 0，`SELF-TEST OK`，
全部 stage 都 OK)，證明 v2.0.2 嘅 `Start-Process -Wait` 修法係 work 嘅。
但係 Windows job 死喺下一步「Verify zip contains the exe」。

死因係嗰句檢查本身，唔係個 zip：個 zip 入面明明有
`CantoneseWhisper.exe` (7z listing 見到，9,760,158 bytes)，但係
`$listing` 係成 ~1,775 行嘅陣列，PowerShell 對陣列用 `-notmatch`
會返返所有唔啱嘅行，結果永遠係 truthy，於是無論如何都會 throw
「CantoneseWhisper.exe not found」。

預設模型保持 **large-v3** (用戶試過 large-v3-turbo，轉譯效果較差)。

### 改咗乜

1. **「Verify zip contains the exe」嗰句檢查改做 `-match`**
   - 舊：`if ($listing -notmatch "CantoneseWhisper\.exe") { throw … }`
     (對陣列永遠誤判)
   - 新：`if (-not ($listing -match "CantoneseWhisper\.exe")) { throw … }`
     (`-match` 對陣列會返返啱嘅行，冇先係空，先至 throw)。
   - 其餘 workflow 完全冇郁：self-test 嗰步、build、release、macOS
     (bash `grep`，唔受呢個 PowerShell 陣列問題影響) 全部不變。
   - 全個 workflow 搵過，冇第二個 `-notmatch` 用喺陣列上面。
2. **Test**
   - `tests/test_selftest.py` 新增 workflow 檢查：唔可以再有
     `$listing -notmatch` 呢個寫法，一定要用
     `-not ($listing -match "CantoneseWhisper\.exe")`；VERSION
     檢查升做 2.0.3。

### 未驗證到嘅嘢

- 呢部 Linux VM 冇 Windows，跑唔到真正嘅 PowerShell 7z 檢查。
  v2.0.3 嘅修法係針對 run #9 個 log 已經證實咗嘅死因 (exe 明明喺
  zip 入面，檢查句嘢自己誤判)，下一個 GitHub Actions run 先係
  真正嘅驗證。

## v2.0.2 (2026-11-30) — 修 Windows workflow 唔等 exe 跑完

GitHub Actions run #5 (v2.0.1，commit 982df25)：test 過咗、macOS 過咗、
release 過咗，淨係 Windows 喺「Self-test the packaged exe」嗰步失敗。
但係個 log 證明 self-test 本身係 **pass** 嘅：全部 STAGE 都係 OK，
最後有 `SELF-TEST OK`，tiny 模型載入同轉錄都成功，GUI 都開到。

死因係 workflow 嗰步，唔係個程式：個 exe 係 PyInstaller `--windowed`
打包嘅 GUI 程式，PowerShell 直接跑佢係唔會等佢跑完就即刻行下一步，
所以 exit code 係空白、`Test-Path` 檢查嗰陣 `self-test.txt` 仲未寫好，
於是就 throw 咗。macOS 嗰邊 bash 會等子程式跑完，所以無事。

預設模型保持 **large-v3** (用戶試過 large-v3-turbo，轉譯效果較差)。

### 改咗乜

1. **Windows self-test 嗰步改用 `Start-Process -Wait -PassThru`**
   - 等個 exe 真係跑完先檢查；exit code 由 `$proc.ExitCode` 攞，
     唔再靠 `$LASTEXITCODE` (對 `--windowed` GUI exe 嚟講係空白)。
   - stdout / stderr redirect 去暫存檔案再 `Get-Content` 印出嚟，
     STAGE 記錄唔會唔見。
   - exit code 係 `$null` 都當失敗，講明「did not report an exit code」。
   - 其餘檢查同 v2.0.1 一樣：先 `Test-Path`、非零 exit 就 throw、
     檔案唔見咗就 throw、一定要有 `SELF-TEST OK`。
   - macOS、build、release 嗰啲 job 完全冇郁。
2. **Test**
   - `tests/test_selftest.py` 新增 workflow 檢查：一定要有
     `Start-Process -Wait -PassThru`、`$proc.ExitCode`、
     `RedirectStandardOutput` / `RedirectStandardError`，而且唔可以
     再用 `$LASTEXITCODE`；VERSION 檢查升做 2.0.2。

### 未驗證到嘅嘢

- 呢部 Linux VM 冇 Windows，跑唔到真正嘅 `Start-Process` 同 Windows
  exe。v2.0.2 嘅修法係針對 run #5 個 log 已經證實咗嘅死因，下一個
  GitHub Actions run 先係真正嘅驗證。

## v2.0.1 (2026-11-30) — 修 Windows self-test 失敗

GitHub Actions run #1：test 過咗、macOS 過咗，淨係 Windows 喺
「Self-test the packaged exe」嗰步 4 秒就死，exit code 1。
exe 係未寫低 `self-test.txt` 就死咗，所以 workflow 只見到
`Get-Content` 搵唔到檔案，完全睇唔到真正死因。Build 嗰步本身
冇爛 (得兩個 warning，macOS 嗰邊都有同樣嘅)。

預設模型保持 **large-v3** (用戶試過 large-v3-turbo，轉譯效果較差)。

### 改咗乜

1. **self-test 逐個 stage 即刻寫 log，唔再等到最後先寫**
   - 每完成一個 stage (`imports` / `nobreak-words` / `tiny-model` /
     `gui` / `speech`) 就即刻寫檔兼寫去 stderr，之後就算硬 crash
     (native segfault，Python 捉唔到)，crash 之前嘅 stage 記錄都仲喺度。
   - 捉 `BaseException` 而唔係淨係 `Exception`，連 `SystemExit` /
     `KeyboardInterrupt` 都會留低記錄；最後一定喺 `finally` 再寫一次檔。
   - 寫唔到 `out_path` 嗰陣，試寫去 exe 隔籬嘅 `self-test-fallback.txt`。
2. **GUI 失敗唔再拖死成個 self-test**
   - 無畫面嘅 Windows runner 開唔到 Tk 視窗係預期之內：只要 tiny 模型
     轉錄嗰步已經過咗，GUI 失敗只係記做 `STAGE WARNING`，照樣出
     `SELF-TEST OK`。轉錄未過先至當失敗。
3. **Workflow 嗰步唔再假設個檔案一定存在**
   - Windows：先 `Test-Path`，檔案唔見咗就講明「output file was NOT
     created」，再即刻印 exit code，之後先 throw。加咗
     `HF_HUB_DISABLE_XET=1` 靜返個 hf_xet 警告 (打包版冇裝 hf_xet，
     用返普通 HTTP 下載，唔影響結果)。
   - macOS：同樣先檢查檔案存唔存在先 `cat`，邏輯不變。
4. **Test**
   - 新增 `tests/test_selftest.py`：逐 stage 寫檔、GUI 失敗照樣 OK、
     轉錄失敗留低記錄、寫唔到主檔案就用 fallback、workflow YAML 入面
     有 `Test-Path` 檢查同 `HF_HUB_DISABLE_XET`。

### 未驗證到嘅嘢

- 呢部 Linux VM 冇 Windows、冇 faster-whisper，跑唔到真實轉錄同
  Windows exe。v2.0.1 係令下次失敗嗰陣睇得到死因，唔係保證 Windows
  一定過——如果下次仲係死喺 `tiny-model` 嗰步，就係模型下載 / VAD /
  onnxruntime 嗰邊嘅問題，要再跟 log 修。

## v2.0 (2026-11-30) — 由 v1.7 另外開嘅新版本，舊 repo 完全唔郁

預設模型保持 **large-v3** (用戶試過 large-v3-turbo，轉譯效果較差，v2 唔改預設)。

### 改咗乜 (P0)

1. **CI + Windows smoke test**
   - 新增 `test` job：每次 push / PR 都自動跑晒啲 test，test 失敗唔會打包。
   - Workflow 而家喺 push 去 `main`、PR 同手動觸發都會跑，唔再淨係手動。
     PR 只跑 test，唔打包、唔掂 release。
   - Windows 打包後會跑 `CantoneseWhisper.exe --self-test --quick`
     (同 macOS 一樣)，冇 `SELF-TEST OK` 就當失敗，唔會上架。
   - 打包後檢查 zip 入面真係有 `CantoneseWhisper.exe`。
2. **Windows 打包補返 `--collect-all onnxruntime`**
   - macOS 本來已經有，Windows 漏咗，VAD (Silero，靠 onnxruntime)
     有機會喺 Windows 唔 work。v2 兩邊一致。
3. **模型下載講清楚，唔再得句「請耐心等候」**
   - 載入之前話俾用戶知：large-v3 約 3.1 GB、模型儲存喺邊
     (Hugging Face 快取，Windows：`%USERPROFILE%\.cache\huggingface\hub`)、
     磁碟剩餘幾多位、唔夠位會警告。
   - 已經下載過就唔使重新下載，會話俾用戶知。
   - 下載期間每 30 秒喺記錄區報一次等咗幾耐。
   - 老實講：faster-whisper 1.2.1 冇下載進度回呼，所以 v2 冇假裝有百分比，
     用等候提示代替。詳情請睇 README。
4. **打錯數字唔會 crash**
   - `save_settings()` 用 `_safe_int_var()`：每行最多字數 / Beam size /
     斷行浮動打錯字、清咗格，都用返預設值並夾喺範圍內。
   - 語言揀唔到都用返廣東話，唔會 KeyError。
   - 關閉程式之前會儲存設定 (轉錄緊嗰陣除外)。
   - `settings.json` 寫入失敗唔再靜靜哋吞咗：記錄區會有警告，
     話俾用戶知下次啟動會用返預設值。
5. **一個壞檔案唔拖死成批**
   - `work()` 入面每個檔案出錯都記低、跳過、繼續下一個，
     最後會講完成幾多個、失敗幾多個同邊啲檔案失敗。
     GPU 出錯先試一次 CPU 重試，重試都失敗先跳過。
6. **最終 SRT / TXT 用 atomic 寫入**
   - 之前只有 `.partial.srt` 係 atomic，最終 `.srt` 同 `.txt` 唔係。
     v2 兩個都先寫 `.tmp` 再取代，唔會留低寫到一半嘅檔案。
   - TXT 寫入失敗唔會當成成個檔案失敗 (SRT 已經寫好，只係記錄返個錯誤)。
7. **`fix_overlaps()` 真係唔重疊**
   - v1.7 嗰版：零長度段加 0.2 秒之後唔檢查，有機會又同下一段重疊
     (例如 `[[0, 0], [0.1, 0.2]]` 會變成 `[0, 0.2]`，同下一段重疊)。
   - v2：加完之後再檢查，唔可以超過下一段嘅開始時間。
     `tests/test_output_safety.py` 入面鎖死舊行為嘅 test 已經更新，
     並加咗新 test 覆蓋呢個情況 (見下面)。
8. **Pin 依賴 + 寫 README**
   - 新增 `requirements.txt`：`faster-whisper==1.2.1`、
     `opencc-python-reimplemented==0.1.7`、`pyinstaller==6.22.3`
     (2026-11-30 核實過 PyPI 有呢啲版)。
   - Workflow Windows / macOS / CI 全部改用 `requirements.txt` 安裝，
     GPU 嗰啲 NVIDIA 套件繼續喺 Windows job 另外裝。
   - 新增 `README.md`：下載、第一次下載模型、CPU/GPU、用法、
     提示詞/熱詞、詞庫/智能斷行、測試、打包、疑難排解。

### Test

- 168 個 → **176 個**，全部 pass (3 個 skip，同 v1.7 一樣，係 opencc 相關)。
- 新增：
  - `test_fix_overlaps_v2_zero_duration_does_not_recreate_overlap`、
    `test_fix_overlaps_never_overlaps`
  - `test_one_bad_file_does_not_abort_batch_v2`
  - `ModelDownload` (5 個)：模型體積、快取位置、已快取檢查、
    下載提示、數字格輸入驗證。

### 冇改嘅嘢 (留返下次)

- 預設提示詞仲係新聞口吻；冇拖放、冇檔案清單、冇「開輸出資料夾」掣；
  冇輸出資料夾選擇；`resilient_transcribe` 只係 mps 先用；
  Release 嗰邊 `target == 'all'` 嗰陣會先刪走舊 release (workflow 入面
  已經加咗警告註解)。呢啲喺 v1.7 review 入面係 P1，v2 集中先改 P0。
