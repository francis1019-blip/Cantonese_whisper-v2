"""
廣東話字幕轉錄工具 (類似 Whisper Desktop，但可自訂設定)

安裝 (只需一次):
    pip install -r requirements.txt

執行:
    python cantonese_whisper_gui.py

特點:
  - 離線運行 (模型下載後，音訊不會上傳)
  - 可揀模型 (內置名稱 / 本機 CTranslate2 模型資料夾 / Hugging Face repo)
  - 可設定每行最多字數，優先喺標點位斷行
  - 可轉繁體 (香港字形)、移除標點、自訂提示詞
  - 自訂詞庫 (錯字=正字)，修正同音字錯誤
  - 提示詞 / 熱詞分開設定，並偵測提示詞洩漏 (只警告)
  - 唔會無聲覆寫現有字幕；可以中途停止，已轉錄部分會保存
  - 設定自動儲存喺 settings.json

注意：預設模型 large-v3 第一次使用要下載約 3.1 GB，模型會儲存喺
Hugging Face 快取 (Windows：%USERPROFILE%\\.cache\\huggingface\\hub)，
下載完成後可以離線使用，搬去第二部機要重新下載。
"""
import json
import math
import os
import queue
import re
import shutil
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import sys

BUNDLED_FILES = ("nobreak_words.txt", "glossary_example.txt")   # 隨程式附送、用戶可以改嘅詞表


def app_dirs(platform=None, frozen=None, executable=None, meipass=None, home=None, script=None):
    """回傳 (exe_dir, base, resource_dir)。
    exe_dir：程式本身所在資料夾。
    base：放 settings.json 同詞表嘅資料夾 (相對路徑都以佢為準)。
    resource_dir：隨程式附送嘅檔案所在位置。
    Windows / 直接用 python 執行：三個都係程式所在資料夾 (同以前一樣)。
    macOS 打包版 (.app)：app 入面唔可以寫檔，所以 base 改為
    ~/Library/Application Support/CantoneseWhisper，附送檔案喺 app 嘅資源資料夾。"""
    platform = sys.platform if platform is None else platform
    frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    executable = sys.executable if executable is None else executable
    meipass = getattr(sys, "_MEIPASS", "") if meipass is None else meipass
    script = os.path.abspath(__file__) if script is None else script
    exe_dir = os.path.dirname(executable) if frozen else os.path.dirname(script)
    if platform == "darwin" and frozen:
        home = os.path.expanduser("~") if home is None else home
        return exe_dir, os.path.join(home, "Library", "Application Support", "CantoneseWhisper"), meipass or exe_dir
    return exe_dir, exe_dir, exe_dir


_EXE_DIR, _BASE, _RESOURCE_DIR = app_dirs()
SETTINGS_FILE = os.path.join(_BASE, "settings.json")


def seed_user_files(base=None, resource_dir=None, names=BUNDLED_FILES):
    """macOS 打包版：第一次執行時將附送嘅詞表抄去用戶資料夾 (已經存在嘅唔會覆寫)。
    base 同 resource_dir 一樣 (Windows / python 直接執行) 就乜都唔做。回傳抄咗嘅檔名。"""
    base = _BASE if base is None else base
    resource_dir = _RESOURCE_DIR if resource_dir is None else resource_dir
    copied = []
    if os.path.normcase(os.path.abspath(base)) == os.path.normcase(os.path.abspath(resource_dir)):
        return copied
    import shutil
    try:
        os.makedirs(base, exist_ok=True)
    except OSError:
        return copied
    for name in names:
        src, dst = os.path.join(resource_dir, name), os.path.join(base, name)
        if os.path.exists(src) and not os.path.exists(dst):
            try:
                shutil.copyfile(src, dst)
                copied.append(name)
            except OSError:
                pass
    return copied


def setup_cuda_paths():
    """Windows：將打包咗嘅 NVIDIA cuBLAS / cuDNN DLL 加入搜尋路徑，令 GPU 模式搵到呢啲檔案。"""
    if sys.platform != "win32":
        return
    roots = [os.path.join(_EXE_DIR, "_internal"), _EXE_DIR, getattr(sys, "_MEIPASS", "")]
    try:
        import nvidia  # pip 安裝嘅 nvidia-* 套件 (非打包環境)
        roots += list(nvidia.__path__)
    except Exception:
        pass
    found = []
    for r in roots:
        if not r:
            continue
        nv = r if os.path.basename(r) == "nvidia" else os.path.join(r, "nvidia")
        if os.path.isdir(nv):
            for sub in os.listdir(nv):
                d = os.path.join(nv, sub, "bin")
                if os.path.isdir(d) and d not in found:
                    found.append(d)
    for d in found:
        try:
            os.add_dll_directory(d)
        except Exception:
            pass
    if found:
        os.environ["PATH"] = os.pathsep.join(found) + os.pathsep + os.environ.get("PATH", "")


setup_cuda_paths()


def is_cuda_error(ex):
    m = str(ex).lower()
    return any(k in m for k in ("cublas", "cudnn", "cuda", "cufft"))


def is_gpu_error(ex, device):
    """出錯之後值唔值得改用 CPU 重試。cuda：同以前一樣，只睇錯誤訊息；
    mps (Apple 晶片，實驗性質)：任何錯誤都改用 CPU 再試一次。"""
    if device == "mps":
        return True
    return is_cuda_error(ex)


def device_choices(platform=None):
    """「運算裝置」選單。macOS 冇 CUDA，改為提供 mps (Apple 晶片 GPU，實驗性質)；
    喺 Apple 晶片嘅 Mac，auto 會自動用 mps (出錯會改用 CPU 重試)。"""
    platform = sys.platform if platform is None else platform
    return ["auto", "cpu", "mps"] if platform == "darwin" else ["auto", "cpu", "cuda"]


def pick_auto_device(cuda_count, mps_count):
    """「auto」實際用邊個裝置：有 NVIDIA 顯示卡用 cuda；Apple 晶片用 mps；否則 cpu。"""
    if cuda_count > 0:
        return "cuda"
    if mps_count > 0:
        return "mps"
    return "cpu"


def auto_device():
    try:
        import ctranslate2
    except Exception:
        return "cpu"
    try:
        cuda = ctranslate2.get_cuda_device_count()
    except Exception:
        cuda = 0
    mps = 0
    if sys.platform == "darwin":            # mps 只喺 Apple 晶片嘅 Mac 先有
        try:
            mps = ctranslate2.get_mps_device_count()
        except Exception:
            mps = 0
    return pick_auto_device(cuda, mps)


def compute_candidates(device):
    """每種裝置依次嘗試嘅運算精度。cuda / cpu 同以前一樣只得一個。"""
    if device == "cuda":
        return ["float16"]
    if device == "mps":
        return ["float16", "float32"]
    return ["int8"]

VERSION = "2.0.5"

DEFAULTS = {
    "model": "large-v3",
    "language": "yue",
    "device": "auto",
    "max_chars": 18,
    "theme": "light",
    "strip_punct": True,
    "to_traditional": True,
    "vad": True,
    "beam_size": 5,
    "prompt": "各位觀眾晚上好，歡迎收看新聞。",   # 自然句子 (唔好寫指令)，只影響開頭
    "save_txt": False,
    "last_dir": "",
    "smart_linebreak": False,
    "nobreak_dict": "nobreak_words.txt",   # 相對路徑 = 程式所在資料夾
    "linebreak_tolerance": 1,
    "use_glossary": False,                 # 自訂詞庫 (錯字=正字)，預設唔用
    "glossary_path": "",
    "glossary_hotwords": False,            # 正字加入熱詞 (hotwords)，預設唔用
    "separate_hotwords": True,             # 提示詞只做 initial_prompt；熱詞框先做 hotwords
    "hotwords": "",                        # 熱詞：只放專有名詞，用空格分隔
    "leak_check": True,                    # 偵測提示詞 / 熱詞洩漏 (只警告，唔改輸出)
}

STRONG = set("，。？！、；：,.?!;:…")          # 優先斷行位
SENT_END = set("。？！.?!")                    # 句號位，唔會同下一句合併
STRIP = STRONG | set("「」『』“”‘’()（）《》〈〉【】[]—～~")

MODEL_CHOICES = ["large-v3", "large-v3-turbo", "medium", "small", "base"]

# 模型大約下載體積 (GB，CTranslate2 格式，僅供參考)。
# 預設保持 large-v3：用戶試過 large-v3-turbo 轉譯效果較差，v2 唔會改預設。
MODEL_SIZES_GB = {
    "large-v3": 3.1,
    "large-v3-turbo": 1.6,
    "medium": 1.5,
    "small": 0.5,
    "base": 0.15,
    "tiny": 0.08,
}


def model_size_gb(name):
    """已知模型嘅大約下載體積 (GB)，自訂模型 / Hugging Face repo 回傳 None。"""
    return MODEL_SIZES_GB.get(name)


def hf_cache_dir():
    """faster-whisper / Hugging Face 下載模型嘅快取資料夾。
    可以用 HF_HUB_CACHE 或 HF_HOME 環境變數改位 (但唔會跟住 exe 搬)。"""
    hub = os.environ.get("HF_HUB_CACHE")
    if hub:
        return hub
    home = os.environ.get("HF_HOME")
    if home:
        return os.path.join(home, "hub")
    return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")


# faster-whisper 內置模型名 → Hugging Face repo (faster_whisper.utils._MODELS 攞唔到時用)。
_BUILTIN_REPO_OVERRIDES = {
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


def model_repo_id(model):
    """模型名 → Hugging Face repo id。有「/」就當係 repo id 原樣用；
    內置名稱優先跟 faster-whisper 自己嘅對照表，攞唔到就用已知規則。"""
    if "/" in model:
        return model
    try:
        from faster_whisper.utils import _MODELS
        repo = _MODELS.get(model)
        if repo:
            return repo
    except Exception:
        pass
    if model in _BUILTIN_REPO_OVERRIDES:
        return _BUILTIN_REPO_OVERRIDES[model]
    if model.startswith("distil-"):
        return "Systran/faster-distil-whisper-" + model[len("distil-"):]
    return "Systran/faster-whisper-" + model


def is_model_cached(model, cache=None):
    """模型係咪已經喺本機快取 (快取入面有冇對應 repo 嘅資料夾，而且有 snapshot)。
    本機資料夾模型一定當作已快取。
    v2.0.5 修正：以前用「資料夾名包含模型名」比對，large-v3 會錯認
    large-v3-turbo 嘅快取、small 會錯認 distil-small.en，結果話「唔使下載」
    但其實要落 3.1 GB。而家一定要資料夾名同 repo 完全一樣 (唔分大小寫)。"""
    if not model:
        return False
    if os.path.isdir(model):
        return True
    cache = cache or hf_cache_dir()
    if not os.path.isdir(cache):
        return False
    wanted = "models--" + model_repo_id(model).replace("/", "--").lower()
    try:
        for name in os.listdir(cache):
            if name.lower() == wanted:
                snap = os.path.join(cache, name, "snapshots")
                if os.path.isdir(snap) and os.listdir(snap):
                    return True
    except OSError:
        return False
    return False


def free_space_gb(path):
    """path 所在磁碟嘅剩餘空間 (GB)，讀唔到回傳 None。"""
    try:
        return shutil.disk_usage(path).free / (1024 ** 3)
    except OSError:
        return None


def announce_model_download(cfg, say, cache=None):
    """載入模型之前話俾用戶知：要下載幾大、去邊度、仲有幾多位。
    回傳 True = 已快取，唔使下載。只係記錄訊息，唔會阻住載入。
    faster-whisper 1.2.1 冇提供下載進度回呼，所以 v2 用「等候提示」
    (load_model 入面每 30 秒報一次) 代替真實百分比，唔會假裝有進度。"""
    model = cfg.get("model", "")
    if os.path.isdir(model):
        if say:
            say(f"模型：使用本機資料夾 {model}，唔使下載")
        return True
    size = model_size_gb(model)
    cache_dir = cache or hf_cache_dir()
    cached = is_model_cached(model, cache_dir)
    if cached:
        if say:
            say(f"模型 {model} 已喺本機快取，唔使重新下載")
        return True
    if say:
        size_txt = f"約 {size} GB" if size else "體積未知"
        say(f"模型 {model} 第一次使用要下載 {size_txt}，請勿關閉程式")
        say(f"模型會儲存喺 {cache_dir}，下載完成後可以離線使用")
        free = free_space_gb(cache_dir if os.path.isdir(cache_dir) else os.path.expanduser("~"))
        if free is not None:
            say(f"磁碟剩餘空間約 {free:.1f} GB")
            if size and free < size + 1.0:
                say(f"⚠ 磁碟空間可能唔夠下載 {model}（需要約 {size} GB），請先清理空間")
    return False
THEMES = {
    "light": dict(bg="#f0f2f4", fg="#1b2733", field="#ffffff", btn="#e1e6ea", sel="#bcdbe8",
                  accent="#0b6b8a", line="#b9c3cb", muted="#7b8791"),
    "dark": dict(bg="#1d2328", fg="#e6edf3", field="#2a3138", btn="#323b43", sel="#2f6f88",
                 accent="#62b8d6", line="#46515b", muted="#8896a3"),
}
THEME_LABELS = {"淺色": "light", "深色": "dark"}
LANG_CHOICES = {"廣東話 (yue)": "yue", "中文 (zh)": "zh", "自動偵測": None, "英文 (en)": "en"}


# ---------------------------------------------------------------- 字幕斷行
def is_ascii_alnum(c):
    return c.isascii() and c.isalnum()


def visible(ch):
    c = ch["c"]
    return not c.isspace() and c not in STRIP


def count_vis(items):
    return sum(1 for x in items if visible(x))


def hard_split(items, max_chars):
    """一個子句太長 → 平均分成幾行，盡量唔切開英文/數字。"""
    n = count_vis(items)
    parts = math.ceil(n / max_chars)
    target = math.ceil(n / parts)
    lines, cur, seen = [], [], 0
    for i, it in enumerate(items):
        cur.append(it)
        if visible(it):
            seen += 1
        if seen >= target and len(lines) < parts - 1:
            nxt = items[i + 1] if i + 1 < len(items) else None
            # 避免切開英文字 / 數字
            if nxt and is_ascii_alnum(it["c"]) and is_ascii_alnum(nxt["c"]):
                continue
            lines.append(cur)
            cur, seen = [], 0
    if cur:
        lines.append(cur)
    return lines


def split_lines(chars, max_chars):
    clauses, cur = [], []
    for ch in chars:
        cur.append(ch)
        if ch["c"] in STRONG:
            clauses.append(cur)
            cur = []
    if cur:
        clauses.append(cur)

    lines, buf = [], []

    def flush():
        nonlocal buf
        if buf:
            lines.append(buf)
        buf = []

    for cl in clauses:
        n = count_vis(cl)
        if n == 0:
            buf += cl
            continue
        if n > max_chars:
            flush()
            lines.extend(hard_split(cl, max_chars))
            continue
        can_merge = buf and buf[-1]["c"] not in SENT_END and count_vis(buf) + n <= max_chars
        if can_merge:
            buf += cl
        else:
            flush()
            buf = list(cl)
    flush()
    return lines


# ---------------------------------------------------------------- 智能斷行 (不拆詞)
# 只喺勾選「智能斷行」時使用；冇勾選時完全行返上面原本嘅 split_lines。
NO_LINE_START = set("咗嘅哋啦喎㗎囉嘛噃喇吖")      # 粵語助詞，唔放喺行首


def load_nobreak_words(path, converter=None):
    """讀取不可拆詞表：UTF-8 純文字，每行一詞，# 開頭為註解，少於 2 字嘅詞略過。
    檔案唔存在會拋出 OSError，由呼叫者決定點處理。"""
    words = set()
    with open(path, encoding="utf-8-sig") as f:
        for raw in f:
            w = "".join(raw.split())
            if not w or w.startswith("#"):
                continue
            for v in {w, converter(w) if converter else w}:
                if len(v) >= 2:
                    words.add(v)
    return words


def _cut_flags(items, vis_idx, words):
    """回傳 (ascii_bad, soft_bad)：位置 k (喺第 k 個可見字之後斷) 係咪唔應該斷。
    ascii_bad = 會切開英文/數字；soft_bad = 會拆開詞表內嘅詞，或令助詞落喺行首。"""
    n = len(vis_idx)
    ascii_bad = [False] * (n + 1)
    soft_bad = [False] * (n + 1)
    for k in range(1, n):
        i = vis_idx[k - 1]
        nxt = items[i + 1] if i + 1 < len(items) else None
        if nxt and is_ascii_alnum(items[i]["c"]) and is_ascii_alnum(nxt["c"]):
            ascii_bad[k] = True
        if items[vis_idx[k]]["c"] in NO_LINE_START:
            soft_bad[k] = True
    if words:
        s = "".join(items[i]["c"] for i in vis_idx)
        longest = max(len(w) for w in words)
        for a in range(n):
            for ln in range(2, min(longest, n - a) + 1):
                if s[a:a + ln] in words:
                    for k in range(a + 1, a + ln):
                        soft_bad[k] = True
    return ascii_bad, soft_bad


def smart_hard_split(items, max_chars, words=(), tolerance=1):
    """同 hard_split 一樣分成 ceil(n/max_chars) 行，但斷點可以喺理想位置 ±tolerance 字內移動，
    以避免拆開詞語。保證每行可見字數 ≤ max_chars + tolerance。"""
    vis_idx = [i for i, it in enumerate(items) if visible(it)]
    n = len(vis_idx)
    parts = math.ceil(n / max_chars)
    cap = max_chars + tolerance
    ascii_bad, soft_bad = _cut_flags(items, vis_idx, words)

    cuts, start, left = [], 0, parts
    while left > 1:
        rem = n - start
        ideal = start + math.ceil(rem / left)

        def ok(k):
            # 呢行唔可以超過 cap，餘下嘅字亦要放得落餘下嘅行數
            return 1 <= k - start <= cap and 0 < n - k <= (left - 1) * cap

        window = sorted(range(ideal - tolerance, ideal + tolerance + 1), key=lambda k: (abs(k - ideal), k))
        window = [k for k in window if ok(k)]
        choice = next((k for k in window if not ascii_bad[k] and not soft_bad[k]), None)
        if choice is None:
            choice = next((k for k in window if not ascii_bad[k]), ideal)
        cuts.append(choice)
        start, left = choice, left - 1

    lines, prev = [], 0
    for k in cuts:
        end = vis_idx[k - 1] + 1          # 喺第 k 個可見字之後斷
        lines.append(items[prev:end])
        prev = end
    lines.append(items[prev:])
    return [ln for ln in lines if ln]


def smart_split_lines(chars, max_chars, words=(), tolerance=1):
    """同 split_lines 一樣嘅子句合併規則，只係太長嘅子句改用 smart_hard_split。"""
    clauses, cur = [], []
    for ch in chars:
        cur.append(ch)
        if ch["c"] in STRONG:
            clauses.append(cur)
            cur = []
    if cur:
        clauses.append(cur)

    lines, buf = [], []

    def flush():
        nonlocal buf
        if buf:
            lines.append(buf)
        buf = []

    for cl in clauses:
        n = count_vis(cl)
        if n == 0:
            buf += cl
            continue
        if n > max_chars:
            flush()
            lines.extend(smart_hard_split(cl, max_chars, words, tolerance))
            continue
        can_merge = buf and buf[-1]["c"] not in SENT_END and count_vis(buf) + n <= max_chars
        if can_merge:
            buf += cl
        else:
            flush()
            buf = list(cl)
    flush()
    return lines


def resolve_path(p):
    return p if not p or os.path.isabs(p) else os.path.join(_BASE, p)


def make_line_splitter(cfg, converter=None, log=None, extra_words=()):
    """按設定揀斷行方法。冇勾選智能斷行 → 原本嘅 split_lines，行為完全不變。
    extra_words：額外嘅不可拆詞 (例如自訂詞庫嘅正字)，只喺智能斷行時使用。"""
    max_chars = cfg["max_chars"]
    if not cfg.get("smart_linebreak"):
        return lambda chars: split_lines(chars, max_chars)
    try:
        tol = min(2, max(0, int(cfg.get("linebreak_tolerance", 1))))
    except (TypeError, ValueError):
        tol = 1
    words = set()
    path = resolve_path(cfg.get("nobreak_dict", ""))
    if path:
        try:
            words = load_nobreak_words(path, converter)
            if log:
                log(f"智能斷行：已載入 {len(words)} 個不可拆詞 ({os.path.basename(path)})，浮動 {tol} 字")
        except OSError as ex:
            if log:
                log(f"智能斷行：讀取詞表失敗 ({ex})，只使用助詞規則")
    extra = {"".join(w.split()) for w in extra_words} - words
    extra = {w for w in extra if len(w) >= 2}
    if extra:
        words = words | extra
        if log:
            log(f"智能斷行：另加 {len(extra)} 個詞庫正字為不可拆詞")
    return lambda chars: smart_split_lines(chars, max_chars, words, tol)


# ---------------------------------------------------------------- 替換對照表 (自訂詞庫；日後亦可用於口語轉書面語)
# 喺 OpenCC 轉換之後、斷行之前，對整段逐字資料 (segment_to_chars 嘅輸出) 做替換：
#   - 由左至右掃描，每個位置先試最長嘅錯字；替換出嚟嘅正字唔會再被掃描 (唔會連鎖替換)
#   - 比對時忽略中文字之間嘅空格 (Whisper 嘅 word 前面成日有空格)，所以跨越兩個 word 都配對到
#   - 英文：唔分大小寫，但要成個字配對 (前後唔可以係英文字母/數字)；輸出一律用對照表寫嘅正字
#   - 時間碼：錯字原本佔用嘅時間平均分畀正字每個字，前後嘅字完全唔郁，所以唔會倒退或者重疊
def _fold(c):
    return c.lower() if c.isascii() else c


def _norm_key(s):
    """對照表嘅 key：連續空白變一個空格；英文轉細楷 (唔分大小寫)。"""
    return "".join(_fold(c) for c in " ".join(s.split()))


class ReplaceTable:
    def __init__(self, name="詞庫"):
        self.name = name
        self.rules = {}          # norm key -> (錯字原文, 正字)
        self.by_first = {}       # 第一個字 -> [norm key, …] (長嘅排先)

    def __len__(self):
        return len(self.rules)

    def add(self, key, wrong, right):
        """key：錯字 (或者佢經 OpenCC 轉換後嘅寫法)；wrong：用嚟顯示次數嘅原文。"""
        self.rules[_norm_key(key)] = (wrong, right)
        self.by_first = {}

    def _index(self):
        if not self.by_first:
            for k in self.rules:
                self.by_first.setdefault(k[0], []).append(k)
            for lst in self.by_first.values():
                lst.sort(key=lambda k: (-len(k), k))
        return self.by_first

    def targets(self):
        """所有正字 (依檔案次序，不重複)。"""
        return list(dict.fromkeys(r for _, r in self.rules.values()))


def load_replacements(path, converter=None, warn=None, name="詞庫"):
    """讀取對照表：UTF-8 (接受 BOM)，每行「錯字=正字」，空行同 # 開頭嘅行略過。
    錯字會另外經 converter (OpenCC) 轉一次，兩種寫法都收錄；正字照原文輸出。
    檔案唔存在會拋出 OSError，由呼叫者決定點處理。"""
    warn = warn or (lambda m: None)
    table = ReplaceTable(name)
    seen = {}                    # norm key -> 行號
    with open(path, encoding="utf-8-sig") as f:
        for no, raw in enumerate(f, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                warn(f"{name}第 {no} 行冇「=」，已略過：{line}")
                continue
            wrong, right = (p.strip() for p in line.split("=", 1))
            if not wrong:
                warn(f"{name}第 {no} 行錯字係空嘅，已略過：{line}")
                continue
            if not right:
                warn(f"{name}第 {no} 行正字留空 (暫時唔支援刪除)，已略過：{line}")
                continue
            if wrong == right:
                warn(f"{name}第 {no} 行錯字同正字一樣，已略過：{line}")
                continue
            variants = [wrong]
            if converter:
                variants.append(converter(wrong))
            for v in dict.fromkeys(variants):
                k = _norm_key(v)
                if not k:
                    continue
                if k in seen and seen[k] != no:
                    warn(f"{name}第 {no} 行「{wrong}」同第 {seen[k]} 行重複，以第 {no} 行為準")
                seen[k] = no
                table.add(v, wrong, right)
    return table


def _match(chars, i, key):
    """喺 chars[i] 開始配對 key (已正規化)。成功回傳結束位置 (不含)，否則 None。"""
    j, n = i, len(chars)
    prev = None
    for pc in key:
        if pc == " ":
            if j >= n or not chars[j]["c"].isspace():
                return None
            while j < n and chars[j]["c"].isspace():
                j += 1
            prev = pc
            continue
        # 中文字之間嘅空格忽略；兩個英文字母/數字之間嘅空格就唔可以忽略
        if prev is not None and prev != " " and not (is_ascii_alnum(prev) and is_ascii_alnum(pc)):
            while j < n and chars[j]["c"].isspace():
                j += 1
        if j >= n or _fold(chars[j]["c"]) != pc:
            return None
        prev = pc
        j += 1
    return j


def apply_replacements(chars, table, counts=None):
    """對整段逐字資料做替換，回傳新嘅 list (唔改輸入)。counts[(錯字, 正字)] 累計替換次數。"""
    if not table or not chars:
        return chars
    index = table._index()
    out, i, n = [], 0, len(chars)
    while i < n:
        c = chars[i]["c"]
        hit = None
        if not c.isspace():
            for key in index.get(_fold(c), ()):
                end = _match(chars, i, key)
                if end is None:
                    continue
                # 英文要成個字配對
                if is_ascii_alnum(key[0]) and i > 0 and is_ascii_alnum(chars[i - 1]["c"]):
                    continue
                if is_ascii_alnum(key[-1]) and end < n and is_ascii_alnum(chars[end]["c"]):
                    continue
                hit = (key, end)
                break
        if hit is None:
            out.append(chars[i])
            i += 1
            continue
        key, end = hit
        wrong, right = table.rules[key]
        s = chars[i]["s"]
        e = max(chars[end - 1]["e"], s)
        d = (e - s) / len(right)
        for k, rc in enumerate(right):
            out.append({"c": rc, "s": s + k * d, "e": e if k == len(right) - 1 else s + (k + 1) * d})
        if counts is not None:
            counts[(wrong, right)] = counts.get((wrong, right), 0) + 1
        i = end
    return out


def make_glossary(cfg, converter=None, log=None):
    """按設定載入自訂詞庫。冇勾選 / 冇路徑 / 讀唔到 / 冇有效內容 → None (行為同冇詞庫一樣)。"""
    if not cfg.get("use_glossary"):
        return None
    path = resolve_path((cfg.get("glossary_path") or "").strip())
    if not path:
        if log:
            log("自訂詞庫：未選擇詞庫檔，略過")
        return None
    try:
        table = load_replacements(path, converter, warn=log)
    except (OSError, UnicodeDecodeError) as ex:
        if log:
            log(f"自訂詞庫：讀取失敗 ({ex})，略過")
        return None
    if not table:
        if log:
            log(f"自訂詞庫：{os.path.basename(path)} 冇有效嘅「錯字=正字」，略過")
        return None
    if log:
        log(f"自訂詞庫：已載入 {len(table.targets())} 個正字、{len(table)} 條規則 ({os.path.basename(path)})")
    return table


def glossary_hotwords(prompt, terms, count_tokens, limit=100):
    """將正字加喺提示詞後面做 hotwords。正字部分最多 limit 個 token，超出嘅唔加。
    回傳 (hotwords 字串, 已加入嘅正字, 冇加入嘅正字)。"""
    added, skipped = [], []
    for t in terms:
        if prompt and t in prompt:
            continue
        trial = "、".join(added + [t])
        if count_tokens(" " + trial) <= limit:
            added.append(t)
        else:
            skipped.append(t)
    extra = "、".join(added)
    hot = " ".join(p for p in ((prompt or "").strip(), extra) if p)
    return hot or None, added, skipped


def make_token_counter(model):
    """用模型本身嘅 tokenizer 計 token 數；攞唔到就粗略估計 (每個字 2 個 token)。"""
    try:
        tok = model.hf_tokenizer
        tok.encode(" ")
        return lambda text: len(tok.encode(text, add_special_tokens=False).ids)
    except Exception:
        return lambda text: 2 * len(text)


def format_counts(counts, name="詞庫替換"):
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    if not items:
        return f"{name}：0 次"
    body = "、".join(f"{w}→{r} {n} 次" for (w, r), n in items)
    return f"{name}：{body} (共 {sum(counts.values())} 次)"


# ---------------------------------------------------------------- 提示詞 / 熱詞
# initial_prompt 只放入第一個 30 秒窗口嘅「上文」；hotwords 就每個窗口都會放入「上文」位置。
# 如果 hotwords 係一句完整句子，Whisper 喺聽唔清楚 (音樂、雜音) 嘅位會當佢係上一句字幕照抄出嚟，
# 即係「提示詞洩漏」。所以預設將兩者分開：提示詞只做 initial_prompt，熱詞框 (只放專有名詞) 先做 hotwords。
HOTWORDS_TOKEN_LIMIT = 223          # faster-whisper 會將 hotwords 截短到 max_length // 2 - 1 個 token


def base_hotwords(cfg):
    """未加詞庫正字之前嘅 hotwords。
    分開設定 → 熱詞框 (空白 = 唔用)；冇分開 → 同 v1.4 一樣用提示詞。"""
    if cfg.get("separate_hotwords"):
        return (cfg.get("hotwords") or "").strip() or None
    return cfg["prompt"] or None


def split_terms(text):
    """將熱詞字串拆成一個個詞 (空格、頓號、逗號、分號、斜線都當分隔)。"""
    return [t for t in re.split(r"[\s、，,;；/|]+", text or "") if t]


def _norm_match(s, converter=None):
    """比對用：轉繁體、去走標點同空格、英文轉細楷。"""
    if converter and s:
        s = converter(s)
    return "".join(_fold(c) for c in (s or "") if c.isalnum())


class LeakDetector:
    """檢查轉錄文字係咪同提示詞 / 熱詞高度相似 (疑似被照抄)。只用嚟出警告，唔會改輸出。

    提示詞：以下任何一項成立就警告 —
      1. 最長共同子串 ≥ 提示詞 60% (最少 6 字)
      2. 整段同提示詞嘅相似度 ≥ 60% (而且共同子串 ≥ 4 字)
      3. 段落入面某一截 (長度唔超過提示詞兩倍) 包含咗提示詞 ≥ 70% 嘅字 (順序、每截最少 2 字，
         而且共同子串 ≥ 4 字)。呢項唔受段落長度影響，用嚟捉「真對白後面跟住一句改寫過嘅提示詞」。
    熱詞：熱詞本身就應該出現喺對白，所以出現一兩個唔會警告；要至少 3 個唔同熱詞
          (熱詞總數少過 3 就要全部) 而且佔咗嗰段 ≥ 70% 字數先警告。熱詞少過 2 個唔檢查。"""
    PROMPT_LCS = 0.6
    PROMPT_RATIO = 0.6
    PROMPT_COVER = 0.7
    HOT_COVER = 0.7

    def __init__(self, prompt="", terms=(), converter=None):
        self.prompt = _norm_match(prompt, converter)
        if len(self.prompt) < 4:
            self.prompt = ""
        ts = {_norm_match(t, converter) for t in terms}
        self.terms = sorted((t for t in ts if len(t) >= 2), key=lambda t: (-len(t), t))
        self.min_terms = max(2, min(3, len(self.terms)))

    def __bool__(self):
        return bool(self.prompt) or len(self.terms) >= 2

    def _window_cover(self, s):
        """喺 s 入面逐個窗口 (長度 = 提示詞兩倍，每次移半個提示詞) 搵同提示詞最似嘅一截，
        回傳提示詞有幾多成嘅字喺嗰截順序出現 (只計 ≥ 2 字嘅共同片段；最長片段要 ≥ 4 字，否則當 0)。"""
        from difflib import SequenceMatcher
        p = self.prompt
        n = len(p)
        step = max(1, n // 2)
        sm = SequenceMatcher(None, autojunk=False)
        sm.set_seq2(p)
        best = 0.0
        for i in range(0, max(1, len(s) - n), step):
            sm.set_seq1(s[i:i + 2 * n])
            sizes = [b.size for b in sm.get_matching_blocks() if b.size >= 2]
            if sizes and max(sizes) >= min(4, n):
                best = max(best, sum(sizes) / n)
        return best

    def check(self, text):
        """回傳 None (冇問題)，或者 (類別, 說明)。text 應該已經轉好繁體。"""
        s = _norm_match(text)
        if not s:
            return None
        if self.prompt:
            from difflib import SequenceMatcher
            p = self.prompt
            sm = SequenceMatcher(None, s, p, autojunk=False)
            lcs = sm.find_longest_match(0, len(s), 0, len(p)).size
            ratio = sm.ratio()
            need = max(min(6, len(p)), math.ceil(self.PROMPT_LCS * len(p)))
            if lcs >= need or (ratio >= self.PROMPT_RATIO and lcs >= min(4, len(p))):
                return "提示詞", f"相似度 {max(lcs / len(p), ratio):.0%}"
            cover = self._window_cover(s)
            if cover >= self.PROMPT_COVER:
                return "提示詞", f"段落內有一截同提示詞相似度 {cover:.0%}"
        if len(self.terms) >= 2:
            covered = [False] * len(s)
            found = set()
            for t in self.terms:
                start = s.find(t)
                while start != -1:
                    span = range(start, start + len(t))
                    if not any(covered[k] for k in span):
                        for k in span:
                            covered[k] = True
                        found.add(t)
                    start = s.find(t, start + 1)
            cover = sum(covered) / len(s)
            if len(found) >= self.min_terms and cover >= self.HOT_COVER:
                return "熱詞", f"熱詞佔 {cover:.0%}，{len(found)} 個熱詞"
        return None


def make_leak_detector(cfg, hotwords, converter=None):
    """按設定建立洩漏檢查。冇勾選 / 冇提示詞同熱詞 → None。
    hotwords：實際傳畀模型嘅 hotwords (可能已加咗詞庫正字)。"""
    if not cfg.get("leak_check"):
        return None
    prompt = cfg["prompt"] or ""
    hot = hotwords or ""
    if not cfg.get("separate_hotwords"):
        # 冇分開：hotwords = 提示詞 (+ 詞庫正字)，提示詞部分已經由提示詞檢查負責
        p = prompt.strip()
        hot = hot[len(p):] if p and hot.startswith(p) else ""
    det = LeakDetector(prompt, split_terms(hot), converter)
    return det if det else None


# ---------------------------------------------------------------- mps 出錯時只將出事嗰段交畀 CPU
# Apple 晶片嘅 mps 後端係實驗性質，轉錄途中有機會拋出錯誤 (例如「vector」)。
# 成個檔案用 CPU 由頭再嚟太慢，所以：出錯 → 已經轉好嘅部分保留，由上一句完結嘅位置開始，
# 用 CPU 轉大約一分鐘 → 再返回 mps。同一個檔案出錯太多次 (MAX_GPU_FAILURES) 就餘下全部用 CPU。
SAMPLE_RATE = 16000
FALLBACK_CHUNK = 60.0        # 每次出錯交畀 CPU 嘅長度 (秒)
FALLBACK_MARGIN = 30.0       # CPU 多讀嘅緩衝 (秒)，等邊界位嘅句子唔會被切斷
# 同一個檔案 GPU 出錯到呢個次數，餘下部分全部用 CPU (之前嘅每一次都係 CPU 轉一段、再返回 GPU)。
# 喺打包機器用真人聲驗證過：mps 同 CPU 嘅輸出一致，重複使用同一個模型結果都唔變，所以返回 GPU 係安全嘅。
MAX_GPU_FAILURES = 3


def shift_segment(seg, offset):
    """將一個 segment (連逐字時間) 向後移 offset 秒，回傳新物件。"""
    from types import SimpleNamespace
    words = getattr(seg, "words", None)
    return SimpleNamespace(
        start=seg.start + offset, end=seg.end + offset, text=seg.text,
        words=[SimpleNamespace(word=w.word, start=w.start + offset, end=w.end + offset) for w in words]
        if words else words,
        no_speech_prob=getattr(seg, "no_speech_prob", None))


def _lazy(make_iterable):
    """延遲到第一次取值先至執行，等「開始轉錄」本身嘅錯誤都喺取值時先出現。"""
    yield from make_iterable()


def load_audio_16k(path):
    from faster_whisper.audio import decode_audio
    return decode_audio(path, sampling_rate=SAMPLE_RATE)


def resilient_transcribe(model, get_cpu_model, path, kwargs, say, load_audio=load_audio_16k,
                         chunk=FALLBACK_CHUNK, margin=FALLBACK_MARGIN, max_failures=MAX_GPU_FAILURES):
    """同 model.transcribe(path, **kwargs) 一樣回傳 (segments, info)，但 GPU 喺途中出錯時唔會中斷：
    由上一句完結嘅位置開始，用 CPU 轉 chunk 秒，然後返回 GPU 繼續。已經轉好嘅部分唔使重做。
    冇出錯嘅話，同直接呼叫 model.transcribe 完全一樣 (唔會另外讀取音訊)。"""
    segments, info = model.transcribe(path, **kwargs)
    later = dict(kwargs, initial_prompt=None)          # 提示詞只用喺檔案開頭，中途接續唔再放

    def gen():
        it, offset, last_end = iter(segments), 0.0, 0.0
        failures, audio, gpu = 0, None, model
        while True:
            try:
                seg = next(it)
            except StopIteration:
                return
            except Exception as ex:
                if gpu is None:                        # 已經全部用 CPU 都出錯：交畀上層處理
                    raise
                failures += 1
                if audio is None:
                    audio = load_audio(path)
                total = len(audio) / SAMPLE_RATE
                start = last_end
                give_up = failures >= max_failures
                if give_up:
                    say(f"  ⚠ GPU 喺 {fmt_time(start)} 附近第 {failures} 次出錯 ({ex})，餘下部分全部改用 CPU")
                    gpu = None
                    it = _lazy(lambda a=audio[int(start * SAMPLE_RATE):]: get_cpu_model().transcribe(a, **later)[0])
                    offset = start
                    continue
                say(f"  ⚠ GPU 喺 {fmt_time(start)} 附近出錯 ({ex})，呢一段改用 CPU，之後返回 GPU")
                piece = audio[int(start * SAMPLE_RATE):int((start + chunk + margin) * SAMPLE_RATE)]
                reaches_end = start + chunk + margin >= total
                accepted = False
                for s in get_cpu_model().transcribe(piece, **later)[0]:
                    # 完結時間超過 chunk 嘅句子留返畀 GPU (除非已經係檔案尾，或者一句都未收到)
                    if s.end > chunk and accepted and not reaches_end:
                        break
                    accepted = True
                    out = shift_segment(s, start)
                    last_end = out.end
                    yield out
                if reaches_end:
                    return
                resume = last_end if accepted and last_end > start else start + chunk
                last_end = max(last_end, resume)
                it = _lazy(lambda a=audio[int(resume * SAMPLE_RATE):]: gpu.transcribe(a, **later)[0])
                offset = resume
                continue
            out = shift_segment(seg, offset) if offset else seg
            last_end = out.end
            yield out

    return gen(), info


def format_speed(elapsed, duration, device):
    """「用時 2 分 05 秒 (mps，錄音 5 分 33 秒，實時嘅 2.7 倍)」。"""
    def mmss(x):
        x = int(round(x))
        return f"{x // 60} 分 {x % 60:02} 秒"
    ratio = f"，實時嘅 {duration / elapsed:.1f} 倍" if elapsed > 0 and duration and duration > 0 else ""
    length = f"，錄音 {mmss(duration)}" if duration and duration > 0 else ""
    return f"用時 {mmss(elapsed)} ({device}{length}{ratio})"


def tidy(text, strip_punct):
    if strip_punct:
        text = "".join(c for c in text if c not in STRIP)
    # 中文字之間唔要空格
    text = re.sub(r"(?<=[^\x00-\x7f])\s+|\s+(?=[^\x00-\x7f])", "", text)
    return text.strip()


def fmt_time(t):
    t = max(0.0, t)
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def segment_to_chars(seg, converter):
    out = []
    words = getattr(seg, "words", None)
    if words:
        for w in words:
            txt = converter(w.word) if converter else w.word
            if not txt:
                continue
            d = (w.end - w.start) / len(txt)
            for i, c in enumerate(txt):
                out.append({"c": c, "s": w.start + i * d, "e": w.start + (i + 1) * d})
    else:
        txt = converter(seg.text) if converter else seg.text
        if txt:
            d = (seg.end - seg.start) / len(txt)
            for i, c in enumerate(txt):
                out.append({"c": c, "s": seg.start + i * d, "e": seg.start + (i + 1) * d})
    return out


# ---------------------------------------------------------------- 輸出檔案 (防止內容遺失)
PARTIAL_INTERVAL = 15.0             # 轉錄期間每隔幾多秒將已完成部分寫入 .partial.srt (None = 唔寫)
WARN_HEADER = "# 廣東話字幕轉錄工具：疑似提示詞 / 熱詞洩漏清單 (內容已保留喺字幕檔，請人手檢查)"


def output_files(base, save_txt=False):
    """一個輸出路徑 (唔連副檔名) 會寫入嘅檔案。"""
    return [base + ".srt"] + ([base + ".txt"] if save_txt else [])


def plan_outputs(files, save_txt=False, rename=False):
    """決定每個輸入檔嘅輸出路徑 (唔連副檔名)，次序同 files 一樣。
    預設係「同名 .srt」。同一批入面撞名 (例如 a.mp4 同 a.wav) 一定會改名 (a_2、a_3…)；
    rename=True 時，連磁碟上已經存在嘅輸出檔都避開，唔會覆寫。"""
    taken, out = set(), []
    for path in files:
        base0 = os.path.splitext(path)[0]
        base, n = base0, 1
        while (os.path.normcase(os.path.abspath(base)) in taken
               or (rename and any(os.path.exists(f) for f in output_files(base, save_txt)))):
            n += 1
            base = f"{base0}_{n}"
        taken.add(os.path.normcase(os.path.abspath(base)))
        out.append(base)
    return out


def find_existing_outputs(files, save_txt=False):
    """用預設檔名轉錄嘅話，會被覆寫嘅現有檔案。"""
    return [f for base in plan_outputs(files, save_txt) for f in output_files(base, save_txt)
            if os.path.exists(f)]


def fix_overlaps(entries):
    """確保時間冇重疊。回傳新 list，唔改輸入。
    v2 修正：零長度 / 負長度嘅段，加 0.2 秒之後要再檢查唔可以超過下一段嘅
    開始時間 (v1.7 嗰版加完就直接用，下一段開始得太近就會又重疊返)。
    如果下一段嘅開始時間本身已經 <= 呢段嘅開始時間，任何正長度都會重疊，
    嗰陣只可以接受零長度 (結束 = 開始)，唔可以為咗有長度而製造重疊。"""
    out = [list(e) for e in entries]
    for i in range(len(out)):
        if out[i][1] <= out[i][0]:
            nxt = out[i + 1][0] if i + 1 < len(out) else None
            if nxt is not None and nxt > out[i][0]:
                out[i][1] = min(out[i][0] + 0.2, nxt)
            elif nxt is not None:
                out[i][1] = out[i][0]  # 下一段已經開始咗，唔可以有正長度
            else:
                out[i][1] = out[i][0] + 0.2
        if i + 1 < len(out) and out[i][1] > out[i + 1][0]:
            out[i][1] = out[i + 1][0]
    return out


def write_srt(path, entries, atomic=False):
    """entries：[開始, 結束, 文字]。atomic=True：先寫暫存檔再取代，中途斷電都唔會留低寫到一半嘅檔案。"""
    target = path + ".tmp" if atomic else path
    with open(target, "w", encoding="utf-8") as f:
        for n, (s_, e_, t) in enumerate(entries, 1):
            f.write(f"{n}\n{fmt_time(s_)} --> {fmt_time(e_)}\n{t}\n\n")
    if atomic:
        os.replace(target, path)


def remove_quietly(path):
    try:
        os.remove(path)
    except OSError:
        pass


def write_warnings(path, source, srt_path, warnings):
    """將洩漏警告寫入字幕旁邊嘅清單檔。冇警告 → 刪除上次留低嘅清單 (只刪本程式寫嘅)。回傳有冇寫檔。"""
    if not warnings:
        try:
            with open(path, encoding="utf-8") as f:
                ours = f.readline().startswith(WARN_HEADER)
        except (OSError, UnicodeDecodeError):
            ours = False
        if ours:
            remove_quietly(path)
        return False
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{WARN_HEADER}\n# 來源：{os.path.basename(source)}\n# 字幕：{os.path.basename(srt_path)}\n"
                f"# 共 {len(warnings)} 段\n\n")
        f.write("\n".join(w.strip() for w in warnings) + "\n")
    return True


def _clamp_int(value, default, lo, hi):
    """將 value 轉做 int 並夾喺 [lo, hi]；轉唔到 (例如用戶清咗個格、打咗字母)
    就用返預設值，唔會拋錯。"""
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, v))


def _safe_int_var(var, default, lo, hi):
    """讀 Tk IntVar：用戶打錯字嗰陣 IntVar.get() 會拋 TclError/ValueError，
    嗰陣都係用返預設值。"""
    try:
        raw = var.get()
    except Exception:
        return default
    return _clamp_int(raw, default, lo, hi)


# ---------------------------------------------------------------- 主程式
class App:
    def __init__(self, root):
        self.root = root
        root.title(f"廣東話字幕轉錄工具 v{VERSION}")
        self.cfg = dict(DEFAULTS)
        try:
            with open(SETTINGS_FILE, encoding="utf-8") as f:
                self.cfg.update(json.load(f))
        except Exception:
            pass
        self.files = []
        self.q = queue.Queue()
        self.model = None
        self.model_key = None
        self.running = False
        self._settings_save_error = None
        self.stop_event = threading.Event()
        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(150, self.poll)

    def build_ui(self):
        f = ttk.Frame(self.root, padding=10)
        f.grid(sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        f.columnconfigure(1, weight=1)
        r = 0

        ttk.Button(f, text="選擇檔案…", command=self.pick_files).grid(row=r, column=0, sticky="w")
        self.lbl_files = ttk.Label(f, text="未選擇檔案")
        self.lbl_files.grid(row=r, column=1, sticky="w", padx=8)
        tf = ttk.Frame(f)
        tf.grid(row=r, column=2, sticky="e")
        ttk.Label(tf, text="外觀").pack(side="left", padx=(0, 4))
        self.v_theme = tk.StringVar(value="深色" if self.cfg.get("theme") == "dark" else "淺色")
        cb = ttk.Combobox(tf, textvariable=self.v_theme, values=list(THEME_LABELS), state="readonly", width=6)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", self.on_theme_change)
        r += 1

        ttk.Label(f, text="模型").grid(row=r, column=0, sticky="w", pady=4)
        self.v_model = tk.StringVar(value=self.cfg["model"])
        ttk.Combobox(f, textvariable=self.v_model, values=MODEL_CHOICES).grid(row=r, column=1, sticky="ew", padx=8)
        ttk.Button(f, text="本機資料夾…", command=self.pick_model_dir).grid(row=r, column=2)
        r += 1

        ttk.Label(f, text="語言").grid(row=r, column=0, sticky="w", pady=4)
        cur_lang = next((k for k, v in LANG_CHOICES.items() if v == self.cfg["language"]), "廣東話 (yue)")
        self.v_lang = tk.StringVar(value=cur_lang)
        ttk.Combobox(f, textvariable=self.v_lang, values=list(LANG_CHOICES), state="readonly").grid(
            row=r, column=1, sticky="ew", padx=8)
        r += 1

        ttk.Label(f, text="運算裝置").grid(row=r, column=0, sticky="w", pady=4)
        self.v_dev = tk.StringVar(value=self.cfg["device"])
        ttk.Combobox(f, textvariable=self.v_dev, values=device_choices(), state="readonly").grid(
            row=r, column=1, sticky="ew", padx=8)
        r += 1

        ttk.Label(f, text="每行最多字數").grid(row=r, column=0, sticky="w", pady=4)
        self.v_max = tk.IntVar(value=self.cfg["max_chars"])
        ttk.Spinbox(f, from_=4, to=60, textvariable=self.v_max, width=6).grid(row=r, column=1, sticky="w", padx=8)
        r += 1

        ttk.Label(f, text="Beam size").grid(row=r, column=0, sticky="w", pady=4)
        self.v_beam = tk.IntVar(value=self.cfg["beam_size"])
        ttk.Spinbox(f, from_=1, to=10, textvariable=self.v_beam, width=6).grid(row=r, column=1, sticky="w", padx=8)
        r += 1

        ttk.Label(f, text="提示詞").grid(row=r, column=0, sticky="w", pady=4)
        self.v_prompt = tk.StringVar(value=self.cfg["prompt"])
        ttk.Entry(f, textvariable=self.v_prompt).grid(row=r, column=1, columnspan=2, sticky="ew", padx=8)
        r += 1

        ttk.Label(f, text="熱詞").grid(row=r, column=0, sticky="w", pady=4)
        self.v_hot = tk.StringVar(value=self.cfg["hotwords"])
        self.v_sep = tk.BooleanVar(value=self.cfg["separate_hotwords"])
        self.ent_hot = ttk.Entry(f, textvariable=self.v_hot)
        self.ent_hot.grid(row=r, column=1, sticky="ew", padx=8)
        ttk.Checkbutton(f, text="分開設定熱詞", variable=self.v_sep,
                        command=self.on_sep_change).grid(row=r, column=2, sticky="w")
        r += 1
        ttk.Label(f, style="Hint.TLabel", wraplength=560,
                  text="提示詞只影響開頭，寫成自然句子 (唔好寫「請用…書寫」)；"
                       "熱詞每段都生效，只放人名、地名等專有名詞，用空格分隔").grid(
            row=r, column=1, columnspan=2, sticky="w", padx=8)
        r += 1
        self.on_sep_change()

        self.v_strip = tk.BooleanVar(value=self.cfg["strip_punct"])
        self.v_trad = tk.BooleanVar(value=self.cfg["to_traditional"])
        self.v_vad = tk.BooleanVar(value=self.cfg["vad"])
        self.v_txt = tk.BooleanVar(value=self.cfg["save_txt"])
        self.v_leak = tk.BooleanVar(value=self.cfg["leak_check"])
        opts = ttk.Frame(f)
        opts.grid(row=r, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Checkbutton(opts, text="移除標點", variable=self.v_strip).pack(side="left", padx=4)
        ttk.Checkbutton(opts, text="轉繁體(香港)", variable=self.v_trad).pack(side="left", padx=4)
        ttk.Checkbutton(opts, text="VAD 靜音過濾", variable=self.v_vad).pack(side="left", padx=4)
        ttk.Checkbutton(opts, text="同時輸出 TXT", variable=self.v_txt).pack(side="left", padx=4)
        ttk.Checkbutton(opts, text="偵測提示詞洩漏", variable=self.v_leak).pack(side="left", padx=4)
        r += 1

        self.v_smart = tk.BooleanVar(value=self.cfg["smart_linebreak"])
        self.v_tol = tk.IntVar(value=self.cfg["linebreak_tolerance"])
        sm = ttk.Frame(f)
        sm.grid(row=r, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Checkbutton(sm, text="智能斷行（不拆詞）", variable=self.v_smart).pack(side="left", padx=4)
        ttk.Label(sm, text="浮動字數").pack(side="left", padx=(12, 4))
        ttk.Spinbox(sm, from_=0, to=2, textvariable=self.v_tol, width=4, state="readonly").pack(side="left")
        r += 1

        ttk.Label(f, text="不可拆詞表").grid(row=r, column=0, sticky="w", pady=4)
        self.v_dict = tk.StringVar(value=self.cfg["nobreak_dict"])
        ttk.Entry(f, textvariable=self.v_dict).grid(row=r, column=1, sticky="ew", padx=8)
        ttk.Button(f, text="選擇…", command=self.pick_dict).grid(row=r, column=2)
        r += 1

        self.v_gl = tk.BooleanVar(value=self.cfg["use_glossary"])
        self.v_gl_path = tk.StringVar(value=self.cfg["glossary_path"])
        self.v_gl_hot = tk.BooleanVar(value=self.cfg["glossary_hotwords"])
        ttk.Checkbutton(f, text="使用自訂詞庫", variable=self.v_gl).grid(row=r, column=0, sticky="w", pady=4)
        ttk.Entry(f, textvariable=self.v_gl_path).grid(row=r, column=1, sticky="ew", padx=8)
        ttk.Button(f, text="選擇詞庫檔…", command=self.pick_glossary).grid(row=r, column=2)
        r += 1
        ttk.Checkbutton(f, text="正字加入熱詞 (hotwords，詞多會令 Whisper 亂加呢啲詞)",
                        variable=self.v_gl_hot).grid(row=r, column=0, columnspan=3, sticky="w", padx=(20, 0))
        r += 1

        bf = ttk.Frame(f)
        bf.grid(row=r, column=0, columnspan=3, sticky="ew", pady=6)
        self.btn = ttk.Button(bf, text="開始轉錄", command=self.start)
        self.btn.pack(side="left")
        self.btn_stop = ttk.Button(bf, text="停止", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=(6, 0))
        ttk.Button(bf, text="儲存記錄…", command=self.save_log).pack(side="right")
        self.bar = ttk.Progressbar(bf, mode="determinate", maximum=100)
        self.bar.pack(side="left", fill="x", expand=True, padx=8)
        r += 1

        self.log = tk.Text(f, height=14, width=80, state="disabled")
        self.log.grid(row=r, column=0, columnspan=3, sticky="nsew")
        f.rowconfigure(r, weight=1)
        self.apply_theme(self.cfg.get("theme", "light"))

    # ---- 外觀 (淺色 / 深色)
    def on_theme_change(self, _event=None):
        self.apply_theme(THEME_LABELS[self.v_theme.get()])
        self.save_settings()

    def apply_theme(self, name):
        p = THEMES.get(name, THEMES["light"])
        st = ttk.Style(self.root)
        st.theme_use("clam")
        self.root.configure(bg=p["bg"])
        st.configure(".", background=p["bg"], foreground=p["fg"], fieldbackground=p["field"],
                     bordercolor=p["line"], lightcolor=p["bg"], darkcolor=p["bg"], troughcolor=p["field"])
        st.configure("TButton", background=p["btn"], foreground=p["fg"], padding=6, bordercolor=p["line"])
        st.map("TButton", background=[("active", p["sel"]), ("disabled", p["bg"])],
               foreground=[("disabled", p["muted"])])
        st.configure("TCheckbutton", background=p["bg"], foreground=p["fg"])
        st.configure("Hint.TLabel", background=p["bg"], foreground=p["muted"])
        st.map("TCheckbutton", background=[("active", p["bg"])],
               indicatorcolor=[("selected", p["accent"]), ("!selected", p["field"])])
        st.configure("TEntry", fieldbackground=p["field"], foreground=p["fg"], insertcolor=p["fg"])
        st.configure("TCombobox", fieldbackground=p["field"], background=p["btn"], foreground=p["fg"],
                     arrowcolor=p["fg"], bordercolor=p["line"])
        st.map("TCombobox", fieldbackground=[("readonly", p["field"])],
               foreground=[("readonly", p["fg"])],
               selectbackground=[("readonly", p["field"])], selectforeground=[("readonly", p["fg"])])
        st.configure("TSpinbox", fieldbackground=p["field"], background=p["btn"], foreground=p["fg"],
                     arrowcolor=p["fg"], insertcolor=p["fg"], bordercolor=p["line"])
        st.configure("Horizontal.TProgressbar", background=p["accent"], troughcolor=p["field"],
                     bordercolor=p["line"])
        self.log.configure(bg=p["field"], fg=p["fg"], insertbackground=p["fg"], selectbackground=p["sel"],
                           highlightthickness=1, highlightbackground=p["line"], relief="flat")
        # 下拉選單嘅清單
        self.root.option_add("*TCombobox*Listbox.background", p["field"])
        self.root.option_add("*TCombobox*Listbox.foreground", p["fg"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", p["sel"])
        self.root.option_add("*TCombobox*Listbox.selectForeground", p["fg"])
        for cb in self._find(self.root, ttk.Combobox):
            try:
                lb = f"{cb}.popdown.f.l"
                for opt, val in (("-background", p["field"]), ("-foreground", p["fg"]),
                                 ("-selectbackground", p["sel"]), ("-selectforeground", p["fg"])):
                    self.root.tk.call(lb, "configure", opt, val)
            except Exception:
                pass

    def _find(self, w, cls):
        out = []
        for c in w.winfo_children():
            if isinstance(c, cls):
                out.append(c)
            out += self._find(c, cls)
        return out

    # ---- helpers
    def say(self, msg):
        self.q.put(("log", msg))

    def poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.log.config(state="normal")
                    self.log.insert("end", val + "\n")
                    self.log.see("end")
                    self.log.config(state="disabled")
                elif kind == "progress":
                    self.bar["value"] = val
                elif kind == "done":
                    self.running = False
                    self.btn.config(state="normal")
                    self.btn_stop.config(state="disabled")
        except queue.Empty:
            pass
        self.root.after(150, self.poll)

    def pick_files(self):
        paths = filedialog.askopenfilenames(
            initialdir=self.cfg.get("last_dir") or None,
            filetypes=[("音訊/影片", "*.wav *.mp3 *.m4a *.aac *.flac *.mp4 *.mov *.mxf *.mkv *.avi *.webm"),
                       ("所有檔案", "*.*")])
        if paths:
            self.files = list(paths)
            self.cfg["last_dir"] = os.path.dirname(paths[0])
            self.lbl_files.config(text=f"已選 {len(paths)} 個檔案：{os.path.basename(paths[0])}…")

    def pick_model_dir(self):
        d = filedialog.askdirectory(title="選擇 CTranslate2 模型資料夾")
        if d:
            self.v_model.set(d)

    def pick_dict(self):
        p = filedialog.askopenfilename(title="選擇不可拆詞表", initialdir=_BASE,
                                       filetypes=[("文字檔", "*.txt"), ("所有檔案", "*.*")])
        if p:
            self.v_dict.set(p)

    def on_sep_change(self):
        """冇分開設定 → 熱詞框停用 (hotwords 同 v1.4 一樣用提示詞)。"""
        self.ent_hot.configure(state="normal" if self.v_sep.get() else "disabled")

    def pick_glossary(self):
        p = filedialog.askopenfilename(title="選擇自訂詞庫 (每行 錯字=正字)", initialdir=_BASE,
                                       filetypes=[("文字檔", "*.txt"), ("所有檔案", "*.*")])
        if p:
            self.v_gl_path.set(p)

    def save_settings(self):
        # v2：數字格用 _safe_int_var，唔會因為用戶打錯字 / 清咗格而 crash。
        # 語言用 .get() 拎唔到就用返廣東話，唔會 KeyError。
        self.cfg.update({
            "model": self.v_model.get().strip(),
            "language": LANG_CHOICES.get(self.v_lang.get(), "yue"),
            "device": self.v_dev.get(),
            "max_chars": _safe_int_var(self.v_max, DEFAULTS["max_chars"], 4, 60),
            "beam_size": _safe_int_var(self.v_beam, DEFAULTS["beam_size"], 1, 10),
            "prompt": self.v_prompt.get(),
            "strip_punct": self.v_strip.get(),
            "to_traditional": self.v_trad.get(),
            "vad": self.v_vad.get(),
            "save_txt": self.v_txt.get(),
            "smart_linebreak": self.v_smart.get(),
            "linebreak_tolerance": _safe_int_var(self.v_tol, DEFAULTS["linebreak_tolerance"], 0, 2),
            "nobreak_dict": self.v_dict.get().strip(),
            "use_glossary": self.v_gl.get(),
            "glossary_path": self.v_gl_path.get().strip(),
            "glossary_hotwords": self.v_gl_hot.get(),
            "separate_hotwords": self.v_sep.get(),
            "hotwords": self.v_hot.get().strip(),
            "leak_check": self.v_leak.get(),
            "theme": THEME_LABELS.get(self.v_theme.get(), "light"),
        })
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
            self._settings_save_error = None
        except Exception as ex:
            # v2：唔再靜靜哋吞咗佢，即刻喺記錄區話俾用戶知 (錯誤亦記喺
            # _settings_save_error，方便 test 檢查)，唔會以為設定已經儲存咗。
            self._settings_save_error = str(ex)
            try:
                self.say(f"⚠ 設定儲存失敗 ({ex})，下次啟動會用返預設值；"
                         "請檢查程式資料夾係咪唯讀")
            except Exception:
                pass

    def start(self):
        if self.running:
            return
        if not self.files:
            messagebox.showinfo("提示", "請先選擇檔案")
            return
        self.save_settings()
        files, save_txt = list(self.files), self.cfg["save_txt"]
        rename = False
        existing = find_existing_outputs(files, save_txt)
        if existing:
            names = "\n".join(os.path.basename(f) for f in existing[:8])
            if len(existing) > 8:
                names += f"\n…（共 {len(existing)} 個）"
            ans = messagebox.askyesnocancel(
                "輸出檔案已存在",
                f"以下 {len(existing)} 個輸出檔案已經存在：\n\n{names}\n\n"
                "「是」＝覆寫舊檔\n「否」＝保留舊檔，另存新檔名（例如 xxx_2.srt）\n「取消」＝唔轉錄",
                default="no", icon="warning")
            if ans is None:
                return
            rename = not ans
        bases = plan_outputs(files, save_txt, rename)
        self.stop_event.clear()
        self.running = True
        self.btn.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.bar["value"] = 0
        threading.Thread(target=self.work, args=(dict(self.cfg), files, bases), daemon=True).start()

    def stop(self):
        if not self.running or self.stop_event.is_set():
            return
        self.stop_event.set()
        self.btn_stop.config(state="disabled")
        self.say("正在停止…完成目前呢一段之後會停低，已轉錄嘅部分會儲存為 .partial.srt")

    def on_close(self):
        if self.running and not messagebox.askokcancel(
                "轉錄進行中",
                "確定關閉？\n\n轉錄期間每 15 秒會將已完成部分儲存到 .partial.srt，"
                "直接關閉可能會遺失最後幾句。\n建議先撳「停止」，等佢停低先關閉。",
                default="cancel", icon="warning"):
            return
        # v2：關閉之前都儲存設定，唔撳「開始」改咗嘅設定都唔會唔見。
        # (轉錄緊嗰陣唔儲存，避免同背景執行緒爭用設定。)
        if not self.running:
            try:
                self.save_settings()
            except Exception:
                pass
        self.root.destroy()

    def save_log(self):
        text = self.log.get("1.0", "end-1c")
        if not text.strip():
            messagebox.showinfo("提示", "記錄區暫時冇內容")
            return
        p = filedialog.asksaveasfilename(
            title="儲存記錄", defaultextension=".txt", initialdir=self.cfg.get("last_dir") or None,
            initialfile=time.strftime("轉錄記錄_%Y%m%d_%H%M%S.txt"),
            filetypes=[("文字檔", "*.txt"), ("所有檔案", "*.*")])
        if not p:
            return
        try:
            with open(p, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            self.say(f"記錄已儲存 → {p}")
        except OSError as ex:
            messagebox.showerror("儲存失敗", str(ex))

    # ---- 轉錄
    def load_model(self, cfg):
        from faster_whisper import WhisperModel
        device = cfg["device"]
        if device == "auto":
            device = auto_device()
        candidates = compute_candidates(device)
        if self.model is not None and self.model_key is not None \
                and self.model_key[:2] == (cfg["model"], device) and self.model_key[2] in candidates:
            return self.model
        for n, compute in enumerate(candidates):
            self.say(f"載入模型 {cfg['model']} ({device}/{compute})…第一次會下載模型，請耐心等候")
            # v2：faster-whisper 冇下載進度回呼，下載 large-v3 約 3.1 GB 可能要等幾分鐘，
            # 進度條會停喺 0%。每 30 秒報一次等咗幾耐，等用戶知程式未死機。
            _done = threading.Event()
            _t0 = time.monotonic()

            def _heartbeat():
                _size = model_size_gb(cfg["model"])
                _size_txt = f"約 {_size} GB" if _size else "體積未知"
                while not _done.wait(30):
                    self.say(f"  仍在載入模型 {cfg['model']}…已等 {int(time.monotonic() - _t0)} 秒，"
                             f"第一次下載 {_size_txt}，請勿關閉")

            threading.Thread(target=_heartbeat, daemon=True).start()
            try:
                self.model = WhisperModel(cfg["model"], device=device, compute_type=compute)
            except Exception as ex:
                _done.set()
                if n == len(candidates) - 1:
                    raise
                self.say(f"  {device}/{compute} 用唔到 ({ex})，試下一種精度")
                continue
            _done.set()
            self.model_key = (cfg["model"], device, compute)
            break
        return self.model

    def cpu_model(self, cfg):
        """mps 出錯時用嘅後備 CPU 模型 (同主模型分開保存，唔會取代佢)。"""
        key = cfg["model"]
        cached = getattr(self, "_cpu_model", None)
        if cached is None or cached[0] != key:
            from faster_whisper import WhisperModel
            self.say("  載入 CPU 後備模型…")
            self._cpu_model = (key, WhisperModel(cfg["model"], device="cpu", compute_type="int8"))
        return self._cpu_model[1]

    def transcribe_one(self, model, path, cfg, converter, splitter, glossary=None, hotwords=None, out_base=None,
                       device=None):
        """glossary：自訂詞庫 (None = 唔替換)；hotwords：None = 按設定 (base_hotwords)；
        out_base：輸出路徑 (唔連副檔名)，None = 同輸入檔同名；
        device：model 實際用緊嘅裝置，None = 跟 self.model_key (mps 先會用 resilient_transcribe)。
        回傳 True = 轉錄完成；False = 用戶中途停止 (已完成部分寫入 .partial.srt)。"""
        if device is None:
            device = (getattr(self, "model_key", None) or ("", "", ""))[1]
        if hotwords is None:
            hotwords = base_hotwords(cfg)
        detector = make_leak_detector(cfg, hotwords, converter)
        leaks = []
        leak_msgs = []
        base = out_base or os.path.splitext(path)[0]
        partial = base + ".partial.srt"
        stop = getattr(self, "stop_event", None)
        stopped = False
        last_save = time.monotonic()
        self.q.put(("progress", 0))
        options = dict(
            language=cfg["language"],
            beam_size=cfg["beam_size"],
            vad_filter=cfg["vad"],
            word_timestamps=True,
            initial_prompt=cfg["prompt"] or None,
            hotwords=hotwords,
            condition_on_previous_text=False,
        )
        if device == "mps":
            # Apple 晶片 GPU (實驗性質)：途中出錯只將出事嗰段交畀 CPU
            segments, info = resilient_transcribe(model, lambda: App.cpu_model(self, cfg), path, options, self.say)
        else:
            segments, info = model.transcribe(path, **options)
        total = max(info.duration, 1)
        self._last_duration = info.duration        # 俾 work() 計速度用
        entries = []
        counts = {}
        try:
            for seg in segments:
                App._handle_segment(self, seg, cfg, converter, splitter, glossary, counts, entries,
                                    detector, leaks, leak_msgs, total)
                if stop is not None and stop.is_set():
                    stopped = True
                    break
                if PARTIAL_INTERVAL is not None and time.monotonic() - last_save >= PARTIAL_INTERVAL:
                    write_srt(partial, fix_overlaps(entries), atomic=True)
                    last_save = time.monotonic()
        except Exception:
            # 出錯 (例如 GPU 問題)：先保存已完成嘅部分，再交畀上層處理
            if entries:
                try:
                    write_srt(partial, fix_overlaps(entries), atomic=True)
                    self.say(f"  出錯前已轉錄嘅 {len(entries)} 行已儲存 → {partial}")
                except OSError:
                    pass
            raise

        entries = fix_overlaps(entries)
        if stopped:
            write_srt(partial, entries, atomic=True)
            out_srt = partial
        else:
            out_srt = base + ".srt"
            # v2：最終 SRT 同 TXT 都用 atomic 寫入 (先寫 .tmp 再取代)，
            # 唔會因為斷電 / 磁碟滿而留低寫到一半嘅檔案。TXT 寫入失敗亦唔會
            # 當成成個檔案失敗 —— SRT 已經寫好，只係記錄返個錯誤。
            write_srt(out_srt, entries, atomic=True)
            if cfg["save_txt"]:
                txt_path = base + ".txt"
                try:
                    _tmp = txt_path + ".tmp"
                    with open(_tmp, "w", encoding="utf-8") as f:
                        f.write("\n".join(t for _, _, t in entries))
                    os.replace(_tmp, txt_path)
                except OSError as ex:
                    self.say(f"  (TXT 儲存失敗：{ex}，SRT 已完成 → {out_srt})")
            remove_quietly(partial)
        if glossary:
            self.say("  " + format_counts(counts))
        if detector:
            if leaks:
                self.say(f"  ⚠ 洩漏檢查：{len(leaks)} 段疑似照抄提示詞 / 熱詞 (已保留，請人手檢查)：{'、'.join(leaks)}")
            else:
                self.say("  洩漏檢查：未發現疑似照抄提示詞 / 熱詞")
            warn_path = base + ".warnings.txt"
            try:
                if write_warnings(warn_path, path, out_srt, leak_msgs):
                    self.say(f"  ⚠ 警告清單已儲存 → {warn_path}")
            except OSError as ex:
                self.say(f"  (警告清單儲存失敗：{ex})")
        if stopped:
            end = fmt_time(entries[-1][1]) if entries else fmt_time(0)
            self.say(f"  已停止：轉錄到 {end}，已完成嘅 {len(entries)} 行已儲存 → {partial}")
            return False
        self.say(f"  完成 → {base}.srt ({len(entries)} 行)")
        return True

    def _handle_segment(self, seg, cfg, converter, splitter, glossary, counts, entries,
                        detector, leaks, leak_msgs, total):
        """處理一個 Whisper segment：替換、斷行、加入 entries、洩漏檢查。"""
        chars = segment_to_chars(seg, converter)
        if glossary:
            chars = apply_replacements(chars, glossary, counts)
        first_line = len(entries) + 1
        for line in splitter(chars):
            text = tidy("".join(x["c"] for x in line), cfg["strip_punct"])
            if not text:
                continue
            entries.append([line[0]["s"], line[-1]["e"], text])
        self.q.put(("progress", min(100, seg.end / total * 100)))
        self.say(f"  {fmt_time(seg.start)}  {seg.text.strip()[:40]}")
        if detector:
            seg_text = tidy("".join(x["c"] for x in chars), False)
            hit = detector.check(seg_text)
            if hit:
                kind, detail = hit
                lines = (f"SRT 第 {first_line} 行" if first_line == len(entries)
                         else f"SRT 第 {first_line}–{len(entries)} 行" if first_line < len(entries)
                         else "冇輸出字幕行")
                nsp = getattr(seg, "no_speech_prob", None)
                extra = f"，no_speech {nsp:.2f}" if isinstance(nsp, (int, float)) else ""
                leaks.append(fmt_time(seg.start))
                msg = (f"  ⚠ 疑似{kind}洩漏 {fmt_time(seg.start)} → {fmt_time(seg.end)}"
                       f"（{lines}，{detail}{extra}）：「{seg_text[:40]}」")
                leak_msgs.append(msg)
                self.say(msg)

    def work(self, cfg, files, bases=None):
        """bases：每個檔案嘅輸出路徑 (唔連副檔名)；None = 預設檔名 (同批撞名會自動改名)。"""
        stop = getattr(self, "stop_event", None)
        if bases is None:
            bases = plan_outputs(files, cfg["save_txt"])
        try:
            # v2：載入模型之前先話俾用戶知要下載幾大、去邊度、仲有幾多位。
            announce_model_download(cfg, self.say)
            try:
                model = self.load_model(cfg)
            except Exception as ex:
                wanted = auto_device() if cfg["device"] == "auto" else cfg["device"]
                if wanted != "cpu" and is_gpu_error(ex, wanted):
                    self.say(f"GPU 載入失敗：{ex}")
                    self.say("改用 CPU 繼續…")
                    cfg = dict(cfg, device="cpu")
                    model = self.load_model(cfg)
                else:
                    raise
            self.say(f"使用裝置：{self.model_key[1]}")
            if cfg.get("separate_hotwords"):
                self.say(f"提示詞 (initial_prompt，只影響開頭)：{cfg['prompt'] or '(無)'}")
                self.say(f"熱詞 (hotwords，每段生效)：{base_hotwords(cfg) or '(無)'}")
            else:
                self.say(f"提示詞 (initial_prompt / hotwords)：{cfg['prompt'] or '(無)'}")

            converter = None
            if cfg["to_traditional"]:
                try:
                    from opencc import OpenCC
                    converter = OpenCC("s2hk").convert
                except Exception:
                    self.say("(未安裝 opencc，略過繁體轉換)")

            glossary = make_glossary(cfg, converter, self.say)
            splitter = make_line_splitter(cfg, converter, self.say,
                                          extra_words=glossary.targets() if glossary else ())
            hotwords = base_hotwords(cfg)
            count_tokens = make_token_counter(model)
            if glossary and cfg.get("glossary_hotwords"):
                # 分開設定 → 正字加喺熱詞框後面；冇分開 → 同 v1.4 一樣加喺提示詞後面
                hotwords, added, skipped = glossary_hotwords(hotwords, glossary.targets(), count_tokens)
                self.say(f"自訂詞庫：{len(added)} 個正字加入 hotwords：{'、'.join(added) or '(無)'}")
                if skipped:
                    self.say(f"自訂詞庫：超出長度上限，以下正字冇加入 hotwords：{'、'.join(skipped)}")
            if cfg.get("separate_hotwords") and hotwords and count_tokens(" " + hotwords) > HOTWORDS_TOKEN_LIMIT:
                self.say(f"⚠ 熱詞太長 (約 {count_tokens(' ' + hotwords)} 個 token，上限 {HOTWORDS_TOKEN_LIMIT})，"
                         "超出部分會被模型截走")

            finished = 0
            failed = 0
            failed_names = []
            for idx, (path, base) in enumerate(zip(files, bases), 1):
                if stop is not None and stop.is_set():
                    break
                self.say(f"[{idx}/{len(files)}] {os.path.basename(path)}")
                if base != os.path.splitext(path)[0]:
                    self.say(f"  為免覆寫，輸出檔名改為 {os.path.basename(base)}.srt")
                started = time.monotonic()
                used_device = self.model_key[1]
                try:
                    done = self.transcribe_one(model, path, cfg, converter, splitter, glossary, hotwords, base)
                except Exception as ex:
                    # v2：一個檔案出錯唔再拖死成批 —— 記錄、跳過、繼續下一個。
                    # GPU 出錯先試一次 CPU 重試，重試都失敗先跳過。
                    retried = False
                    if self.model_key[1] != "cpu" and is_gpu_error(ex, self.model_key[1]):
                        self.say(f"GPU 出錯：{ex}")
                        try:
                            if self.model_key[1] == "mps":
                                # v2.0.5：mps 任何錯誤都當 GPU 錯誤 (連壞檔案都係)，所以只係
                                # 呢個檔案用後備 CPU 模型重試；mps 模型保留，下一個檔案照用 mps，
                                # 唔會因為一個壞檔案令成批餘下檔案都慢幾倍。
                                self.say("呢個檔案改用 CPU 由頭重試…（mps 係實驗性質；下一個檔案會照用 mps）")
                                cpu = App.cpu_model(self, cfg)
                                done = self.transcribe_one(cpu, path, cfg, converter, splitter, glossary, hotwords,
                                                           base, device="cpu")
                                used_device = "cpu"
                            else:
                                # CUDA 錯誤通常係驅動 / 函式庫問題，會一直出，所以餘下檔案都改用 CPU。
                                self.say("改用 CPU 重試…（如需使用 GPU，請檢查驅動程式及 CUDA 函式庫）")
                                cfg = dict(cfg, device="cpu")
                                model = self.load_model(cfg)
                                done = self.transcribe_one(model, path, cfg, converter, splitter, glossary,
                                                           hotwords, base)
                                used_device = self.model_key[1]
                            retried = True
                        except Exception as ex2:
                            self.say(f"  出錯：{ex2}，跳過 {os.path.basename(path)}，繼續下一個")
                            failed += 1
                            failed_names.append(os.path.basename(path))
                            continue
                    if not retried:
                        self.say(f"  出錯：{ex}，跳過 {os.path.basename(path)}，繼續下一個")
                        failed += 1
                        failed_names.append(os.path.basename(path))
                        continue
                self.say("  " + format_speed(time.monotonic() - started, getattr(self, "_last_duration", 0),
                                             used_device))
                if done is False:
                    break
                finished += 1
            if stop is not None and stop.is_set():
                self.say(f"已停止（完成 {finished}/{len(files)} 個檔案）。")
            elif failed:
                self.q.put(("progress", 100))
                self.say(f"完成 {finished} 個檔案，失敗 {failed} 個：{'、'.join(failed_names)}")
            else:
                self.q.put(("progress", 100))
                self.say("全部完成。")
        except Exception as ex:
            self.say(f"出錯：{ex}")
        finally:
            self.q.put(("done", None))


def enable_hidpi():
    """Windows 高解像度螢幕：宣告程式支援 DPI，避免畫面被系統放大而變模糊。"""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _write_self_test_log(out_path, lines, fallback_path=None):
    """將 self-test 嘅 log 寫去 out_path，失敗就試 fallback 位置。
    回傳實際寫到嘅路徑，兩個都寫唔到回傳 None。每次都成個檔案重寫，
    所以就算之後嗰步硬 crash (native segfault)，之前嘅進度都仲喺度。"""
    text = "\n".join(lines) + "\n"
    for path in (out_path, fallback_path):
        if not path:
            continue
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            return path
        except OSError:
            continue
    return None


def self_test(out_path, quick=False):
    """打包後嘅自我檢查 (唔開視窗)：確認所有套件、VAD 同模型喺打包版入面真係行得。
    回傳 0 = 成功。

    v2.0.1 修正 (Windows run #1 失敗嘅教訓)：舊版只喺最後先寫一次 out_path，
    exe 喺中途硬 crash (例如 native segfault) 就乜 log 都冇，workflow 只會見到
    Get-Content 搵唔到檔案，完全唔知邊一步死。v2.0.1 每完成一個 stage 就即刻寫檔
    (兼且每行都寫去 stderr)，就算之後 crash，檔案入面都會有「去到邊一步」。
    GUI 嗰步喺無畫面嘅 Windows runner 度開唔到視窗係預期之內：只要轉錄嗰步
    已經過咗，GUI 失敗只係警告，唔會令成個 self-test 失敗。"""
    lines = []
    code = 1
    transcribe_ok = False
    fallback_path = os.path.join(_EXE_DIR, "self-test-fallback.txt") if _EXE_DIR else None

    def log(msg):
        lines.append(msg)
        try:
            print(msg, file=sys.stderr, flush=True)
        except Exception:
            pass
        _write_self_test_log(out_path, lines, fallback_path)

    def stage(name):
        log(f"STAGE: {name}")

    try:
        import platform
        log(f"version {VERSION}  {platform.platform()}  python {platform.python_version()}")
        log(f"exe_dir {_EXE_DIR}")
        log(f"base {_BASE}")
        log(f"resource_dir {_RESOURCE_DIR}")

        stage("seed-user-files")
        log(f"seeded {seed_user_files()}  base has {sorted(os.listdir(_BASE))}")
        log("STAGE OK: seed-user-files")

        stage("imports")
        import ctranslate2
        import faster_whisper
        import numpy as np
        import onnxruntime
        from opencc import OpenCC
        log(f"faster_whisper {faster_whisper.__version__}  ctranslate2 {ctranslate2.__version__}  "
            f"onnxruntime {onnxruntime.__version__}  cuda devices {ctranslate2.get_cuda_device_count()}")
        log("opencc " + OpenCC("s2hk").convert("这是广东话"))
        log("STAGE OK: imports")

        stage("nobreak-words")
        words = load_nobreak_words(resolve_path(DEFAULTS["nobreak_dict"]))
        log(f"nobreak words {len(words)}")
        log("STAGE OK: nobreak-words")

        stage("tiny-model")
        log("loading tiny model (cpu/int8) — first run downloads it from Hugging Face")
        model = faster_whisper.WhisperModel("tiny", device="cpu", compute_type="int8")
        log("tiny model loaded")
        segments, info = model.transcribe(np.zeros(16000 * 3, dtype=np.float32), language="yue",
                                          vad_filter=True, word_timestamps=True)
        log(f"transcribe ok: {len(list(segments))} segments, duration {info.duration:.1f}")
        transcribe_ok = True
        log("STAGE OK: tiny-model")

        # Apple 晶片 GPU (實驗性質)：只係記錄結果，唔當失敗 (打包機器係虛擬機，未必有 GPU)
        if sys.platform == "darwin":
            stage("mps")
            noise = np.random.default_rng(0).standard_normal(16000 * 3).astype(np.float32) * 0.1
            for compute in compute_candidates("mps"):
                try:
                    m = faster_whisper.WhisperModel("tiny", device="mps", compute_type=compute)
                    segs, _ = m.transcribe(noise, language="yue", beam_size=5, word_timestamps=True)
                    log(f"mps/{compute} ok: {len(list(segs))} segments")
                except Exception as ex:
                    log(f"mps/{compute} not usable here: {ex}")
            log("STAGE OK: mps")

        stage("gui")
        root = None
        app = None
        try:
            # 真係建立一次主視窗 (唔顯示)，確認介面喺打包版入面開得到
            root = tk.Tk()
            root.withdraw()
            app = App(root)
            root.update()
            log(f"auto device {auto_device()}")
            log(f"gui ok: tk {root.tk.call('info', 'patchlevel')}  devices {device_choices()}  "
                f"title {root.title()}")
            log("STAGE OK: gui")
        except BaseException as ex:
            # 無畫面嘅 runner (例如 GitHub Windows runner) 開唔到 Tk 視窗係預期之內。
            # 轉錄已經過咗，呢個只係警告，唔可以掩蓋咗轉錄成功嘅結果。
            import traceback
            log(f"gui not usable here: {ex!r}")
            log("STAGE WARNING: gui (transcribe already passed, continuing)")
            log(traceback.format_exc())
            try:
                if root is not None:
                    root.destroy()
            except BaseException:
                pass
            root = None
            app = None
        else:
            # 用真人聲測試 (macOS 內置嘅 say 指令讀一段英文)：讀檔、mps 轉錄、同埋 mps 出錯後交畀 CPU 再返回 mps。
            # 只係記錄結果，唔當失敗。
            if sys.platform == "darwin" and not quick:
                stage("speech")
                try:
                    import subprocess
                    import tempfile
                    wav = os.path.join(tempfile.mkdtemp(), "speech.aiff")
                    script = " ".join(f"Sentence number {n}. The weather in the city is fine today." for n in
                                      ("one", "two", "three", "four", "five", "six", "seven", "eight"))
                    subprocess.run(["say", "-o", wav, script], check=True, timeout=180)
                    log(f"speech sample {len(load_audio_16k(wav)) / SAMPLE_RATE:.1f}s")
                    opts = dict(language="en", beam_size=5, vad_filter=True, word_timestamps=True)
                    segs, _ = model.transcribe(wav, **opts)
                    log("cpu speech: " + " ".join(x.text.strip() for x in segs))
                    gpu = faster_whisper.WhisperModel("tiny", device="mps", compute_type=compute_candidates("mps")[0])
                    segs, _ = gpu.transcribe(wav, **opts)
                    log("mps speech: " + " ".join(x.text.strip() for x in segs))

                    # 回歸檢查：同一段錄音，CPU 同 mps 嘅結果應該一致 (temperature=0，唔做隨機取樣嘅後備)
                    def words_of(segs):
                        text = " ".join(x.text for x in segs).lower()
                        return re.sub(r"[^a-z0-9 ]", "", text).split()

                    opts = dict(opts, temperature=0)
                    cpu_words = words_of(model.transcribe(wav, **opts)[0])
                    mps_words = words_of(gpu.transcribe(wav, **opts)[0])
                    log(f"cpu==mps at temperature 0: {cpu_words == mps_words} "
                        f"({len(cpu_words)} / {len(mps_words)} words)")

                    class FlakyOnce:                      # 第一句之後扮出錯一次
                        failed = False

                        def transcribe(self, audio, **kw):
                            inner, info = gpu.transcribe(audio, **kw)

                            def gen():
                                for i, x in enumerate(inner):
                                    if i == 1 and not FlakyOnce.failed:
                                        FlakyOnce.failed = True
                                        raise RuntimeError("vector (simulated)")
                                    yield x
                            return gen(), info

                    segs, _ = resilient_transcribe(FlakyOnce(), lambda: model, wav, opts, log,
                                                   chunk=8.0, margin=6.0)
                    segs = list(segs)
                    log(f"resilient==cpu: {words_of(segs) == cpu_words} ({len(words_of(segs))} words)")
                    log("resilient speech: " + " ".join(x.text.strip() for x in segs)[:600])
                    log("resilient times: " + " ".join(f"{x.start:.1f}-{x.end:.1f}" for x in segs))
                except Exception as ex:
                    log(f"speech test not completed: {ex!r}")
                log("STAGE OK: speech")
            if root is not None:
                try:
                    root.destroy()
                except BaseException:
                    pass
                del app
    except BaseException as ex:
        # SystemExit / KeyboardInterrupt 都要留低記錄，唔可以靜靜哋冇咗。
        # 注意：native segfault 唔係 Python 例外，捉唔到——但因為每個 stage
        # 都已經即刻寫咗檔，crash 之前嘅 stage 記錄仍然會喺檔案入面。
        import traceback
        log(traceback.format_exc())
        if transcribe_ok:
            # 轉錄已經過咗，之後出錯只係警告，唔可以掩蓋轉錄成功嘅結果。
            log(f"non-fatal error after transcribe passed: {ex!r}")
        else:
            log(f"SELF-TEST FAILED: {ex!r}")
            code = 1
    finally:
        if transcribe_ok:
            if "SELF-TEST OK" not in lines:
                log("SELF-TEST OK")
            code = 0
        else:
            if not any(line.startswith("SELF-TEST FAILED") for line in lines):
                log("SELF-TEST FAILED: transcribe stage did not complete")
            code = 1
        _write_self_test_log(out_path, lines, fallback_path)
    return code


if __name__ == "__main__":
    # 打包版：有啲套件會用 multiprocessing 再執行一次本程式；冇呢句嘅話，嗰個子程序會開多一個視窗
    import multiprocessing
    multiprocessing.freeze_support()
    if len(sys.argv) >= 3 and sys.argv[1] == "--self-test":
        sys.exit(self_test(sys.argv[2], quick="--quick" in sys.argv[3:]))
    seed_user_files()
    enable_hidpi()  # 必須喺建立視窗之前呼叫
    root = tk.Tk()
    App(root)
    root.mainloop()
