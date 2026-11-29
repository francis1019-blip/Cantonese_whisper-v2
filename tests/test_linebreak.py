"""智能斷行測試。執行：python tests/test_linebreak.py   (唔需要 GPU / 模型 / pytest)"""
import math
import os
import random
import sys
import tempfile
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import tkinter  # noqa: F401
except ImportError:  # 冇 tkinter 嘅環境 (例如 CI / server)：用假模組，只測斷行函數
    tk = types.ModuleType("tkinter")
    for sub in ("filedialog", "messagebox", "ttk"):
        m = types.ModuleType("tkinter." + sub)
        setattr(tk, sub, m)
        sys.modules["tkinter." + sub] = m
    sys.modules["tkinter"] = tk

import cantonese_whisper_gui as g  # noqa: E402

WORDS = g.load_nobreak_words(os.path.join(ROOT, "nobreak_words.txt"))


# ---- main 分支原本嘅 hard_split / split_lines (逐字複製)，用嚟證明冇勾選時行為不變
def ref_hard_split(items, max_chars):
    n = g.count_vis(items)
    parts = math.ceil(n / max_chars)
    target = math.ceil(n / parts)
    lines, cur, seen = [], [], 0
    for i, it in enumerate(items):
        cur.append(it)
        if g.visible(it):
            seen += 1
        if seen >= target and len(lines) < parts - 1:
            nxt = items[i + 1] if i + 1 < len(items) else None
            if nxt and g.is_ascii_alnum(it["c"]) and g.is_ascii_alnum(nxt["c"]):
                continue
            lines.append(cur)
            cur, seen = [], 0
    if cur:
        lines.append(cur)
    return lines


def ref_split_lines(chars, max_chars):
    clauses, cur = [], []
    for ch in chars:
        cur.append(ch)
        if ch["c"] in g.STRONG:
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
        n = g.count_vis(cl)
        if n == 0:
            buf += cl
            continue
        if n > max_chars:
            flush()
            lines.extend(ref_hard_split(cl, max_chars))
            continue
        can_merge = buf and buf[-1]["c"] not in g.SENT_END and g.count_vis(buf) + n <= max_chars
        if can_merge:
            buf += cl
        else:
            flush()
            buf = list(cl)
    flush()
    return lines


def mk(text, t0=0.0, d=0.1):
    return [{"c": c, "s": t0 + i * d, "e": t0 + (i + 1) * d} for i, c in enumerate(text)]


def texts(lines):
    return ["".join(x["c"] for x in ln) for ln in lines]


SAMPLES = [
    "保安局局長鄧炳強今日喺立法會回應議員質詢時表示政府會繼續跟進",
    "佢哋琴日喺旺角嗰間茶餐廳食咗個菠蘿油同埋一杯凍奶茶",
    "運輸及物流局局長林世雄今日出席活動時表示港鐵服務已經回復正常",
    "政務司司長同財政司司長今日喺立法會財務委員會會議上回應議員提問",
    "醫院管理局表示今日有三千二百名病人喺急症室等候",
    "Hello world 呢個係 iPhone 16 Pro Max 嘅發佈會，大家好。",
]
POOL = list("佢哋喺度食咗嘅啦喎㗎囉今日政府表示會繼續跟進回應議員質詢時局長署長司長立法會茶餐廳 ") + \
    list("ab12") + list("，。？！、「」")


def rand_text(rng):
    return "".join(rng.choice(POOL) for _ in range(rng.randint(1, 90)))


class OffModeUnchanged(unittest.TestCase):
    """冇勾選智能斷行：輸出必須同 main 原本完全一樣。"""

    def test_split_lines_identical_to_main(self):
        rng = random.Random(1)
        for _ in range(5000):
            t, mx = rand_text(rng), rng.randint(4, 30)
            self.assertEqual(texts(g.split_lines(mk(t), mx)), texts(ref_split_lines(mk(t), mx)), (t, mx))

    def test_make_splitter_off_uses_original(self):
        rng = random.Random(2)
        for smart_val in (False, None):
            cfg = dict(g.DEFAULTS, max_chars=18)
            if smart_val is None:
                cfg.pop("smart_linebreak")      # 舊 settings.json 冇呢個欄位
            sp = g.make_line_splitter(cfg)
            for t in SAMPLES + [rand_text(rng) for _ in range(500)]:
                a, b = sp(mk(t)), ref_split_lines(mk(t), 18)
                self.assertEqual([[(x["c"], x["s"], x["e"]) for x in ln] for ln in a],
                                 [[(x["c"], x["s"], x["e"]) for x in ln] for ln in b])

    def test_default_is_off_and_tolerance_1(self):
        self.assertFalse(g.DEFAULTS["smart_linebreak"])
        self.assertEqual(g.DEFAULTS["linebreak_tolerance"], 1)


class SmartMode(unittest.TestCase):
    def check_invariants(self, chars, lines, mx, tol):
        flat = [x for ln in lines for x in ln]
        self.assertEqual(flat, chars, "字數 / 次序 / 時間碼必須同輸入完全一樣")
        for ln in lines:
            self.assertGreater(len(ln), 0)
            self.assertLessEqual(g.count_vis(ln), mx + tol, texts([ln]))
        ref = ref_split_lines(chars, mx)
        self.assertEqual(len(lines), len(ref), "行數必須同原本一樣")

    def test_invariants_random(self):
        rng = random.Random(3)
        for _ in range(5000):
            t, mx, tol = rand_text(rng), rng.randint(4, 30), rng.randint(0, 2)
            chars = mk(t)
            self.check_invariants(chars, g.smart_split_lines(chars, mx, WORDS, tol), mx, tol)

    def test_samples_invariants(self):
        for t in SAMPLES:
            for mx in (12, 14, 16, 18, 20):
                lines = g.smart_split_lines(mk(t), mx, WORDS, 1)
                self.check_invariants(mk(t), lines, mx, 1)

    def test_examples_from_report(self):
        # 「回應」唔喺起始詞表 → 照舊斷；使用者加入詞表之後就唔會再拆
        out = texts(g.smart_split_lines(mk(SAMPLES[0]), 18, WORDS, 1))
        self.assertEqual(out, texts(ref_split_lines(mk(SAMPLES[0]), 18)))
        out = texts(g.smart_split_lines(mk(SAMPLES[0]), 18, WORDS | {"回應"}, 1))
        self.assertEqual(out, ["保安局局長鄧炳強今日喺立法會", "回應議員質詢時表示政府會繼續跟進"])
        out = texts(g.smart_split_lines(mk(SAMPLES[3]), 18, WORDS, 1))
        self.assertEqual(out[0][-3:], "立法會")
        out = texts(g.smart_split_lines(mk(SAMPLES[1]), 18, WORDS, 1))
        self.assertFalse(out[1][0] in g.NO_LINE_START, out)     # 「咗」唔可以喺行首

    def test_word_in_list_not_split(self):
        # 理想斷點正正喺「局|長」中間：20 字、上限 18 → 理想 10|10
        t = "甲乙丙丁戊己庚辛壬局長乙丙丁戊己庚辛壬癸"
        out = texts(g.smart_split_lines(mk(t), 18, {"局長"}, 1))
        self.assertTrue(all("局長" not in (a[-1:] + b[:1]) for a, b in zip(out, out[1:])), out)
        self.assertIn("局長", "".join(out))
        self.assertTrue(any("局長" in ln for ln in out), out)
        # 浮動 0：冇得移，會退返原本位置 (寧願拆詞都唔超上限)
        out0 = texts(g.smart_split_lines(mk(t), 18, {"局長"}, 0))
        self.assertEqual(out0, texts(ref_split_lines(mk(t), 18)))

    def test_never_exceeds_cap_with_long_words(self):
        t = "運輸及物流局運輸及物流局運輸及物流局運輸及物流局運輸及物流局"
        for tol in (0, 1, 2):
            lines = g.smart_split_lines(mk(t), 8, WORDS, tol)
            self.check_invariants(mk(t), lines, 8, tol)

    def test_line_timecodes(self):
        t = SAMPLES[0]
        chars = mk(t, t0=12.0, d=0.25)
        lines = g.smart_split_lines(chars, 18, WORDS, 1)
        for a, b in zip(lines, lines[1:]):
            self.assertEqual(a[-1]["e"], b[0]["s"], "上一行完結 = 下一行開始，冇空隙冇重疊")
        self.assertEqual(lines[0][0]["s"], 12.0)
        self.assertEqual(lines[-1][-1]["e"], chars[-1]["e"])


class WordList(unittest.TestCase):
    def test_load_format(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "w.txt")
            with open(p, "w", encoding="utf-8-sig") as f:      # 有 BOM
                f.write("# 註解\n\n局長\n  署 長 \n長\n立法会\n")
            w = g.load_nobreak_words(p, converter=lambda s: s.replace("会", "會"))
        self.assertEqual(w, {"局長", "署長", "立法会", "立法會"})

    def test_missing_file_falls_back(self):
        logs = []
        cfg = dict(g.DEFAULTS, smart_linebreak=True, nobreak_dict="/no/such/file.txt")
        sp = g.make_line_splitter(cfg, log=logs.append)
        self.assertTrue(any("讀取詞表失敗" in m for m in logs), logs)
        self.assertTrue(sp(mk(SAMPLES[0])))

    def test_bundled_list_and_relative_path(self):
        logs = []
        cfg = dict(g.DEFAULTS, smart_linebreak=True)            # 預設 nobreak_words.txt
        old = g._BASE
        g._BASE = ROOT
        try:
            g.make_line_splitter(cfg, log=logs.append)
        finally:
            g._BASE = old
        self.assertTrue(any("已載入" in m for m in logs), logs)
        for w in ("局長", "署長", "司長", "立法會", "茶餐廳"):
            self.assertIn(w, WORDS)


if __name__ == "__main__":
    print("示範 (上限 18 字，浮動 1)：")
    for t in SAMPLES[:4]:
        print("  原本:", " | ".join(texts(ref_split_lines(mk(t), 18))))
        print("  智能:", " | ".join(texts(g.smart_split_lines(mk(t), 18, WORDS, 1))))
    print()
    unittest.main(verbosity=2)
