"""自訂詞庫測試。執行：python tests/test_glossary.py   (唔需要 GPU / 模型 / pytest)
有安裝 opencc 會額外測試真實嘅繁體轉換；冇安裝就略過嗰幾個測試。"""
import os
import queue
import random
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import tkinter  # noqa: F401
except ImportError:  # 冇 tkinter 嘅環境：用假模組，只測函數
    tk = types.ModuleType("tkinter")
    for sub in ("filedialog", "messagebox", "ttk"):
        m = types.ModuleType("tkinter." + sub)
        setattr(tk, sub, m)
        sys.modules["tkinter." + sub] = m
    sys.modules["tkinter"] = tk

import cantonese_whisper_gui as g  # noqa: E402

try:
    from opencc import OpenCC
    S2HK = OpenCC("s2hk").convert
except Exception:
    S2HK = None

# 「分開設定熱詞」同「洩漏檢查」都關閉 = v1.4 原本嘅行為 (hotwords = 提示詞)
LEGACY = dict(g.DEFAULTS, separate_hotwords=False, leak_check=False)


# ---- helpers
def mk(text, t0=0.0, d=0.1):
    return [{"c": c, "s": t0 + i * d, "e": t0 + (i + 1) * d} for i, c in enumerate(text)]


def txt(chars):
    return "".join(x["c"] for x in chars)


def table(*pairs, converter=None):
    t = g.ReplaceTable()
    for w, r in pairs:
        t.add(w, w, r)
        if converter:
            t.add(converter(w), w, r)
    return t


def write(d, content, name="gl.txt", bom=False):
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8-sig" if bom else "utf-8") as f:
        f.write(content)
    return p


def seg(words, text=None):
    """假 faster-whisper segment：words = [(word, start, end), …]"""
    ws = [NS(word=w, start=s, end=e) for w, s, e in words]
    return NS(start=ws[0].start, end=ws[-1].end, text=text or "".join(w.word for w in ws), words=ws)


class FakeModel:
    def __init__(self, segments, duration=60.0):
        self.segments, self.duration, self.kwargs = segments, duration, None

    def transcribe(self, path, **kw):
        self.kwargs = kw
        return iter(self.segments), NS(duration=self.duration)


def check_times(test, chars):
    for a in chars:
        test.assertLessEqual(a["s"], a["e"] + 1e-9, a)
    for a, b in zip(chars, chars[1:]):
        test.assertLessEqual(a["s"], b["s"] + 1e-9, "開始時間唔可以倒退")
        test.assertLessEqual(a["e"], b["s"] + 1e-9, "唔可以同下一個字重疊")


# ---- main 分支原本嘅 transcribe_one (逐字複製)，用嚟證明冇勾選時 SRT 完全一樣
def ref_transcribe_one(self, model, path, cfg, converter, splitter):
    self.q.put(("progress", 0))
    segments, info = model.transcribe(
        path,
        language=cfg["language"],
        beam_size=cfg["beam_size"],
        vad_filter=cfg["vad"],
        word_timestamps=True,
        initial_prompt=cfg["prompt"] or None,
        hotwords=cfg["prompt"] or None,
        condition_on_previous_text=False,
    )
    total = max(info.duration, 1)
    entries = []
    for seg_ in segments:
        chars = g.segment_to_chars(seg_, converter)
        for line in splitter(chars):
            text = g.tidy("".join(x["c"] for x in line), cfg["strip_punct"])
            if not text:
                continue
            entries.append([line[0]["s"], line[-1]["e"], text])
        self.q.put(("progress", min(100, seg_.end / total * 100)))
        self.say(f"  {g.fmt_time(seg_.start)}  {seg_.text.strip()[:40]}")

    for i in range(len(entries) - 1):
        if entries[i][1] > entries[i + 1][0]:
            entries[i][1] = entries[i + 1][0]
        if entries[i][1] <= entries[i][0]:
            entries[i][1] = entries[i][0] + 0.2

    base = os.path.splitext(path)[0]
    with open(base + ".srt", "w", encoding="utf-8") as f:
        for n, (s_, e_, t) in enumerate(entries, 1):
            f.write(f"{n}\n{g.fmt_time(s_)} --> {g.fmt_time(e_)}\n{t}\n\n")
    if cfg["save_txt"]:
        with open(base + ".txt", "w", encoding="utf-8") as f:
            f.write("\n".join(t for _, _, t in entries))
    self.say(f"  完成 → {base}.srt ({len(entries)} 行)")


# 測試用嘅片段：「黃福縣」被拆成兩個 word、Mangus 有前置空格、有標點
SEGMENTS = [
    [(" 大埔", 0.0, 0.8), ("黃福", 0.8, 1.4), ("縣", 1.4, 1.7), ("今日", 1.7, 2.3), ("發生", 2.3, 2.9),
     ("火警，", 2.9, 3.6), ("消防", 3.6, 4.2), ("處長", 4.2, 4.8), (" Mangus", 4.8, 5.6), ("表示", 5.6, 6.2),
     ("黃福縣", 6.2, 7.1), ("居民", 7.1, 7.6), ("已經", 7.6, 8.1), ("疏散。", 8.1, 8.9)],
    [(" MANGUS", 10.0, 10.6), (" Mangusta", 10.6, 11.4), ("話", 11.4, 11.7), ("黃福", 11.7, 12.2),
     ("，", 12.2, 12.3), ("縣", 12.3, 12.6), ("唔同", 12.6, 13.0)],
]


def make_segments():
    return [seg(ws) for ws in SEGMENTS]


def run_transcribe(fn, cfg, converter=None, glossary=None, hotwords=None, extra=True):
    """喺暫存資料夾跑一次 transcribe_one，回傳 (srt 內容, log, 模型收到嘅參數)"""
    logs = []
    self_ = NS(q=queue.Queue(), say=logs.append)
    model = FakeModel(make_segments())
    splitter = g.make_line_splitter(cfg, converter,
                                    extra_words=glossary.targets() if (glossary and extra) else ())
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "clip.wav")
        if fn is ref_transcribe_one:
            fn(self_, model, path, cfg, converter, splitter)
        else:
            fn(self_, model, path, cfg, converter, splitter, glossary, hotwords)
        with open(os.path.join(d, "clip.srt"), encoding="utf-8") as f:
            srt = f.read()
        logs = [m.replace(d, "<dir>") for m in logs]
    return srt, logs, model.kwargs


def srt_entries(srt):
    out = []
    for block in srt.strip().split("\n\n"):
        _, times, text = block.split("\n", 2)
        a, b = times.split(" --> ")
        out.append((a, b, text))
    return out


# ================================================================ 讀檔
class LoadFile(unittest.TestCase):
    def test_format_bom_comments_blank(self):
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "# 註解\n\n  黃福縣 = 宏福苑  \n\nMangus=Angus\n# x=y\n", bom=True)
            t = g.load_replacements(p)
        self.assertEqual(sorted(t.rules.values()), [("Mangus", "Angus"), ("黃福縣", "宏福苑")])
        self.assertEqual(t.targets(), ["宏福苑", "Angus"])

    def test_bad_lines_warn_and_skip(self):
        warns = []
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "冇等號\n=正字\n囉=\n相同=相同\n甲=乙=丙\n")
            t = g.load_replacements(p, warn=warns.append)
        self.assertEqual(list(t.rules.values()), [("甲", "乙=丙")], "只喺第一個 = 切開")
        self.assertEqual(len(warns), 4, warns)
        self.assertIn("第 1 行", warns[0])
        self.assertIn("冇「=」", warns[0])
        self.assertIn("錯字係空", warns[1])
        self.assertIn("正字留空", warns[2])
        self.assertIn("一樣", warns[3])

    def test_duplicate_later_wins(self):
        warns = []
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "黃福縣=甲\n黃福縣=宏福苑\nmangus=X\nMANGUS=Angus\n")
            t = g.load_replacements(p, warn=warns.append)
        self.assertEqual(txt(g.apply_replacements(mk("黃福縣 Mangus"), t)), "宏福苑 Angus")
        self.assertEqual(len(warns), 2, warns)
        self.assertTrue(all("重複" in w for w in warns))

    def test_converter_variant(self):
        conv = lambda s: s.replace("黄", "黃").replace("县", "縣")   # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "黄福县=宏福苑\n")
            t = g.load_replacements(p, converter=conv)
        counts = {}
        out = g.apply_replacements(mk("黃福縣同黄福县"), t, counts)
        self.assertEqual(txt(out), "宏福苑同宏福苑")
        self.assertEqual(counts, {("黄福县", "宏福苑"): 2}, "兩種寫法都計入原文嗰條")

    def test_missing_file_raises(self):
        with self.assertRaises(OSError):
            g.load_replacements("/no/such/file.txt")

    def test_example_file(self):
        t = g.load_replacements(os.path.join(ROOT, "glossary_example.txt"))
        self.assertEqual(t.targets(), ["宏福苑", "Angus"])


# ================================================================ 比對
class Matching(unittest.TestCase):
    def test_basic(self):
        t = table(("黃福縣", "宏福苑"))
        self.assertEqual(txt(g.apply_replacements(mk("大埔黃福縣火警"), t)), "大埔宏福苑火警")

    def test_longest_first(self):
        t = table(("黃福", "甲甲"), ("黃福縣", "宏福苑"), ("福縣", "乙乙"))
        self.assertEqual(txt(g.apply_replacements(mk("黃福縣、黃福"), t)), "宏福苑、甲甲")

    def test_no_chain(self):
        t = table(("甲乙", "丙丁"), ("丙丁", "戊己"))
        self.assertEqual(txt(g.apply_replacements(mk("甲乙丙丁"), t)), "丙丁戊己")

    def test_cross_word_and_spaces(self):
        chars = g.segment_to_chars(seg([(" 大埔", 0, 1), (" 黃福", 1, 2), (" 縣", 2, 3), ("火警", 3, 4)]), None)
        self.assertEqual(txt(g.apply_replacements(chars, table(("黃福縣", "宏福苑")))), " 大埔 宏福苑火警")

    def test_no_cross_punct(self):
        t = table(("黃福縣", "宏福苑"))
        self.assertEqual(txt(g.apply_replacements(mk("黃福，縣"), t)), "黃福，縣")

    def test_english_case_insensitive_whole_word(self):
        t = table(("Mangus", "Angus"))
        cases = {
            " Mangus 話": " Angus 話", "MANGUS": "Angus", "mangus": "Angus", "叫Mangus嘅": "叫Angus嘅",
            "Mangusta": "Mangusta", "xMangus": "xMangus", "Mangus2": "Mangus2", "Mangus,Mangus": "Angus,Angus",
            "Man gus": "Man gus",
        }
        for src, want in cases.items():
            self.assertEqual(txt(g.apply_replacements(mk(src), t)), want, src)

    def test_english_phrase_with_space(self):
        t = table(("Mr Chan", "陳生"))
        self.assertEqual(txt(g.apply_replacements(mk("Mr  Chan到"), t)), "陳生到")
        self.assertEqual(txt(g.apply_replacements(mk("MrChan到"), t)), "MrChan到")

    def test_input_not_mutated(self):
        chars = mk("黃福縣")
        before = [dict(x) for x in chars]
        g.apply_replacements(chars, table(("黃福縣", "宏福苑")))
        self.assertEqual(chars, before)

    def test_empty_table_returns_same(self):
        chars = mk("黃福縣")
        self.assertIs(g.apply_replacements(chars, None), chars)
        self.assertIs(g.apply_replacements(chars, g.ReplaceTable()), chars)

    def test_counts(self):
        counts = {}
        g.apply_replacements(mk("黃福縣Mangus黃福縣"), table(("黃福縣", "宏福苑"), ("Mangus", "Angus")), counts)
        self.assertEqual(counts, {("黃福縣", "宏福苑"): 2, ("Mangus", "Angus"): 1})
        self.assertEqual(g.format_counts(counts), "詞庫替換：黃福縣→宏福苑 2 次、Mangus→Angus 1 次 (共 3 次)")
        self.assertEqual(g.format_counts({}), "詞庫替換：0 次")


# ================================================================ 時間碼
class Timecodes(unittest.TestCase):
    def test_3_to_2(self):
        chars = mk("甲黃福縣乙", t0=1.0, d=0.3)        # 黃福縣 = 1.3 → 2.2
        out = g.apply_replacements(chars, table(("黃福縣", "福苑")))
        self.assertEqual(txt(out), "甲福苑乙")
        self.assertAlmostEqual(out[1]["s"], 1.3)
        self.assertAlmostEqual(out[1]["e"], 1.75)
        self.assertAlmostEqual(out[2]["s"], 1.75)
        self.assertAlmostEqual(out[2]["e"], 2.2)
        self.assertIs(out[0], chars[0])
        self.assertIs(out[3], chars[4])
        check_times(self, out)

    def test_2_to_3_and_1_to_3(self):
        for wrong in ("黃福", "黃"):
            chars = mk("甲" + wrong + "乙", t0=0, d=0.6)
            out = g.apply_replacements(chars, table((wrong, "宏福苑")))
            self.assertEqual(txt(out), "甲宏福苑乙")
            self.assertAlmostEqual(out[1]["s"], 0.6)
            self.assertAlmostEqual(out[3]["e"], 0.6 + 0.6 * len(wrong))
            check_times(self, out)

    def test_zero_or_backwards_duration(self):
        chars = [{"c": "黃", "s": 5.0, "e": 5.0}, {"c": "福", "s": 5.0, "e": 4.9}, {"c": "縣", "s": 4.9, "e": 4.8}]
        out = g.apply_replacements(chars, table(("黃福縣", "宏福苑")))
        self.assertEqual([(x["s"], x["e"]) for x in out], [(5.0, 5.0)] * 3, "唔會倒退")

    def test_random_property(self):
        rng = random.Random(7)
        pool = list("黃福縣宏苑甲乙丙 ，") + ["M", "a", "n", "g", "u", "s"]
        words = ["黃福縣", "黃福", "福縣", "甲乙丙", "甲", "Mangus", "an"]
        rights = ["宏福苑", "甲", "乙乙乙乙", "Angus", "苑苑"]
        for _ in range(3000):
            text = "".join(rng.choice(pool) for _ in range(rng.randint(0, 40)))
            t = table(*[(w, rng.choice(rights)) for w in rng.sample(words, rng.randint(1, len(words)))])
            chars = mk(text, t0=rng.random() * 10, d=rng.choice([0.0, 0.05, 0.3]))
            out = g.apply_replacements(chars, t)
            check_times(self, out)
            if chars:
                self.assertAlmostEqual(out[0]["s"], chars[0]["s"])
                self.assertAlmostEqual(out[-1]["e"], chars[-1]["e"])


# ================================================================ 同斷行配合
class WithLineBreak(unittest.TestCase):
    def test_char_count_after_replace(self):
        # 原本 19 字 (> 18 要斷)；「黃福縣城=宏福苑」4 換 3 之後 18 字，一行放得落
        chars = mk("今日大埔黃福縣城發生火警消防處長表示居")
        self.assertEqual(len(g.split_lines(chars, 18)), 2)
        out = g.apply_replacements(chars, table(("黃福縣城", "宏福苑")))
        self.assertEqual([txt(ln) for ln in g.split_lines(out, 18)], ["今日大埔宏福苑發生火警消防處長表示居"])

    def test_target_not_split_in_smart_mode(self):
        # 20 字、上限 18 → 理想斷點 10|10 正正喺「宏福|苑」中間
        chars = g.apply_replacements(mk("甲乙丙丁戊己庚辛黃福縣乙丙丁戊己庚辛壬癸"), table(("黃福縣", "宏福苑")))
        cfg = dict(g.DEFAULTS, smart_linebreak=True, nobreak_dict="", max_chars=18)
        plain = [txt(ln) for ln in g.make_line_splitter(cfg)(chars)]
        self.assertFalse(any("宏福苑" in ln for ln in plain), plain)          # 冇加詞：會拆開
        smart = [txt(ln) for ln in g.make_line_splitter(cfg, extra_words=["宏福苑", "Angus Wong"])(chars)]
        self.assertTrue(any("宏福苑" in ln for ln in smart), smart)

    def test_extra_words_ignored_when_smart_off(self):
        cfg = dict(g.DEFAULTS, max_chars=10)
        sp = g.make_line_splitter(cfg, extra_words=["宏福苑"])
        chars = mk("甲乙丙丁戊己庚辛宏福苑乙丙丁")
        self.assertEqual([txt(x) for x in sp(chars)], [txt(x) for x in g.split_lines(chars, 10)])


# ================================================================ 設定 / hotwords
class Settings(unittest.TestCase):
    def test_defaults_off(self):
        self.assertFalse(g.DEFAULTS["use_glossary"])
        self.assertEqual(g.DEFAULTS["glossary_path"], "")
        self.assertFalse(g.DEFAULTS["glossary_hotwords"])

    def test_make_glossary_none_cases(self):
        with tempfile.TemporaryDirectory() as d:
            good = write(d, "黃福縣=宏福苑\n")
            empty = write(d, "# 只有註解\n", name="empty.txt")
            bad = os.path.join(d, "bad.txt")
            with open(bad, "wb") as f:
                f.write(b"\xff\xfe\xfa=\xfb\n")
            cases = [
                (dict(g.DEFAULTS, glossary_path=good), "冇勾選"),
                ({k: v for k, v in g.DEFAULTS.items() if k != "use_glossary"}, "舊 settings.json"),
                (dict(g.DEFAULTS, use_glossary=True), "未選擇"),
                (dict(g.DEFAULTS, use_glossary=True, glossary_path="/no/such.txt"), "讀取失敗"),
                (dict(g.DEFAULTS, use_glossary=True, glossary_path=empty), "冇有效"),
                (dict(g.DEFAULTS, use_glossary=True, glossary_path=bad), "讀取失敗"),
            ]
            for cfg, msg in cases:
                logs = []
                self.assertIsNone(g.make_glossary(cfg, log=logs.append), msg)
                if msg not in ("冇勾選", "舊 settings.json"):
                    self.assertTrue(any(msg in m for m in logs), (msg, logs))
            logs = []
            t = g.make_glossary(dict(g.DEFAULTS, use_glossary=True, glossary_path=good), log=logs.append)
            self.assertEqual(len(t), 1)
            self.assertTrue(any("已載入" in m for m in logs), logs)

    def test_hotwords_limit(self):
        count = lambda s: len(s)          # noqa: E731  一個字 = 1 token，方便計
        hot, added, skipped = g.glossary_hotwords("提示詞宏福苑", ["宏福苑", "Angus", "甲乙丙丁", "戊"], count, limit=12)
        self.assertEqual(added, ["Angus", "甲乙丙丁"])           # " Angus、甲乙丙丁" = 11
        self.assertEqual(skipped, ["戊"])
        self.assertEqual(hot, "提示詞宏福苑 Angus、甲乙丙丁")
        self.assertEqual(g.glossary_hotwords("", [], count), (None, [], []))
        self.assertEqual(g.glossary_hotwords("", ["宏福苑"], count)[0], "宏福苑")

    def test_token_counter_fallback(self):
        self.assertEqual(g.make_token_counter(object())("宏福苑"), 6)
        tok = NS(encode=lambda s, add_special_tokens=True: NS(ids=list(s)))
        self.assertEqual(g.make_token_counter(NS(hf_tokenizer=tok))("宏福苑"), 3)


# ================================================================ 端對端 (假模型)
class EndToEnd(unittest.TestCase):
    def test_off_identical_to_main(self):
        for strip in (True, False):
            for smart in (False, True):
                for mx in (6, 10, 18):
                    for conv in (None, S2HK):
                        cfg = dict(LEGACY, strip_punct=strip, smart_linebreak=smart, max_chars=mx,
                                   nobreak_dict="")
                        a = run_transcribe(ref_transcribe_one, cfg, conv)
                        b = run_transcribe(g.App.transcribe_one, cfg, conv)
                        self.assertEqual(a, b, (strip, smart, mx))

    def test_on_replaces_and_logs(self):
        gl = table(("黃福縣", "宏福苑"), ("Mangus", "Angus"))
        cfg = dict(LEGACY, max_chars=18)
        srt, logs, kw = run_transcribe(g.App.transcribe_one, cfg, None, gl)
        body = "".join(t for _, _, t in srt_entries(srt))
        self.assertTrue(body.startswith("大埔宏福苑今日"), body)
        self.assertEqual(body.count("宏福苑"), 2)
        self.assertEqual(body.count("Angus"), 2)
        self.assertIn("Mangusta", body)                   # 成個字配對：唔會改
        self.assertIn("黃福縣唔同", body)                  # 「黃福，縣」中間有標點 → 唔改 (移除標點後先黐埋)
        self.assertIn("  詞庫替換：黃福縣→宏福苑 2 次、Mangus→Angus 2 次 (共 4 次)", logs)
        self.assertEqual(kw["hotwords"], cfg["prompt"], "冇勾選 hotwords：同以前一樣")
        prev = None
        for a, b, _ in srt_entries(srt):
            self.assertLess(a, b)
            if prev:
                self.assertLessEqual(prev, a, "字幕之間唔可以重疊")
            prev = b

    def test_hotwords_passed(self):
        gl = table(("黃福縣", "宏福苑"))
        _, _, kw = run_transcribe(g.App.transcribe_one, dict(g.DEFAULTS), None, gl, hotwords="提示 宏福苑")
        self.assertEqual(kw["hotwords"], "提示 宏福苑")
        self.assertEqual(kw["initial_prompt"], g.DEFAULTS["prompt"])

    @unittest.skipUnless(S2HK, "未安裝 opencc")
    def test_after_opencc(self):
        segs = [[(" 大埔", 0.0, 0.8), ("黄福", 0.8, 1.4), ("县", 1.4, 1.7), ("火警", 1.7, 2.3)]]
        with tempfile.TemporaryDirectory() as d:
            p = write(d, "黃福縣=宏福苑\n")
            gl = g.load_replacements(p, S2HK)
        chars = g.segment_to_chars(seg(segs[0]), S2HK)
        self.assertEqual(g.tidy(txt(g.apply_replacements(chars, gl)), True), "大埔宏福苑火警")


class WorkFlow(unittest.TestCase):
    """跑成個 App.work (唔使 tk 視窗)，檢查設定點樣傳落模型。"""

    def run_work(self, cfg):
        app = g.App.__new__(g.App)
        app.q = queue.Queue()
        model = FakeModel(make_segments())
        tok = NS(encode=lambda s, add_special_tokens=True: NS(ids=list(s)))
        model.hf_tokenizer = tok
        app.model_key = ("fake", "cpu", "int8")
        app.load_model = lambda c: model
        with tempfile.TemporaryDirectory() as d:
            clip = os.path.join(d, "clip.wav")
            cfg = dict(cfg, to_traditional=False)
            if cfg.get("glossary_path") == "EXAMPLE":
                cfg["glossary_path"] = os.path.join(ROOT, "glossary_example.txt")
            g.App.work(app, cfg, [clip])
            with open(os.path.join(d, "clip.srt"), encoding="utf-8") as f:
                srt = f.read()
        logs = []
        while not app.q.empty():
            k, v = app.q.get()
            if k == "log":
                logs.append(v)
        return srt, logs, model.kwargs

    def test_default_settings(self):
        srt, logs, kw = self.run_work(dict(LEGACY))
        self.assertEqual(kw["hotwords"], g.DEFAULTS["prompt"])
        self.assertIn("黃福縣", srt)
        self.assertFalse(any("詞庫" in m for m in logs), logs)
        self.assertIn("全部完成。", logs)

    def test_glossary_on(self):
        srt, logs, kw = self.run_work(dict(LEGACY, use_glossary=True, glossary_path="EXAMPLE"))
        self.assertEqual(kw["hotwords"], g.DEFAULTS["prompt"])
        self.assertIn("宏福苑", srt)
        self.assertTrue(any("詞庫替換：黃福縣→宏福苑 2 次" in m for m in logs), logs)

    def test_glossary_hotwords_on(self):
        _, logs, kw = self.run_work(dict(LEGACY, use_glossary=True, glossary_path="EXAMPLE",
                                         glossary_hotwords=True))
        self.assertEqual(kw["hotwords"], g.DEFAULTS["prompt"] + " 宏福苑、Angus")
        self.assertTrue(any("加入 hotwords" in m for m in logs), logs)

    def test_hotwords_ignored_without_glossary(self):
        _, _, kw = self.run_work(dict(LEGACY, glossary_hotwords=True))
        self.assertEqual(kw["hotwords"], g.DEFAULTS["prompt"])


if __name__ == "__main__":
    print("opencc：", "已安裝" if S2HK else "未安裝 (略過真實繁體轉換測試)")
    gl = table(("黃福縣", "宏福苑"), ("Mangus", "Angus"))
    chars = g.segment_to_chars(seg(SEGMENTS[0]), None)
    print("示範：")
    print("  原本:", g.tidy(txt(chars), True))
    print("  詞庫:", g.tidy(txt(g.apply_replacements(chars, gl)), True))
    unittest.main(verbosity=1)
