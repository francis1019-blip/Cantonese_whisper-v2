"""提示詞 / 熱詞分開設定 + 洩漏偵測測試。執行：python tests/test_prompt_leak.py   (唔需要 GPU / 模型 / pytest)"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_glossary as tg  # noqa: E402  (共用假模型 / 假 segment / 舊版 transcribe_one)

g = tg.g
S2HK = tg.S2HK
LEGACY = tg.LEGACY
PROMPT = "以下係香港廣東話新聞，請用繁體中文書寫。"   # 實際出現洩漏嘅舊預設提示詞 (指令句)
BASE = dict(g.DEFAULTS, prompt=PROMPT)
HOT = "李家超 立法會 港珠澳大橋 啟德"


def leak_segments():
    """第二段係照抄提示詞 (模擬洩漏)，其餘係正常對白。"""
    return [
        tg.seg([(" 今日", 0.0, 0.5), ("天氣", 0.5, 1.0), ("晴朗，", 1.0, 1.6), ("氣溫", 1.6, 2.0), ("廿八度。", 2.0, 2.8)]),
        tg.seg([(" 這是", 30.0, 30.6), ("香港", 30.6, 31.0), ("廣東話", 31.0, 31.8), ("新聞，", 31.8, 32.4),
                ("請以", 32.4, 32.9), ("繁體", 32.9, 33.3), ("中文", 33.3, 33.7), ("書寫", 33.7, 34.2)]),
        tg.seg([(" 李家超", 60.0, 60.8), ("今日", 60.8, 61.2), ("出席", 61.2, 61.6), ("立法會", 61.6, 62.3),
                ("會議。", 62.3, 63.0)]),
    ]


class FakeLeakModel(tg.FakeModel):
    pass


def run_one(cfg, segments, converter=None, glossary=None, hotwords=None):
    """跑 App.transcribe_one，回傳 (srt, logs, kwargs)"""
    import queue
    from types import SimpleNamespace as NS
    logs = []
    self_ = NS(q=queue.Queue(), say=logs.append)
    model = FakeLeakModel(segments)
    splitter = g.make_line_splitter(cfg, converter)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "clip.wav")
        g.App.transcribe_one(self_, model, path, cfg, converter, splitter, glossary, hotwords)
        with open(os.path.join(d, "clip.srt"), encoding="utf-8") as f:
            srt = f.read()
    return srt, logs, model.kwargs


# ================================================================ 偵測規則
class PromptRule(unittest.TestCase):
    def setUp(self):
        self.det = g.LeakDetector(PROMPT)

    def test_exact_copy(self):
        self.assertEqual(self.det.check(PROMPT)[0], "提示詞")

    def test_reported_case_paraphrase(self):
        # 實際遇到嘅洩漏：唔係逐字照抄，而係改寫咗幾個字
        self.assertIsNotNone(self.det.check("這是香港廣東話新聞，請以繁體中文書寫"))

    def test_partial_copy(self):
        self.assertIsNotNone(self.det.check("香港廣東話新聞請用繁體"))

    def test_embedded_in_dialogue(self):
        self.assertIsNotNone(self.det.check("記者報道。以下係香港廣東話新聞，請用繁體中文書寫。"))

    # ---- 洩漏夾喺長段落入面 (同一個 segment 前後有真對白)
    REAL1 = "政府今日公布最新失業率數字為百分之三點二，"
    REAL2 = "較上月上升零點一個百分點，財政司司長表示會密切留意，"
    LEAK = "這是香港廣東話新聞，請以繁體中文書寫"

    def test_paraphrase_inside_long_segment(self):
        for s in (self.REAL1 + self.LEAK,
                  self.REAL1 + self.REAL2 + self.LEAK,
                  self.LEAK + self.REAL1 + self.REAL2,
                  self.REAL1 + self.LEAK + self.REAL2):
            hit = self.det.check(s)
            self.assertIsNotNone(hit, s)
            self.assertEqual(hit[0], "提示詞")

    def test_long_real_dialogue_not_flagged(self):
        for s in (self.REAL1 + self.REAL2,
                  "教育局表示，中文科考試要求考生用繁體中文書寫答案，香港考評局會檢討安排",
                  "呢個係香港電台嘅廣東話新聞節目，請留意收聽",
                  "香港新聞行政人員協會今日發表聲明，請政府盡快交代事件",
                  "以下係今日嘅主要新聞，香港天文台預料今晚有雨",
                  "學生要用繁體字書寫中文作文，廣東話口語唔可以用",
                  "香港廣東話同廣州廣東話有少少唔同，新聞報道多數用書面語，請大家留意"):
            self.assertIsNone(self.det.check(s), s)

    def test_default_prompt_long_segments(self):
        det = g.LeakDetector(g.DEFAULTS["prompt"])
        self.assertIsNotNone(det.check(self.REAL1 + self.REAL2 + "各位觀眾晚安歡迎收看新聞" + self.REAL1))
        for s in ("多謝各位觀眾收看，下次新聞時間係晚上十一點",       # 常見收場白：唔應該警告
                  "各位觀眾，今晚頭條新聞係政府公布失業率",
                  "歡迎收看六點半新聞報道",
                  self.REAL1 + self.REAL2):
            self.assertIsNone(det.check(s), s)

    def test_long_prompt_and_segment_fast(self):
        import time
        det = g.LeakDetector("香港新聞報道" + "甲乙丙丁戊己庚辛壬癸" * 20)
        t = time.perf_counter()
        for _ in range(20):
            self.assertIsNone(det.check("今日天氣晴朗氣溫廿八度" * 30))
        self.assertLess(time.perf_counter() - t, 5.0)

    def test_punct_and_space_ignored(self):
        self.assertIsNotNone(self.det.check("以下 係 香港廣東話新聞 請用繁體中文書寫"))

    def test_normal_dialogue_not_flagged(self):
        for s in ("今日天氣晴朗，氣溫廿八度。", "香港新聞", "香港廣東話好難學", "新聞報道完畢",
                  "請大家用中文書寫申請表", "李家超今日出席立法會會議。"):
            self.assertIsNone(self.det.check(s), s)

    def test_short_or_empty_prompt_disabled(self):
        self.assertFalse(g.LeakDetector("新聞"))
        self.assertFalse(g.LeakDetector(""))
        self.assertIsNone(g.LeakDetector("新聞").check("新聞"))

    @unittest.skipUnless(S2HK, "未安裝 opencc")
    def test_simplified_prompt_vs_traditional_output(self):
        det = g.LeakDetector("以下系香港广东话新闻，请用繁体中文书写。", converter=S2HK)
        self.assertIsNotNone(det.check(PROMPT))


class HotwordRule(unittest.TestCase):
    def setUp(self):
        self.det = g.LeakDetector("", g.split_terms(HOT))

    def test_list_of_hotwords_flagged(self):
        kind, detail = self.det.check("李家超立法會港珠澳大橋")
        self.assertEqual(kind, "熱詞")
        self.assertIn("3 個熱詞", detail)

    def test_list_with_punct(self):
        self.assertIsNotNone(self.det.check("李家超、立法會、港珠澳大橋、啟德"))

    def test_hotwords_in_real_sentence_not_flagged(self):
        for s in ("李家超今日出席立法會會議", "李家超", "港珠澳大橋今日封橋", "啟德體育園同港珠澳大橋",
                  "立法會今日三讀通過條例草案，李家超表示歡迎"):
            self.assertIsNone(self.det.check(s), s)

    def test_repeated_single_term_not_flagged(self):
        self.assertIsNone(self.det.check("李家超李家超李家超"))

    def test_few_terms(self):
        self.assertFalse(g.LeakDetector("", ["李家超"]))        # 得 1 個熱詞：唔檢查
        det = g.LeakDetector("", ["李家超", "立法會"])         # 得 2 個：要 2 個都出現
        self.assertIsNotNone(det.check("李家超立法會"))
        self.assertIsNone(det.check("李家超李家超"))

    def test_split_terms(self):
        self.assertEqual(g.split_terms(" 李家超  立法會、宏福苑，Angus;啟德 "),
                         ["李家超", "立法會", "宏福苑", "Angus", "啟德"])
        self.assertEqual(g.split_terms(""), [])
        self.assertEqual(g.split_terms(None), [])

    def test_english_case_insensitive(self):
        det = g.LeakDetector("", ["Angus", "Carrie", "Legco"])
        self.assertIsNotNone(det.check("angus CARRIE legco"))


class MakeDetector(unittest.TestCase):
    def test_off(self):
        self.assertIsNone(g.make_leak_detector(dict(BASE, leak_check=False), HOT))

    def test_nothing_to_check(self):
        self.assertIsNone(g.make_leak_detector(dict(BASE, prompt=""), None))

    def test_separate_uses_hotwords_terms(self):
        det = g.make_leak_detector(dict(BASE, hotwords=HOT), HOT)
        self.assertEqual(len(det.terms), 4)
        self.assertTrue(det.prompt)

    def test_legacy_prompt_not_treated_as_terms(self):
        det = g.make_leak_detector(dict(BASE, separate_hotwords=False), PROMPT)
        self.assertEqual(det.terms, [])
        det = g.make_leak_detector(dict(BASE, separate_hotwords=False), PROMPT + " 宏福苑、Angus、啟德")
        self.assertEqual(sorted(det.terms), sorted(["宏福苑", "angus", "啟德"]))


# ================================================================ 提示詞 / 熱詞分配
class Resolve(unittest.TestCase):
    def test_defaults(self):
        self.assertTrue(g.DEFAULTS["separate_hotwords"])
        self.assertEqual(g.DEFAULTS["hotwords"], "")
        self.assertTrue(g.DEFAULTS["leak_check"])
        self.assertIsNone(g.base_hotwords(g.DEFAULTS))

    def test_default_prompt_is_natural_sentence(self):
        self.assertEqual(g.DEFAULTS["prompt"], "各位觀眾晚上好，歡迎收看新聞。")
        self.assertNotIn("請", g.DEFAULTS["prompt"])

    def test_separate(self):
        self.assertEqual(g.base_hotwords(dict(BASE, hotwords="  李家超 立法會 ")), "李家超 立法會")
        self.assertIsNone(g.base_hotwords(dict(BASE, hotwords="   ")))

    def test_legacy(self):
        self.assertEqual(g.base_hotwords(LEGACY), LEGACY["prompt"])
        self.assertIsNone(g.base_hotwords(dict(LEGACY, prompt="")))

    def test_old_settings_file_gets_new_defaults(self):
        old = {k: v for k, v in g.DEFAULTS.items() if k not in ("separate_hotwords", "hotwords", "leak_check")}
        cfg = dict(g.DEFAULTS)
        cfg.update(old)                       # App.__init__ 嘅做法
        self.assertTrue(cfg["separate_hotwords"])
        self.assertIsNone(g.base_hotwords(cfg))


class TranscribeOne(unittest.TestCase):
    def test_default_kwargs(self):
        _, _, kw = run_one(dict(BASE), leak_segments())
        self.assertEqual(kw["initial_prompt"], PROMPT)
        self.assertIsNone(kw["hotwords"])

    def test_hotwords_box(self):
        _, _, kw = run_one(dict(BASE, hotwords=HOT), leak_segments())
        self.assertEqual(kw["initial_prompt"], PROMPT)
        self.assertEqual(kw["hotwords"], HOT)

    def test_empty_prompt_with_hotwords(self):
        _, _, kw = run_one(dict(BASE, prompt="", hotwords=HOT), leak_segments())
        self.assertIsNone(kw["initial_prompt"])
        self.assertEqual(kw["hotwords"], HOT)

    def test_leak_warned_not_deleted(self):
        srt, logs, _ = run_one(dict(BASE), leak_segments())
        entries = tg.srt_entries(srt)
        body = "".join(t for _, _, t in entries)
        self.assertIn("這是香港廣東話新聞", body, "只警告，唔可以刪除")
        warns = [m for m in logs if "疑似提示詞洩漏" in m]
        self.assertEqual(len(warns), 1, logs)
        w = warns[0]
        self.assertIn("00:00:30,000 → 00:00:34,200", w)
        # 警告標明嘅 SRT 行號要對得上
        import re
        a, b = map(int, re.search(r"SRT 第 (\d+)(?:–(\d+))? 行", w).groups(default="0"))
        b = b or a
        leaked = "".join(entries[i - 1][2] for i in range(a, b + 1))
        self.assertTrue(leaked.startswith("這是香港") and leaked.endswith("書寫"), leaked)
        self.assertIn("  ⚠ 洩漏檢查：1 段疑似照抄提示詞 / 熱詞 (已保留，請人手檢查)：00:00:30,000", logs)

    def test_clean_file_summary(self):
        segs = [leak_segments()[0], leak_segments()[2]]
        _, logs, _ = run_one(dict(BASE, hotwords=HOT), segs)
        self.assertFalse(any("⚠" in m for m in logs), logs)
        self.assertIn("  洩漏檢查：未發現疑似照抄提示詞 / 熱詞", logs)

    def test_hotword_leak(self):
        segs = leak_segments() + [tg.seg([(" 李家超", 90.0, 90.6), ("立法會", 90.6, 91.2),
                                          ("港珠澳大橋", 91.2, 92.0), ("啟德", 92.0, 92.4)])]
        srt, logs, _ = run_one(dict(BASE, hotwords=HOT), segs)
        self.assertTrue(any("疑似熱詞洩漏 00:01:30,000" in m for m in logs), logs)
        self.assertIn("李家超立法會港珠澳大橋啟德", srt)

    def test_no_speech_prob_shown(self):
        segs = leak_segments()
        segs[1].no_speech_prob = 0.71
        _, logs, _ = run_one(dict(BASE), segs)
        self.assertTrue(any("no_speech 0.71" in m for m in logs), logs)

    def test_leak_check_off(self):
        _, logs, _ = run_one(dict(BASE, leak_check=False), leak_segments())
        self.assertFalse(any("洩漏" in m for m in logs), logs)

    def test_leak_after_real_speech_in_same_segment(self):
        seg = tg.seg([(" 政府", 10.0, 10.5), ("今日", 10.5, 11.0), ("公布", 11.0, 11.5), ("最新", 11.5, 12.0),
                      ("失業率", 12.0, 12.8), ("數字", 12.8, 13.3), ("為百分之三點二，", 13.3, 15.0),
                      ("這是", 15.0, 15.4), ("香港", 15.4, 15.8), ("廣東話", 15.8, 16.4), ("新聞，", 16.4, 17.0),
                      ("請以", 17.0, 17.4), ("繁體", 17.4, 17.8), ("中文", 17.8, 18.2), ("書寫", 18.2, 18.8)])
        srt, logs, _ = run_one(dict(BASE), [seg])
        self.assertTrue(any("疑似提示詞洩漏 00:00:10,000 → 00:00:18,800" in m for m in logs), logs)
        self.assertIn("百分之三點二", srt)
        self.assertIn("這是香港廣東話新聞", srt, "只警告，唔可以刪除")

    def test_srt_independent_of_leak_check(self):
        for base in (dict(BASE), LEGACY):
            a = run_one(dict(base, leak_check=False), leak_segments())
            b = run_one(dict(base, leak_check=True), leak_segments())
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[2], b[2])

    @unittest.skipUnless(S2HK, "未安裝 opencc")
    def test_detect_after_opencc(self):
        segs = [tg.seg([(" 以下系", 5.0, 5.6), ("香港", 5.6, 6.0), ("广东话", 6.0, 6.8), ("新闻，", 6.8, 7.4),
                        ("请用", 7.4, 7.9), ("繁体", 7.9, 8.3), ("中文", 8.3, 8.7), ("书写。", 8.7, 9.2)])]
        _, logs, _ = run_one(dict(BASE), segs, converter=S2HK)
        self.assertTrue(any("疑似提示詞洩漏 00:00:05,000" in m for m in logs), logs)


class Legacy(unittest.TestCase):
    """取消勾選「分開設定熱詞」：傳畀模型嘅參數同 SRT 要同 v1.4 完全一樣。"""

    def test_identical_to_v14(self):
        for leak in (False, True):
            for strip in (True, False):
                for mx in (6, 18):
                    cfg = dict(LEGACY, leak_check=leak, strip_punct=strip, max_chars=mx, nobreak_dict="")
                    a = tg.run_transcribe(tg.ref_transcribe_one, cfg)
                    b = tg.run_transcribe(g.App.transcribe_one, cfg)
                    self.assertEqual(a[0], b[0])           # SRT
                    self.assertEqual(a[2], b[2])           # 模型參數
                    if not leak:
                        self.assertEqual(a[1], b[1])       # log 都一樣

    def test_hotwords_box_ignored_in_legacy(self):
        _, _, kw = run_one(dict(LEGACY, hotwords=HOT), leak_segments())
        self.assertEqual(kw["hotwords"], LEGACY["prompt"])


class WorkFlow(tg.WorkFlow):
    """跑成個 App.work，檢查新設定點樣傳落模型。(繼承 run_work 同埋原本嘅舊模式測試)"""

    def test_new_defaults(self):
        _, logs, kw = self.run_work(dict(BASE))
        self.assertEqual(kw["initial_prompt"], PROMPT)
        self.assertIsNone(kw["hotwords"])
        self.assertIn(f"提示詞 (initial_prompt，只影響開頭)：{PROMPT}", logs)
        self.assertIn("熱詞 (hotwords，每段生效)：(無)", logs)

    def test_legacy_log_line(self):
        _, logs, _ = self.run_work(LEGACY)
        self.assertIn(f"提示詞 (initial_prompt / hotwords)：{LEGACY['prompt']}", logs)

    def test_glossary_terms_go_to_hotwords_box(self):
        _, logs, kw = self.run_work(dict(BASE, hotwords="李家超 宏福苑", use_glossary=True,
                                         glossary_path="EXAMPLE", glossary_hotwords=True))
        self.assertEqual(kw["initial_prompt"], PROMPT)
        self.assertEqual(kw["hotwords"], "李家超 宏福苑 Angus", "正字唔重複，唔會加落提示詞")

    def test_glossary_terms_with_empty_box(self):
        _, _, kw = self.run_work(dict(BASE, use_glossary=True, glossary_path="EXAMPLE",
                                      glossary_hotwords=True))
        self.assertEqual(kw["hotwords"], "宏福苑、Angus")

    def test_long_hotwords_warning(self):
        _, logs, _ = self.run_work(dict(BASE, hotwords="字" * 300))
        self.assertTrue(any("熱詞太長" in m for m in logs), logs)
        _, logs, _ = self.run_work(dict(BASE, hotwords=HOT))
        self.assertFalse(any("熱詞太長" in m for m in logs), logs)


if __name__ == "__main__":
    print("opencc：", "已安裝" if S2HK else "未安裝 (略過真實繁體轉換測試)")
    unittest.main(verbosity=1)
