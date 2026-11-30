"""輸出安全測試：唔覆寫現有字幕、中途停止 / 出錯都保存已完成部分、洩漏警告存檔。
執行：python tests/test_output_safety.py   (唔需要 GPU / 模型 / pytest)"""
import os
import queue
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_glossary as tg  # noqa: E402  (共用假模型 / 假 segment)
import test_prompt_leak as tp  # noqa: E402

g = tg.g
OLD_PROMPT = tp.PROMPT


def touch(path, content="舊內容"):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def three_segments():
    return [
        tg.seg([(" 第一", 0.0, 0.5), ("段", 0.5, 1.0)]),
        tg.seg([(" 第二", 10.0, 10.5), ("段", 10.5, 11.0)]),
        tg.seg([(" 第三", 20.0, 20.5), ("段", 20.5, 21.0)]),
    ]


class HookModel(tg.FakeModel):
    """每交出一個 segment 之後行一次 hook(第幾個)，用嚟模擬中途停止 / 出錯 / 檢查暫存檔。"""

    def __init__(self, segments, hook):
        super().__init__(segments)
        self.hook = hook

    def transcribe(self, path, **kw):
        self.kwargs = kw

        def gen():
            for i, s in enumerate(self.segments, 1):
                yield s
                self.hook(i)
        return gen(), NS(duration=self.duration)


def fake_self(stop=None):
    logs = []
    return NS(q=queue.Queue(), say=logs.append, stop_event=stop or threading.Event()), logs


def run(d, model, cfg=None, self_=None, out_base=None, name="clip.wav"):
    cfg = cfg or dict(g.DEFAULTS)
    if self_ is None:
        self_, logs = fake_self()
    else:
        logs = None
    path = os.path.join(d, name)
    done = g.App.transcribe_one(self_, model, path, cfg, None, g.make_line_splitter(cfg), None, None, out_base)
    return done, logs


# ================================================================ 輸出檔名
class PlanOutputs(unittest.TestCase):
    def test_default_same_name(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.mp4"), os.path.join(d, "b.wav")
            self.assertEqual(g.plan_outputs([a, b]), [os.path.join(d, "a"), os.path.join(d, "b")])
            self.assertEqual(g.find_existing_outputs([a, b]), [])

    def test_existing_found(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.mp4")
            srt, txt = touch(os.path.join(d, "a.srt")), touch(os.path.join(d, "a.txt"))
            self.assertEqual(g.find_existing_outputs([a]), [srt])
            self.assertEqual(g.find_existing_outputs([a], save_txt=True), [srt, txt])

    def test_overwrite_mode_keeps_name(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.mp4")
            touch(os.path.join(d, "a.srt"))
            self.assertEqual(g.plan_outputs([a], rename=False), [os.path.join(d, "a")])

    def test_rename_mode_skips_existing(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.mp4")
            touch(os.path.join(d, "a.srt"))
            self.assertEqual(g.plan_outputs([a], rename=True), [os.path.join(d, "a_2")])
            touch(os.path.join(d, "a_2.srt"))
            self.assertEqual(g.plan_outputs([a], rename=True), [os.path.join(d, "a_3")])

    def test_rename_mode_checks_txt_only_when_saving_txt(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.mp4")
            touch(os.path.join(d, "a.txt"))                  # 用戶自己嘅筆記
            self.assertEqual(g.plan_outputs([a], save_txt=False, rename=True), [os.path.join(d, "a")])
            self.assertEqual(g.plan_outputs([a], save_txt=True, rename=True), [os.path.join(d, "a_2")])

    def test_same_stem_in_one_batch_never_collides(self):
        with tempfile.TemporaryDirectory() as d:
            files = [os.path.join(d, n) for n in ("a.mp4", "a.wav", "a.mp4")]
            for rename in (False, True):
                self.assertEqual(g.plan_outputs(files, rename=rename),
                                 [os.path.join(d, "a"), os.path.join(d, "a_2"), os.path.join(d, "a_3")])

    def test_batch_collision_plus_existing(self):
        with tempfile.TemporaryDirectory() as d:
            files = [os.path.join(d, n) for n in ("a.mp4", "a.wav")]
            touch(os.path.join(d, "a.srt"))
            touch(os.path.join(d, "a_2.srt"))
            self.assertEqual(g.plan_outputs(files, rename=True), [os.path.join(d, "a_3"), os.path.join(d, "a_4")])


# ================================================================ 寫檔 helper
class Writers(unittest.TestCase):
    def test_fix_overlaps_same_as_before_and_no_mutation(self):
        entries = [[0.0, 1.5, "a"], [1.0, 2.0, "b"], [2.0, 2.0, "c"], [5.0, 6.0, "d"]]
        ref = [list(e) for e in entries]
        for i in range(len(ref) - 1):                          # v1.5 原本嘅寫法
            if ref[i][1] > ref[i + 1][0]:
                ref[i][1] = ref[i + 1][0]
            if ref[i][1] <= ref[i][0]:
                ref[i][1] = ref[i][0] + 0.2
        before = [list(e) for e in entries]
        self.assertEqual(g.fix_overlaps(entries), ref)
        self.assertEqual(entries, before)

    def test_fix_overlaps_v2_zero_duration_does_not_recreate_overlap(self):
        # v2 修正：v1.7 嗰版喺呢個情況會將第一段變成 [0, 0.2]，同第二段重疊。
        entries = [[0.0, 0.0, "a"], [0.1, 0.2, "b"]]
        self.assertEqual(g.fix_overlaps(entries), [[0.0, 0.1, "a"], [0.1, 0.2, "b"]])
        # 最後一段零長度：照樣加 0.2 秒
        self.assertEqual(g.fix_overlaps([[0.0, 1.0, "a"], [2.0, 2.0, "b"]]),
                         [[0.0, 1.0, "a"], [2.0, 2.2, "b"]])

    def test_fix_overlaps_never_overlaps(self):
        cases = [
            [[0.0, 0.0, "a"], [0.05, 0.1, "b"], [0.1, 0.2, "c"]],
            [[1.0, 1.0, "a"], [1.0, 2.0, "b"]],
            [[0.0, 5.0, "a"], [1.0, 2.0, "b"], [2.0, 2.0, "c"]],
        ]
        for entries in cases:
            out = g.fix_overlaps(entries)
            for a, b in zip(out, out[1:]):
                self.assertLessEqual(a[1], b[0] + 1e-9, (entries, out))

    def test_write_srt_atomic_leaves_no_tmp(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.partial.srt")
            g.write_srt(p, [[0.0, 1.0, "甲"], [1.0, 2.0, "乙"]], atomic=True)
            self.assertEqual(sorted(os.listdir(d)), ["x.partial.srt"])
            self.assertEqual(read(p), "1\n00:00:00,000 --> 00:00:01,000\n甲\n\n2\n00:00:01,000 --> 00:00:02,000\n乙\n\n")

    def test_write_warnings(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a.warnings.txt")
            self.assertFalse(g.write_warnings(p, "a.mp4", "a.srt", []))
            self.assertFalse(os.path.exists(p))
            self.assertTrue(g.write_warnings(p, "/x/a.mp4", "/x/a.srt", ["  ⚠ 疑似提示詞洩漏 00:00:30,000"]))
            text = read(p)
            self.assertTrue(text.startswith(g.WARN_HEADER))
            self.assertIn("# 來源：a.mp4", text)
            self.assertIn("# 共 1 段", text)
            self.assertIn("\n⚠ 疑似提示詞洩漏 00:00:30,000\n", text)
            self.assertFalse(g.write_warnings(p, "a.mp4", "a.srt", []))       # 今次冇警告 → 刪走舊清單
            self.assertFalse(os.path.exists(p))

    def test_write_warnings_never_deletes_foreign_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = touch(os.path.join(d, "a.warnings.txt"), "我自己嘅筆記")
            g.write_warnings(p, "a.mp4", "a.srt", [])
            self.assertEqual(read(p), "我自己嘅筆記")


# ================================================================ transcribe_one
class TranscribeOne(unittest.TestCase):
    def test_completed_returns_true_and_no_partial(self):
        with tempfile.TemporaryDirectory() as d:
            done, logs = run(d, tg.FakeModel(three_segments()))
            self.assertIs(done, True)
            self.assertEqual(sorted(os.listdir(d)), ["clip.srt"])
            self.assertIn("第三段", read(os.path.join(d, "clip.srt")))

    def test_out_base(self):
        with tempfile.TemporaryDirectory() as d:
            old = touch(os.path.join(d, "clip.srt"))
            done, logs = run(d, tg.FakeModel(three_segments()), dict(g.DEFAULTS, save_txt=True),
                             out_base=os.path.join(d, "clip_2"))
            self.assertEqual(read(old), "舊內容", "舊字幕唔可以郁")
            self.assertEqual(sorted(os.listdir(d)), ["clip.srt", "clip_2.srt", "clip_2.txt"])
            self.assertTrue(any(m.startswith("  完成 → ") and m.endswith("clip_2.srt (3 行)") for m in logs), logs)

    def test_stop_midway_keeps_partial_and_old_srt(self):
        with tempfile.TemporaryDirectory() as d:
            old = touch(os.path.join(d, "clip.srt"))
            touch(os.path.join(d, "clip.txt"))
            self_, logs = fake_self()
            model = HookModel(three_segments(), lambda i: None)
            # 第一段處理完之後撳停止
            orig = g.App._handle_segment

            def handle(s, seg, *a):
                orig(s, seg, *a)
                if seg.start == 10.0:
                    self_.stop_event.set()
            g.App._handle_segment = handle
            try:
                done, _ = run(d, model, dict(g.DEFAULTS, save_txt=True), self_)
            finally:
                g.App._handle_segment = orig
            self.assertIs(done, False)
            self.assertEqual(read(old), "舊內容", "停止嘅時候唔可以覆寫舊字幕")
            self.assertEqual(read(os.path.join(d, "clip.txt")), "舊內容")
            part = read(os.path.join(d, "clip.partial.srt"))
            self.assertIn("第一段", part)
            self.assertIn("第二段", part)
            self.assertNotIn("第三段", part)
            self.assertTrue(any("已停止：轉錄到 00:00:11,000，已完成嘅 2 行已儲存" in m for m in logs), logs)
            self.assertFalse(any("完成 →" in m for m in logs), logs)

    def test_stop_already_set_stops_after_first_segment(self):
        with tempfile.TemporaryDirectory() as d:
            stop = threading.Event()
            stop.set()
            self_, logs = fake_self(stop)
            done, _ = run(d, tg.FakeModel(three_segments()), None, self_)
            self.assertIs(done, False)
            self.assertEqual(sorted(os.listdir(d)), ["clip.partial.srt"])

    def test_no_stop_event_attribute_is_fine(self):
        with tempfile.TemporaryDirectory() as d:
            logs = []
            self_ = NS(q=queue.Queue(), say=logs.append)          # 舊測試嘅假 self，冇 stop_event
            done, _ = run(d, tg.FakeModel(three_segments()), None, self_)
            self.assertIs(done, True)

    def test_periodic_partial_written_then_removed(self):
        seen = []
        with tempfile.TemporaryDirectory() as d:
            part = os.path.join(d, "clip.partial.srt")
            model = HookModel(three_segments(), lambda i: seen.append(read(part) if os.path.exists(part) else None))
            old_interval, g.PARTIAL_INTERVAL = g.PARTIAL_INTERVAL, 0
            try:
                done, _ = run(d, model)
            finally:
                g.PARTIAL_INTERVAL = old_interval
            self.assertIs(done, True)
            self.assertEqual(len(seen), 3)
            self.assertIn("第一段", seen[0])
            self.assertNotIn("第二段", seen[0])
            self.assertIn("第二段", seen[1])
            self.assertEqual(sorted(os.listdir(d)), ["clip.srt"], "完成之後要刪走暫存檔")

    def test_interval_none_disables_partial(self):
        seen = []
        with tempfile.TemporaryDirectory() as d:
            part = os.path.join(d, "clip.partial.srt")
            model = HookModel(three_segments(), lambda i: seen.append(os.path.exists(part)))
            old_interval, g.PARTIAL_INTERVAL = g.PARTIAL_INTERVAL, None
            try:
                run(d, model)
            finally:
                g.PARTIAL_INTERVAL = old_interval
            self.assertEqual(seen, [False, False, False])

    def test_error_midway_saves_partial_and_reraises(self):
        def boom(i):
            if i == 2:
                raise RuntimeError("CUDA failed with error out of memory")
        with tempfile.TemporaryDirectory() as d:
            old = touch(os.path.join(d, "clip.srt"))
            self_, logs = fake_self()
            with self.assertRaises(RuntimeError):
                run(d, HookModel(three_segments(), boom), None, self_)
            self.assertEqual(read(old), "舊內容")
            part = read(os.path.join(d, "clip.partial.srt"))
            self.assertIn("第二段", part)
            self.assertNotIn("第三段", part)
            self.assertTrue(any("出錯前已轉錄嘅 2 行已儲存" in m for m in logs), logs)

    def test_error_before_any_segment_writes_nothing(self):
        class Bad:
            def transcribe(self, path, **kw):
                def gen():
                    raise RuntimeError("boom")
                    yield
                return gen(), NS(duration=1.0)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                run(d, Bad())
            self.assertEqual(os.listdir(d), [])


class WarningsFile(unittest.TestCase):
    CFG = dict(g.DEFAULTS, prompt=OLD_PROMPT)

    def test_written_when_leak_found(self):
        with tempfile.TemporaryDirectory() as d:
            done, logs = run(d, tg.FakeModel(tp.leak_segments()), self.CFG)
            w = os.path.join(d, "clip.warnings.txt")
            text = read(w)
            self.assertIn("# 字幕：clip.srt", text)
            self.assertIn("疑似提示詞洩漏 00:00:30,000 → 00:00:34,200", text)
            self.assertIn(f"  ⚠ 警告清單已儲存 → {w}", logs)

    def test_not_written_when_clean_and_stale_removed(self):
        with tempfile.TemporaryDirectory() as d:
            run(d, tg.FakeModel(tp.leak_segments()), self.CFG)
            self.assertTrue(os.path.exists(os.path.join(d, "clip.warnings.txt")))
            done, logs = run(d, tg.FakeModel(three_segments()), self.CFG)
            self.assertEqual(sorted(os.listdir(d)), ["clip.srt"])
            self.assertFalse(any("警告清單" in m for m in logs), logs)

    def test_leak_check_off_touches_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            w = touch(os.path.join(d, "clip.warnings.txt"), g.WARN_HEADER + "\n舊警告")
            run(d, tg.FakeModel(tp.leak_segments()), dict(self.CFG, leak_check=False))
            self.assertEqual(read(w), g.WARN_HEADER + "\n舊警告")

    def test_follows_out_base(self):
        with tempfile.TemporaryDirectory() as d:
            run(d, tg.FakeModel(tp.leak_segments()), self.CFG, out_base=os.path.join(d, "clip_2"))
            self.assertEqual(sorted(os.listdir(d)), ["clip_2.srt", "clip_2.warnings.txt"])

    def test_stopped_run_points_at_partial(self):
        with tempfile.TemporaryDirectory() as d:
            self_, logs = fake_self()
            orig = g.App._handle_segment

            def handle(s, seg, *a):
                orig(s, seg, *a)
                if seg.start == 30.0:
                    self_.stop_event.set()
            g.App._handle_segment = handle
            try:
                done, _ = run(d, tg.FakeModel(tp.leak_segments()), self.CFG, self_)
            finally:
                g.App._handle_segment = orig
            self.assertIs(done, False)
            self.assertIn("# 字幕：clip.partial.srt", read(os.path.join(d, "clip.warnings.txt")))


# ================================================================ App.work
class WorkFlow(unittest.TestCase):
    def make_app(self, model):
        app = g.App.__new__(g.App)
        app.q = queue.Queue()
        app.stop_event = threading.Event()
        model.hf_tokenizer = NS(encode=lambda s, add_special_tokens=True: NS(ids=list(s)))
        app.model_key = ("fake", "cpu", "int8")
        app.load_model = lambda c: model
        return app

    def logs(self, app):
        out = []
        while not app.q.empty():
            k, v = app.q.get()
            if k == "log":
                out.append(v)
        return out

    def test_same_stem_batch_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            app = self.make_app(tg.FakeModel(three_segments()))
            files = [os.path.join(d, "a.mp4"), os.path.join(d, "a.wav")]
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), files)
            self.assertEqual(sorted(os.listdir(d)), ["a.srt", "a_2.srt"])
            logs = self.logs(app)
            self.assertIn("  為免覆寫，輸出檔名改為 a_2.srt", logs)
            self.assertIn("全部完成。", logs)

    def test_rename_plan_keeps_old_srt(self):
        with tempfile.TemporaryDirectory() as d:
            old = touch(os.path.join(d, "a.srt"))
            app = self.make_app(tg.FakeModel(three_segments()))
            files = [os.path.join(d, "a.mp4")]
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), files, g.plan_outputs(files, rename=True))
            self.assertEqual(read(old), "舊內容")
            self.assertIn("第一段", read(os.path.join(d, "a_2.srt")))

    def test_overwrite_plan_replaces_old_srt(self):
        with tempfile.TemporaryDirectory() as d:
            old = touch(os.path.join(d, "a.srt"))
            app = self.make_app(tg.FakeModel(three_segments()))
            files = [os.path.join(d, "a.mp4")]
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), files, g.plan_outputs(files, rename=False))
            self.assertIn("第一段", read(old))
            self.assertEqual(os.listdir(d), ["a.srt"])

    def test_stop_skips_remaining_files(self):
        with tempfile.TemporaryDirectory() as d:
            app = None

            def hook(i):
                if i == 1:
                    app.stop_event.set()
            # hook 喺第一段交出之後先行，所以要到第二段處理完先會見到停止
            app = self.make_app(HookModel(three_segments(), hook))
            files = [os.path.join(d, n) for n in ("a.mp4", "b.mp4", "c.mp4")]
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), files)
            self.assertEqual(sorted(os.listdir(d)), ["a.partial.srt"])
            logs = self.logs(app)
            self.assertIn("已停止（完成 0/3 個檔案）。", logs)
            self.assertNotIn("全部完成。", logs)
            self.assertFalse(any("b.mp4" in m for m in logs), logs)

    def test_stop_between_files(self):
        with tempfile.TemporaryDirectory() as d:
            app = None

            def hook(i):
                if i == 3:                                   # 第一個檔案最後一段之後
                    app.stop_event.set()
            app = self.make_app(HookModel(three_segments(), hook))
            files = [os.path.join(d, n) for n in ("a.mp4", "b.mp4")]
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), files)
            self.assertEqual(sorted(os.listdir(d)), ["a.srt"])
            self.assertIn("已停止（完成 1/2 個檔案）。", self.logs(app))

    def test_done_signal_always_sent(self):
        with tempfile.TemporaryDirectory() as d:
            app = self.make_app(tg.FakeModel(three_segments()))
            app.stop_event.set()
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), [os.path.join(d, "a.mp4")])
            kinds = []
            while not app.q.empty():
                kinds.append(app.q.get()[0])
            self.assertEqual(kinds[-1], "done")
            self.assertEqual(os.listdir(d), [])

    def test_one_bad_file_does_not_abort_batch_v2(self):
        # v2：中間一個檔案出錯，記低、跳過、繼續轉下一個，唔會拖死成批。
        class FlakyModel(tg.FakeModel):
            def __init__(self):
                super().__init__(three_segments())
                self.calls = 0

            def transcribe(self, path, **kw):
                self.calls += 1
                if "b.mp4" in path:
                    raise RuntimeError("decode failed")
                return super().transcribe(path, **kw)

        with tempfile.TemporaryDirectory() as d:
            app = self.make_app(FlakyModel())
            files = [os.path.join(d, n) for n in ("a.mp4", "b.mp4", "c.mp4")]
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), files)
            self.assertEqual(sorted(os.listdir(d)), ["a.srt", "c.srt"])
            logs = self.logs(app)
            self.assertTrue(any("跳過 b.mp4" in m for m in logs), logs)
            self.assertTrue(any("完成 2 個檔案，失敗 1 個" in m for m in logs), logs)
            self.assertNotIn("全部完成。", logs)

    def _mps_app(self, mps_fail_on, cpu_fail_on):
        class PathModel(tg.FakeModel):
            def __init__(self, fail_on):
                super().__init__(three_segments())
                self.fail_on, self.paths = fail_on, []

            def transcribe(self, path, **kw):
                self.paths.append(os.path.basename(path))
                if any(n in path for n in self.fail_on):
                    raise RuntimeError("Invalid data found when processing input")
                return super().transcribe(path, **kw)

        mps, cpu = PathModel(mps_fail_on), PathModel(cpu_fail_on)
        app = self.make_app(mps)
        app.model_key = ("large-v3", "mps", "float16")
        loads = []
        app.load_model = lambda c: loads.append(c["device"]) or mps
        app._cpu_model = (g.DEFAULTS["model"], cpu)          # 後備 CPU 模型 (唔使真係載入)
        return app, mps, cpu, loads

    def test_mps_bad_file_does_not_switch_rest_of_batch_to_cpu_v205(self):
        # v2.0.5：mps 遇到壞檔案 (任何錯誤都當 GPU 錯誤)，只係嗰個檔案用 CPU 重試，
        # 下一個檔案照用 mps，唔會成批餘下檔案都變 CPU。
        with tempfile.TemporaryDirectory() as d:
            app, mps, cpu, loads = self._mps_app(["b.mp4"], ["b.mp4"])
            files = [os.path.join(d, n) for n in ("a.mp4", "b.mp4", "c.mp4")]
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), files)
            self.assertEqual(sorted(os.listdir(d)), ["a.srt", "c.srt"])
            self.assertEqual(mps.paths, ["a.mp4", "b.mp4", "c.mp4"])   # c 仲係用 mps
            self.assertEqual(cpu.paths, ["b.mp4"])                      # CPU 只係重試 b
            self.assertEqual(loads, ["auto"])                           # 只有開頭嗰次，冇換走 mps 模型
            self.assertEqual(app.model_key[1], "mps")
            logs = self.logs(app)
            self.assertTrue(any("跳過 b.mp4" in m for m in logs), logs)
            self.assertTrue(any("完成 2 個檔案，失敗 1 個" in m for m in logs), logs)

    def test_mps_error_cpu_retry_succeeds_then_back_to_mps_v205(self):
        with tempfile.TemporaryDirectory() as d:
            app, mps, cpu, loads = self._mps_app(["b.mp4"], [])
            files = [os.path.join(d, n) for n in ("a.mp4", "b.mp4", "c.mp4")]
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), files)
            self.assertEqual(sorted(os.listdir(d)), ["a.srt", "b.srt", "c.srt"])
            self.assertEqual(mps.paths, ["a.mp4", "b.mp4", "c.mp4"])
            self.assertEqual(cpu.paths, ["b.mp4"])
            logs = self.logs(app)
            self.assertIn("全部完成。", logs)
            speeds = [m for m in logs if m.startswith("  用時")]
            self.assertEqual(["(cpu" in m for m in speeds], [False, True, False], speeds)

    def test_cuda_error_still_switches_to_cpu(self):
        # CUDA 嘅行為唔變：函式庫問題會一直出，所以餘下檔案都用 CPU。
        class CudaFail(tg.FakeModel):
            def transcribe(self, path, **kw):
                raise RuntimeError("Library cublas64_12.dll is not found")

        with tempfile.TemporaryDirectory() as d:
            gpu, cpu = CudaFail(three_segments()), tg.FakeModel(three_segments())
            app = self.make_app(gpu)
            app.model_key = ("large-v3", "cuda", "float16")

            def load(c):
                if c["device"] != "cpu":                   # work() 開頭嗰次：GPU 模型
                    return gpu
                app.model_key = ("large-v3", "cpu", "int8")
                return cpu
            app.load_model = load
            files = [os.path.join(d, n) for n in ("a.mp4", "b.mp4")]
            g.App.work(app, dict(g.DEFAULTS, to_traditional=False), files)
            self.assertEqual(sorted(os.listdir(d)), ["a.srt", "b.srt"])
            self.assertEqual(app.model_key[1], "cpu")
            self.assertIn("全部完成。", self.logs(app))


if __name__ == "__main__":
    unittest.main(verbosity=1)
