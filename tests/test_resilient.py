"""mps 途中出錯時只將出事嗰段交畀 CPU (resilient_transcribe) 嘅測試。
執行：python tests/test_resilient.py   (唔需要 GPU / 模型 / pytest)"""
import os
import queue
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS

import_error = None
try:
    import numpy as np
except Exception as ex:                                   # 冇 numpy 就略過 (打包環境一定有)
    np, import_error = None, ex

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_glossary as tg  # noqa: E402

g = tg.g
SR = g.SAMPLE_RATE


def truth(n=40, length=8.0, gap=2.0, skip=()):
    """一條假錄音嘅「正確答案」：每 10 秒一句，每句 8 秒。skip = 冇人講嘢嘅句子編號。"""
    out = []
    for i in range(n):
        if i in skip:
            continue
        start = i * (length + gap)
        out.append((start, start + length, f"第{i}句"))
    return out


def make_audio(seconds):
    """每個 sample 嘅數值 = 佢喺成條錄音入面嘅位置，等假模型知道一截音訊由邊度開始。"""
    return np.arange(int(seconds * SR), dtype=np.float64)


class FakeEngine:
    """假 WhisperModel。fail_at：全局時間 (秒)，轉到開始時間 ≥ 呢個數嘅句子就拋錯 (每個數只拋一次)。
    always_fail：每次轉到呢啲句子都拋錯 (模擬某段內容一定令 GPU 出錯)。"""

    def __init__(self, name, sentences, total, fail_at=(), always_fail=(), fail_on_start=False):
        self.name, self.sentences, self.total = name, sentences, total
        self.fail_at, self.always_fail = sorted(fail_at), set(always_fail)
        self.fail_on_start = fail_on_start
        self.calls = []                                    # (全局開始秒數, kwargs)
        self.yielded = []                                  # 呢個引擎交出過嘅句子

    def transcribe(self, audio, **kw):
        if isinstance(audio, str):
            offset, length = 0.0, self.total
        else:
            offset = float(audio[0]) / SR if len(audio) else self.total
            length = len(audio) / SR
        self.calls.append((round(offset, 3), kw))
        if self.fail_on_start and not isinstance(audio, str):
            raise RuntimeError("cannot start")

        def gen():
            for start, end, text in self.sentences:
                if start < offset - 1e-6 or end > offset + length + 1e-6:
                    continue
                if text in self.always_fail:
                    raise RuntimeError("vector")
                if self.fail_at and start >= self.fail_at[0]:
                    self.fail_at.pop(0)
                    raise RuntimeError("vector")
                self.yielded.append(text)
                ls, le = start - offset, end - offset
                yield NS(start=ls, end=le, text=text, no_speech_prob=0.1,
                         words=[NS(word=text[:2], start=ls, end=(ls + le) / 2),
                                NS(word=text[2:], start=(ls + le) / 2, end=le)])
        return gen(), NS(duration=self.total)


def run(sentences, total=400.0, kwargs=None, max_failures=5, **gpu_opts):
    """max_failures 預設 5 (程式本身嘅預設值係 MAX_GPU_FAILURES，另有測試)。"""
    gpu = FakeEngine("gpu", sentences, total, **gpu_opts)
    cpu = FakeEngine("cpu", sentences, total)
    logs, loads = [], []

    def load_audio(path):
        loads.append(path)
        return make_audio(total)

    kwargs = kwargs if kwargs is not None else dict(language="yue", initial_prompt="提示詞", hotwords="熱詞")
    segments, info = g.resilient_transcribe(gpu, lambda: cpu, "clip.wav", kwargs, logs.append, load_audio,
                                            max_failures=max_failures)
    return list(segments), info, gpu, cpu, logs, loads


@unittest.skipIf(np is None, f"未安裝 numpy ({import_error})")
class Resilient(unittest.TestCase):
    def check_complete(self, out, sentences):
        self.assertEqual([s.text for s in out], [t for _, _, t in sentences], "每句都要出現一次，次序唔變")
        for s, (start, end, _) in zip(out, sentences):
            self.assertAlmostEqual(s.start, start, places=3)
            self.assertAlmostEqual(s.end, end, places=3)
            self.assertAlmostEqual(s.words[0].start, start, places=3)
            self.assertAlmostEqual(s.words[-1].end, end, places=3)
            self.assertEqual(s.no_speech_prob, 0.1)

    def test_no_error_is_a_plain_passthrough(self):
        sentences = truth()
        kwargs = dict(language="yue", initial_prompt="提示詞", hotwords="熱詞")
        out, info, gpu, cpu, logs, loads = run(sentences, kwargs=kwargs)
        self.check_complete(out, sentences)
        self.assertEqual(gpu.calls, [(0.0, kwargs)], "冇出錯：只呼叫一次，參數一樣")
        self.assertEqual((cpu.calls, logs, loads), ([], [], []), "冇出錯：唔讀音訊、唔用 CPU、唔出訊息")
        self.assertEqual(info.duration, 400.0)

    def test_one_error_midway(self):
        sentences = truth()
        out, info, gpu, cpu, logs, loads = run(sentences, fail_at=[150.0])
        self.check_complete(out, sentences)
        self.assertEqual(loads, ["clip.wav"], "音訊只讀一次")
        self.assertEqual(len(logs), 1)
        self.assertIn("⚠ GPU 喺 00:02:28,000 附近出錯 (vector)", logs[0])
        # CPU 只處理大約一分鐘，其餘都係 GPU
        # (cpu.yielded 多咗第 21 句：CPU 有轉到，但佢超過 60 秒邊界，冇被採用，留返畀 GPU)
        self.assertEqual(cpu.yielded, [f"第{i}句" for i in range(15, 22)])
        self.assertEqual(gpu.yielded, [f"第{i}句" for i in range(15)] + [f"第{i}句" for i in range(21, 40)])
        self.assertEqual([c[0] for c in cpu.calls], [148.0])
        self.assertEqual([c[0] for c in gpu.calls], [0.0, 208.0])

    def test_prompt_only_at_file_start(self):
        out, info, gpu, cpu, logs, loads = run(truth(), fail_at=[150.0])
        self.assertEqual(gpu.calls[0][1]["initial_prompt"], "提示詞")
        for _, kw in gpu.calls[1:] + cpu.calls:
            self.assertIsNone(kw["initial_prompt"], "中途接續唔再放提示詞")
            self.assertEqual(kw["hotwords"], "熱詞")
            self.assertEqual(kw["language"], "yue")

    def test_error_on_first_sentence(self):
        sentences = truth()
        out, *_ , logs, loads = run(sentences, fail_at=[0.0])
        self.check_complete(out, sentences)
        self.assertIn("00:00:00,000", logs[0])

    def test_error_near_the_end(self):
        sentences = truth()
        out, info, gpu, cpu, logs, loads = run(sentences, fail_at=[360.0])
        self.check_complete(out, sentences)
        self.assertEqual(len(gpu.calls), 1, "CPU 已經轉到檔案尾，唔使再返 GPU")

    def test_several_errors(self):
        sentences = truth()
        out, info, gpu, cpu, logs, loads = run(sentences, fail_at=[50.0, 150.0, 300.0])
        self.check_complete(out, sentences)
        self.assertEqual(len(logs), 3)
        self.assertEqual(loads, ["clip.wav"])

    def test_content_that_always_breaks_the_gpu(self):
        sentences = truth()
        out, info, gpu, cpu, logs, loads = run(sentences, always_fail={"第12句"})
        self.check_complete(out, sentences)
        self.assertIn("第12句", cpu.yielded)
        self.assertNotIn("第12句", gpu.yielded)
        self.assertEqual(len(logs), 1)

    def test_too_many_errors_switches_rest_to_cpu(self):
        sentences = truth()
        bad = {f"第{i}句" for i in range(0, 40, 2)}          # 每隔一句都令 GPU 出錯
        out, info, gpu, cpu, logs, loads = run(sentences, always_fail=bad)
        self.check_complete(out, sentences)
        self.assertEqual(len(logs), 5)
        self.assertIn("餘下部分全部改用 CPU", logs[-1])
        self.assertNotIn("餘下部分", "".join(logs[:-1]))

    def test_silence_after_error_still_makes_progress(self):
        sentences = truth(skip=range(10, 30))                 # 100–300 秒冇人講嘢
        out, info, gpu, cpu, logs, loads = run(sentences, fail_at=[300.0])
        self.check_complete(out, sentences)
        self.assertLess(len(gpu.calls) + len(cpu.calls), 12, "唔可以無限循環")

    def test_sentence_across_chunk_boundary_not_lost_or_duplicated(self):
        # 句子 7 秒一句、冇間隔：60 秒邊界一定切中某一句
        sentences = [(i * 7.0, i * 7.0 + 7.0, f"第{i}句") for i in range(50)]
        out, *_ = run(sentences, total=350.0, fail_at=[100.0])
        self.check_complete(out, sentences)

    def test_cpu_error_propagates(self):
        gpu = FakeEngine("gpu", truth(), 400.0, fail_at=[100.0])
        cpu = FakeEngine("cpu", truth(), 400.0, fail_on_start=True)
        segments, _ = g.resilient_transcribe(gpu, lambda: cpu, "clip.wav", {}, lambda m: None,
                                             lambda p: make_audio(400.0))
        with self.assertRaises(RuntimeError):
            list(segments)

    def test_gpu_error_when_resuming_is_also_handled(self):
        sentences = truth()
        gpu = FakeEngine("gpu", sentences, 400.0, fail_at=[100.0])
        cpu = FakeEngine("cpu", sentences, 400.0)
        real = gpu.transcribe
        state = {"n": 0}

        def flaky(audio, **kw):
            state["n"] += 1
            if state["n"] == 2:                               # 返回 GPU 嗰一下即刻出錯
                raise RuntimeError("vector")
            return real(audio, **kw)
        gpu.transcribe = flaky
        logs = []
        segments, _ = g.resilient_transcribe(gpu, lambda: cpu, "clip.wav", {}, logs.append,
                                             lambda p: make_audio(400.0), max_failures=5)
        self.check_complete(list(segments), sentences)
        self.assertEqual(len(logs), 2)

    def test_default_returns_to_gpu_then_gives_up_after_three_errors(self):
        self.assertEqual(g.MAX_GPU_FAILURES, 3)
        sentences = truth()
        # 一次出錯：CPU 轉一段，之後返回 GPU
        out, info, gpu, cpu, logs, loads = run(sentences, max_failures=g.MAX_GPU_FAILURES, fail_at=[150.0])
        self.check_complete(out, sentences)
        self.assertEqual([c[0] for c in gpu.calls], [0.0, 208.0])
        self.assertIn("之後返回 GPU", logs[0])
        # 第三次出錯：餘下全部用 CPU，唔再返回 GPU
        out, info, gpu, cpu, logs, loads = run(sentences, max_failures=g.MAX_GPU_FAILURES,
                                               fail_at=[50.0, 150.0, 300.0])
        self.check_complete(out, sentences)
        self.assertEqual(len(logs), 3)
        self.assertIn("之後返回 GPU", logs[0])
        self.assertIn("之後返回 GPU", logs[1])
        self.assertIn("第 3 次出錯", logs[2])
        self.assertIn("餘下部分全部改用 CPU", logs[2])
        self.assertEqual(len(gpu.calls), 3, "第三次出錯之後唔可以再用 GPU")

    def test_one_failure_limit_never_returns_to_gpu(self):
        sentences = truth()
        out, info, gpu, cpu, logs, loads = run(sentences, max_failures=1, fail_at=[150.0])
        self.check_complete(out, sentences)
        self.assertEqual(len(gpu.calls), 1)
        self.assertEqual(gpu.yielded, [f"第{i}句" for i in range(15)], "出錯前轉好嘅部分保留")
        self.assertEqual([c[0] for c in cpu.calls], [148.0], "CPU 由上一句完結嘅位置接手，唔係由頭再嚟")

    def test_shift_segment(self):
        seg = NS(start=1.0, end=2.0, text="甲乙", words=[NS(word="甲", start=1.0, end=1.5)], no_speech_prob=0.3)
        out = g.shift_segment(seg, 10.0)
        self.assertEqual((out.start, out.end, out.text, out.no_speech_prob), (11.0, 12.0, "甲乙", 0.3))
        self.assertEqual((out.words[0].word, out.words[0].start, out.words[0].end), ("甲", 11.0, 11.5))
        self.assertEqual(seg.start, 1.0, "唔改原本嘅物件")
        self.assertIsNone(g.shift_segment(NS(start=0, end=1, text="x", words=None), 5).words)


@unittest.skipIf(np is None, f"未安裝 numpy ({import_error})")
class InTranscribeOne(unittest.TestCase):
    """transcribe_one 只喺 mps 先用 resilient_transcribe；其他裝置同以前一樣直接呼叫模型。"""

    def run_one(self, model_key, fail_at=()):
        sentences = truth(n=12)
        gpu = FakeEngine("gpu", sentences, 120.0, fail_at=fail_at)
        cpu = FakeEngine("cpu", sentences, 120.0)
        logs = []
        self_ = NS(q=queue.Queue(), say=logs.append, _cpu_model=("large-v3", cpu))
        if model_key:
            self_.model_key = model_key
        old = g.load_audio_16k
        g.load_audio_16k = lambda p: make_audio(120.0)
        # resilient_transcribe 嘅預設參數喺定義時已經綁定，所以直接換走函數嘅預設值
        old_defaults = g.resilient_transcribe.__defaults__
        g.resilient_transcribe.__defaults__ = (g.load_audio_16k,) + old_defaults[1:]
        cfg = dict(g.DEFAULTS, model="large-v3", leak_check=False)
        try:
            with tempfile.TemporaryDirectory() as d:
                err = None
                try:
                    g.App.transcribe_one(self_, gpu, os.path.join(d, "clip.wav"), cfg, None,
                                         g.make_line_splitter(cfg))
                except Exception as ex:
                    err = ex
                srt = None
                if os.path.exists(os.path.join(d, "clip.srt")):
                    with open(os.path.join(d, "clip.srt"), encoding="utf-8") as f:
                        srt = f.read()
        finally:
            g.load_audio_16k = old
            g.resilient_transcribe.__defaults__ = old_defaults
        return srt, logs, gpu, cpu, err

    def test_mps_recovers_and_srt_is_complete(self):
        srt, logs, gpu, cpu, err = self.run_one(("large-v3", "mps", "float16"), fail_at=[50.0])
        self.assertIsNone(err)
        for i in range(12):
            self.assertIn(f"第{i}句", srt)
        self.assertEqual(srt.count("第5句"), 1)
        self.assertTrue(any("改用 CPU，之後返回 GPU" in m for m in logs), logs)
        self.assertIn("00:00:50,000 --> 00:00:58,000", srt, "CPU 轉嗰段嘅時間碼要係成條錄音嘅時間")

    def test_cuda_error_is_not_swallowed(self):
        srt, logs, gpu, cpu, err = self.run_one(("large-v3", "cuda", "float16"), fail_at=[50.0])
        self.assertIsInstance(err, RuntimeError, "cuda 同以前一樣：錯誤交畀上層 (成個檔案改用 CPU)")
        self.assertEqual(cpu.calls, [])

    def test_without_model_key_direct_call(self):
        srt, logs, gpu, cpu, err = self.run_one(None)
        self.assertIsNone(err)
        self.assertEqual(len(gpu.calls), 1)
        self.assertEqual(cpu.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
