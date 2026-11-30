"""平台相關測試：設定檔 / 詞表放喺邊度 (Windows 同 macOS 打包版)。
執行：python tests/test_platform.py   (唔需要 GPU / 模型 / pytest)"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_glossary as tg  # noqa: E402

g = tg.g


class AppDirs(unittest.TestCase):
    def test_script_mode_everything_next_to_script(self):
        for plat in ("win32", "darwin", "linux"):
            d = g.app_dirs(platform=plat, frozen=False, script="/proj/cantonese_whisper_gui.py", executable="/usr/bin/python3")
            self.assertEqual(d, ("/proj", "/proj", "/proj"), plat)

    def test_windows_frozen_same_as_before(self):
        d = g.app_dirs(platform="win32", frozen=True, executable="/apps/CW/CantoneseWhisper.exe",
                       meipass="/apps/CW/_internal")
        self.assertEqual(d, ("/apps/CW", "/apps/CW", "/apps/CW"))

    def test_macos_frozen_uses_application_support(self):
        d = g.app_dirs(platform="darwin", frozen=True, home="/Users/f",
                       executable="/Applications/CantoneseWhisper.app/Contents/MacOS/CantoneseWhisper",
                       meipass="/Applications/CantoneseWhisper.app/Contents/Frameworks")
        self.assertEqual(d, ("/Applications/CantoneseWhisper.app/Contents/MacOS",
                             "/Users/f/Library/Application Support/CantoneseWhisper",
                             "/Applications/CantoneseWhisper.app/Contents/Frameworks"))

    def test_this_process(self):
        root = os.path.dirname(os.path.abspath(g.__file__))
        self.assertEqual((g._EXE_DIR, g._BASE, g._RESOURCE_DIR), (root, root, root))
        self.assertEqual(g.SETTINGS_FILE, os.path.join(root, "settings.json"))


class SeedUserFiles(unittest.TestCase):
    def test_noop_when_same_dir(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(g.seed_user_files(d, d), [])
            self.assertEqual(os.listdir(d), [])

    def test_copies_missing_and_keeps_user_edits(self):
        with tempfile.TemporaryDirectory() as res, tempfile.TemporaryDirectory() as home:
            base = os.path.join(home, "Library", "Application Support", "CantoneseWhisper")
            for n in g.BUNDLED_FILES:
                with open(os.path.join(res, n), "w", encoding="utf-8") as f:
                    f.write("預設 " + n)
            self.assertEqual(g.seed_user_files(base, res), list(g.BUNDLED_FILES))
            with open(os.path.join(base, "nobreak_words.txt"), "w", encoding="utf-8") as f:
                f.write("我改過")
            os.remove(os.path.join(base, "glossary_example.txt"))
            self.assertEqual(g.seed_user_files(base, res), ["glossary_example.txt"])
            with open(os.path.join(base, "nobreak_words.txt"), encoding="utf-8") as f:
                self.assertEqual(f.read(), "我改過", "用戶改過嘅詞表唔可以被覆寫")

    def test_missing_bundled_file_is_skipped(self):
        with tempfile.TemporaryDirectory() as res, tempfile.TemporaryDirectory() as base:
            self.assertEqual(g.seed_user_files(base, res), [])

    def test_repo_ships_the_bundled_files(self):
        root = os.path.dirname(os.path.abspath(g.__file__))
        for n in g.BUNDLED_FILES:
            self.assertTrue(os.path.exists(os.path.join(root, n)), n)


class Devices(unittest.TestCase):
    def test_choices(self):
        self.assertEqual(g.device_choices("win32"), ["auto", "cpu", "cuda"])
        self.assertEqual(g.device_choices("linux"), ["auto", "cpu", "cuda"])
        self.assertEqual(g.device_choices("darwin"), ["auto", "cpu", "mps"])

    def test_compute_candidates_unchanged_for_cuda_and_cpu(self):
        self.assertEqual(g.compute_candidates("cuda"), ["float16"])
        self.assertEqual(g.compute_candidates("cpu"), ["int8"])
        self.assertEqual(g.compute_candidates("mps"), ["float16", "float32"])

    def test_auto_device(self):
        self.assertEqual(g.pick_auto_device(1, 0), "cuda")       # Windows + NVIDIA：同以前一樣
        self.assertEqual(g.pick_auto_device(0, 0), "cpu")        # 冇顯示卡：同以前一樣
        self.assertEqual(g.pick_auto_device(0, 1), "mps")        # Apple 晶片
        self.assertEqual(g.pick_auto_device(2, 1), "cuda")

    def test_auto_device_on_this_machine(self):
        import types
        fake = types.ModuleType("ctranslate2")
        fake.get_cuda_device_count = lambda: 0
        fake.get_mps_device_count = lambda: 1
        old, sys.modules["ctranslate2"] = sys.modules.get("ctranslate2"), fake
        old_platform = sys.platform
        try:
            sys.platform = "win32"
            self.assertEqual(g.auto_device(), "cpu", "唔係 Mac 就唔會用 mps")
            sys.platform = "darwin"
            self.assertEqual(g.auto_device(), "mps")
            del fake.get_mps_device_count                        # 舊版 ctranslate2 冇呢個函數
            self.assertEqual(g.auto_device(), "cpu")
            fake.get_cuda_device_count = lambda: 1
            self.assertEqual(g.auto_device(), "cuda")
        finally:
            sys.platform = old_platform
            if old is None:
                del sys.modules["ctranslate2"]
            else:
                sys.modules["ctranslate2"] = old

    def test_gpu_error(self):
        self.assertTrue(g.is_gpu_error(RuntimeError("Library cublas64_12.dll is not found"), "cuda"))
        self.assertFalse(g.is_gpu_error(RuntimeError("file not found"), "cuda"))
        self.assertTrue(g.is_gpu_error(RuntimeError("anything"), "mps"))


class LoadFallback(unittest.TestCase):
    """App.work：auto 揀咗 mps 但載入失敗 → 改用 CPU 繼續，唔會成個失敗。"""

    def run_work(self, auto, error):
        import queue
        import tempfile
        app = g.App.__new__(g.App)
        app.q = queue.Queue()
        model = tg.FakeModel(tg.make_segments())
        tok = tg.NS(encode=lambda s, add_special_tokens=True: tg.NS(ids=list(s)))
        model.hf_tokenizer = tok
        asked = []

        def load(cfg):
            asked.append(cfg["device"])
            if cfg["device"] != "cpu":
                raise error
            app.model_key = ("fake", "cpu", "int8")
            return model
        app.load_model = load
        old = g.auto_device
        g.auto_device = lambda: auto
        try:
            with tempfile.TemporaryDirectory() as d:
                g.App.work(app, dict(g.DEFAULTS, to_traditional=False, device="auto"), [os.path.join(d, "a.wav")])
                made = sorted(os.listdir(d))
        finally:
            g.auto_device = old
        logs = []
        while not app.q.empty():
            k, v = app.q.get()
            if k == "log":
                logs.append(v)
        return asked, made, logs

    def test_auto_mps_load_failure_falls_back_to_cpu(self):
        asked, made, logs = self.run_work("mps", RuntimeError("metal device lost"))
        self.assertEqual(asked, ["auto", "cpu"])
        self.assertEqual(made, ["a.srt"])
        self.assertIn("改用 CPU 繼續…", logs)
        self.assertTrue(any(m.startswith("  用時 ") and "(cpu" in m for m in logs), logs)

    def test_auto_cuda_unrelated_error_still_raises_like_before(self):
        asked, made, logs = self.run_work("cuda", RuntimeError("model not found"))
        self.assertEqual(asked, ["auto"])
        self.assertEqual(made, [])
        self.assertIn("出錯：model not found", logs)

    def test_auto_cuda_library_error_falls_back_like_before(self):
        asked, made, logs = self.run_work("cuda", RuntimeError("Library cublas64_12.dll is not found"))
        self.assertEqual(asked, ["auto", "cpu"])
        self.assertEqual(made, ["a.srt"])


class Speed(unittest.TestCase):
    def test_format(self):
        self.assertEqual(g.format_speed(125.2, 333.0, "mps"), "用時 2 分 05 秒 (mps，錄音 5 分 33 秒，實時嘅 2.7 倍)")
        self.assertEqual(g.format_speed(10, 0, "cpu"), "用時 0 分 10 秒 (cpu)")
        self.assertEqual(g.format_speed(0, 60, "cuda"), "用時 0 分 00 秒 (cuda，錄音 1 分 00 秒)")


class LoadModel(unittest.TestCase):
    """load_model 點樣揀精度同重用已載入嘅模型 (用假嘅 faster_whisper)。"""

    def run_load(self, device, fail=(), app=None):
        import types
        calls = []

        class FakeWhisper:
            def __init__(self, name, device, compute_type):
                calls.append((name, device, compute_type))
                if compute_type in fail:
                    raise ValueError(f"{compute_type} not supported")

        mod = types.ModuleType("faster_whisper")
        mod.WhisperModel = FakeWhisper
        old = sys.modules.get("faster_whisper")
        sys.modules["faster_whisper"] = mod
        try:
            if app is None:
                app = g.App.__new__(g.App)
                app.model, app.model_key, app.logs = None, None, []
                app.say = app.logs.append
            err = None
            try:
                g.App.load_model(app, {"model": "large-v3", "device": device})
            except Exception as ex:
                err = ex
        finally:
            if old is None:
                del sys.modules["faster_whisper"]
            else:
                sys.modules["faster_whisper"] = old
        return app, calls, err

    def test_cpu_and_cuda_as_before(self):
        app, calls, err = self.run_load("cpu")
        self.assertEqual((calls, app.model_key, err), ([("large-v3", "cpu", "int8")], ("large-v3", "cpu", "int8"), None))
        app, calls, err = self.run_load("cuda")
        self.assertEqual((calls, app.model_key), ([("large-v3", "cuda", "float16")], ("large-v3", "cuda", "float16")))
        self.assertEqual(app.logs, ["載入模型 large-v3 (cuda/float16)…第一次會下載模型，請耐心等候"])

    def test_cuda_failure_raises_like_before(self):
        app, calls, err = self.run_load("cuda", fail=("float16",))
        self.assertIsInstance(err, ValueError)
        self.assertEqual(len(calls), 1)

    def test_mps_falls_back_to_float32(self):
        app, calls, err = self.run_load("mps", fail=("float16",))
        self.assertIsNone(err)
        self.assertEqual(calls, [("large-v3", "mps", "float16"), ("large-v3", "mps", "float32")])
        self.assertEqual(app.model_key, ("large-v3", "mps", "float32"))

    def test_mps_all_fail_raises(self):
        app, calls, err = self.run_load("mps", fail=("float16", "float32"))
        self.assertIsInstance(err, ValueError)

    def test_loaded_model_is_reused(self):
        app, calls, _ = self.run_load("mps", fail=("float16",))
        first = app.model
        app, calls, _ = self.run_load("mps", fail=("float16",), app=app)
        self.assertEqual(calls, [], "已載入嘅模型唔使再載入")
        self.assertIs(app.model, first)
        app, calls, _ = self.run_load("cpu", app=app)
        self.assertEqual(calls, [("large-v3", "cpu", "int8")])


class ModelDownload(unittest.TestCase):
    """v2：模型下載資訊 (體積 / 快取 / 磁碟空間)，唔使真係下載模型。"""

    def test_model_sizes_keep_large_v3_default(self):
        self.assertEqual(g.DEFAULTS["model"], "large-v3", "v2 保持 large-v3，唔用 turbo")
        self.assertEqual(g.model_size_gb("large-v3"), 3.1)
        self.assertEqual(g.model_size_gb("medium"), 1.5)
        self.assertIsNone(g.model_size_gb("我自訂嘅模型"))

    def test_hf_cache_dir_respects_env(self):
        old = os.environ.pop("HF_HUB_CACHE", None)
        old_home = os.environ.pop("HF_HOME", None)
        try:
            os.environ["HF_HUB_CACHE"] = "/x/hub"
            self.assertEqual(g.hf_cache_dir(), "/x/hub")
            del os.environ["HF_HUB_CACHE"]
            os.environ["HF_HOME"] = "/x/hf"
            self.assertEqual(g.hf_cache_dir(), os.path.join("/x/hf", "hub"))
        finally:
            os.environ.pop("HF_HUB_CACHE", None)
            os.environ.pop("HF_HOME", None)
            if old is not None:
                os.environ["HF_HUB_CACHE"] = old
            if old_home is not None:
                os.environ["HF_HOME"] = old_home

    def test_is_model_cached(self):
        with tempfile.TemporaryDirectory() as cache:
            self.assertFalse(g.is_model_cached("large-v3", cache))
            snap = os.path.join(cache, "models--Systran--faster-whisper-large-v3",
                                "snapshots", "abc123")
            os.makedirs(snap)
            self.assertTrue(g.is_model_cached("large-v3", cache))
            self.assertFalse(g.is_model_cached("medium", cache))

    def test_is_model_cached_no_substring_false_positive_v205(self):
        # v2.0.5：以前用「包含」比對，turbo 嘅快取會令 large-v3 誤報已快取，
        # distil-small.en 會令 small 誤報已快取。
        with tempfile.TemporaryDirectory() as cache:
            for name in ("models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
                         "models--Systran--faster-distil-whisper-small.en",
                         "models--someone--faster-whisper-medium-cantonese"):
                os.makedirs(os.path.join(cache, name, "snapshots", "abc"))
            self.assertFalse(g.is_model_cached("large-v3", cache))
            self.assertFalse(g.is_model_cached("small", cache))
            self.assertFalse(g.is_model_cached("medium", cache))
            self.assertTrue(g.is_model_cached("large-v3-turbo", cache))
            self.assertTrue(g.is_model_cached("someone/faster-whisper-medium-cantonese", cache))
            logs = []
            self.assertFalse(g.announce_model_download({"model": "large-v3"}, logs.append, cache))
            self.assertTrue(any("約 3.1 GB" in m for m in logs), logs)

    def test_is_model_cached_needs_snapshot(self):
        with tempfile.TemporaryDirectory() as cache:
            os.makedirs(os.path.join(cache, "models--Systran--faster-whisper-large-v3", "snapshots"))
            self.assertFalse(g.is_model_cached("large-v3", cache))      # 下載未完成，snapshot 係空

    def test_model_repo_id(self):
        self.assertEqual(g.model_repo_id("owner/repo"), "owner/repo")
        self.assertEqual(g.model_repo_id("large-v3"), "Systran/faster-whisper-large-v3")
        self.assertEqual(g.model_repo_id("large-v3-turbo"), "mobiuslabsgmbh/faster-whisper-large-v3-turbo")
        self.assertEqual(g.model_repo_id("distil-small.en"), "Systran/faster-distil-whisper-small.en")

    def test_announce_download_cached_and_missing(self):
        logs = []
        with tempfile.TemporaryDirectory() as cache:
            self.assertFalse(g.announce_model_download({"model": "large-v3"}, logs.append, cache))
            self.assertTrue(any("約 3.1 GB" in m for m in logs), logs)
            self.assertTrue(any(cache in m for m in logs), logs)
            logs.clear()
            snap = os.path.join(cache, "models--Systran--faster-whisper-large-v3",
                                "snapshots", "abc123")
            os.makedirs(snap)
            self.assertTrue(g.announce_model_download({"model": "large-v3"}, logs.append, cache))
            self.assertTrue(any("唔使重新下載" in m for m in logs), logs)

    def test_safe_int_var(self):
        # 打錯字 / 清咗格都唔會拋錯，用返預設值並夾喺範圍內
        self.assertEqual(g._clamp_int("abc", 18, 4, 60), 18)
        self.assertEqual(g._clamp_int("", 5, 1, 10), 5)
        self.assertEqual(g._clamp_int(999, 18, 4, 60), 60)
        self.assertEqual(g._clamp_int(1, 18, 4, 60), 4)

        class BadVar:
            def get(self):
                raise ValueError("invalid literal for int()")

        self.assertEqual(g._safe_int_var(BadVar(), 18, 4, 60), 18)


if __name__ == "__main__":
    unittest.main(verbosity=1)
