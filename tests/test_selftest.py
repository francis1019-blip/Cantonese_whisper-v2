"""v2.0.4 self-test 測試：Windows run #9 嘅教訓 — self-test 本身 pass 咗，
workflow 嗰步因為 PowerShell 唔等 --windowed exe 跑完就檢查，先至失敗。
唔需要 GPU / 模型 / 真實轉錄。"""
import io
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace as NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import tkinter  # noqa: F401
except ImportError:
    tk = types.ModuleType("tkinter")
    for sub in ("filedialog", "messagebox", "ttk"):
        m = types.ModuleType("tkinter." + sub)
        setattr(tk, sub, m)
        sys.modules["tkinter." + sub] = m
    sys.modules["tkinter"] = tk

import cantonese_whisper_gui as g  # noqa: E402


def _fake_modules(transcribe_error=None):
    """喺 sys.modules 入面放假嘅 faster-whisper / ctranslate2 / numpy /
    onnxruntime / opencc，回傳 (modules, restore) 方便還原。"""
    saved = {}

    def put(name, mod):
        saved[name] = sys.modules.get(name)
        sys.modules[name] = mod

    class FakeModel:
        def __init__(self, name, device, compute_type):
            self.name, self.device, self.compute_type = name, device, compute_type

        def transcribe(self, audio, **kw):
            if transcribe_error is not None:
                raise transcribe_error
            seg = NS(start=0.0, end=3.0, text="", words=[])
            return iter([seg]), NS(duration=3.0)

    fw = types.ModuleType("faster_whisper")
    fw.WhisperModel = FakeModel
    fw.__version__ = "1.2.1"
    put("faster_whisper", fw)

    ct = types.ModuleType("ctranslate2")
    ct.__version__ = "4.9.1"
    ct.get_cuda_device_count = lambda: 0
    put("ctranslate2", ct)

    np_mod = types.ModuleType("numpy")
    np_mod.float32 = float
    np_mod.zeros = lambda *a, **k: [0.0] * 48000
    np_mod.random = types.SimpleNamespace(
        default_rng=lambda seed=0: types.SimpleNamespace(
            standard_normal=lambda *a, **k: [0.0] * 48000))
    put("numpy", np_mod)

    ort = types.ModuleType("onnxruntime")
    ort.__version__ = "1.32.0"
    put("onnxruntime", ort)

    class FakeOpenCC:
        def __init__(self, *a, **k):
            pass

        def convert(self, text):
            return text

    oc = types.ModuleType("opencc")
    oc.OpenCC = FakeOpenCC
    put("opencc", oc)

    def restore():
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old

    return restore


class FakeRoot:
    """假 Tk 視窗：withdraw / update / destroy 乜都唔做，title 返個名。"""

    def __init__(self, *a, **k):
        self.tk = types.SimpleNamespace(call=lambda *a, **k: "9.0")

    def withdraw(self):
        pass

    def update(self):
        pass

    def destroy(self):
        pass

    def title(self, *a, **k):
        return "廣東話字幕轉錄工具"


class SelfTest(unittest.TestCase):
    def run_self_test(self, gui="ok", transcribe_error=None):
        """gui: "ok" (假視窗 + 假 App)、"fail" (Tk 拋錯)、"base" (Tk 拋 KeyboardInterrupt)。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = os.path.join(tmp.name, "self-test.txt")
        restore = _fake_modules(transcribe_error)
        self.addCleanup(restore)
        old_tk, old_app = g.tk.Tk, g.App
        old_platform = sys.platform
        try:
            if gui == "fail":
                def bad_tk(*a, **k):
                    raise RuntimeError("no display")
                g.tk.Tk = bad_tk
            elif gui == "base":
                def base_tk(*a, **k):
                    raise KeyboardInterrupt("interrupted")
                g.tk.Tk = base_tk
            else:
                g.tk.Tk = FakeRoot
                g.App = lambda root: NS()
            # 唔係 macOS，唔行 speech test
            sys.platform = "win32"
            code = g.self_test(out, quick=True)
        finally:
            g.tk.Tk, g.App = old_tk, old_app
            sys.platform = old_platform
        text = ""
        if os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                text = f.read()
        return code, text, out

    def test_version_is_2_0_1_and_large_v3_kept(self):
        self.assertEqual(g.VERSION, "2.0.4")
        self.assertEqual(g.DEFAULTS["model"], "large-v3", "v2.0.4 保持 large-v3，唔用 turbo")

    def test_gui_ok_passes(self):
        code, text, _ = self.run_self_test("ok")
        self.assertEqual(code, 0)
        self.assertIn("SELF-TEST OK", text)
        self.assertIn("STAGE OK: tiny-model", text)
        self.assertIn("STAGE OK: gui", text)

    def test_gui_failure_does_not_hide_transcribe_result(self):
        # 無畫面 runner 開唔到 Tk：轉錄已經過咗，照樣 OK，只係記低警告
        code, text, _ = self.run_self_test("fail")
        self.assertEqual(code, 0, text)
        self.assertIn("SELF-TEST OK", text)
        self.assertIn("gui not usable here", text)
        self.assertIn("STAGE WARNING: gui", text)

    def test_gui_base_exception_is_also_a_warning(self):
        # KeyboardInterrupt / SystemExit 都唔可以令轉錄成功變失敗
        code, text, _ = self.run_self_test("base")
        self.assertEqual(code, 0, text)
        self.assertIn("SELF-TEST OK", text)
        self.assertIn("gui not usable here", text)

    def test_transcribe_failure_still_writes_log_with_stages(self):
        # v2.0 嘅 bug：轉錄失敗都應該留低 log，唔係乜都冇
        code, text, _ = self.run_self_test("ok", transcribe_error=RuntimeError("model boom"))
        self.assertEqual(code, 1, text)
        self.assertIn("STAGE: tiny-model", text)
        self.assertIn("SELF-TEST FAILED", text)
        self.assertNotIn("SELF-TEST OK", text)

    def test_log_is_written_incrementally(self):
        # 每個 stage 完成就寫檔：就算之後 crash，之前嘅 stage 都喺檔案入面。
        # 呢度用轉錄失敗模擬「之後嗰步死咗」：檔案入面要有齊之前嘅 stage。
        _, text, _ = self.run_self_test("ok", transcribe_error=RuntimeError("boom"))
        for stage in ("STAGE: seed-user-files", "STAGE OK: seed-user-files",
                      "STAGE: imports", "STAGE OK: imports",
                      "STAGE: nobreak-words", "STAGE OK: nobreak-words",
                      "STAGE: tiny-model"):
            self.assertIn(stage, text, stage)

    def test_unwritable_out_path_uses_fallback(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = os.path.join(tmp.name, "no-such-dir", "self-test.txt")
        restore = _fake_modules()
        self.addCleanup(restore)
        old_tk, old_app, old_exe = g.tk.Tk, g.App, g._EXE_DIR
        old_platform = sys.platform
        try:
            g.tk.Tk = FakeRoot
            g.App = lambda root: NS()
            g._EXE_DIR = tmp.name
            sys.platform = "win32"
            code = g.self_test(out, quick=True)
        finally:
            g.tk.Tk, g.App, g._EXE_DIR = old_tk, old_app, old_exe
            sys.platform = old_platform
        fallback = os.path.join(tmp.name, "self-test-fallback.txt")
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(fallback), "寫唔到主檔案嗰陣要用 fallback")
        with open(fallback, encoding="utf-8") as f:
            self.assertIn("SELF-TEST OK", f.read())


class Workflow(unittest.TestCase):
    def test_workflow_yaml_parses_and_has_missing_file_guard(self):
        import yaml
        path = os.path.join(ROOT, ".github", "workflows", "build-windows-exe.yml")
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.assertEqual(data["name"], "Build app")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        # Windows self-test 唔可以再假設個檔案一定存在
        self.assertIn("Test-Path", text)
        self.assertIn("self-test output file was NOT created", text)
        self.assertIn("self-test exit code", text)
        self.assertIn("HF_HUB_DISABLE_XET", text)
        # macOS 同樣有 guard，唔係淨係 Windows
        self.assertIn('if [ -f "$RUNNER_TEMP/self-test.txt" ]', text)

    def test_workflow_still_checks_self_test_ok(self):
        path = os.path.join(ROOT, ".github", "workflows", "build-windows-exe.yml")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("SELF-TEST OK", text)

    def test_workflow_windows_self_test_waits_for_exe(self):
        # v2.0.2：run #5 證明 PowerShell 直接跑 --windowed exe 唔會等佢跑完，
        # $LASTEXITCODE 係空白。一定要用 Start-Process -Wait -PassThru，
        # exit code 由 $proc.ExitCode 攞，stdout/stderr redirect 去檔案。
        path = os.path.join(ROOT, ".github", "workflows", "build-windows-exe.yml")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn("Start-Process", text)
        self.assertIn("-Wait", text)
        self.assertIn("-PassThru", text)
        self.assertIn("$proc.ExitCode", text)
        self.assertIn("-RedirectStandardOutput", text)
        self.assertIn("-RedirectStandardError", text)
        self.assertIn("self-test exit code unknown", text)
        self.assertNotIn("$LASTEXITCODE", text,
                         "Windows self-test 唔可以再靠 $LASTEXITCODE")

    def test_workflow_verify_zip_uses_match_not_array_notmatch(self):
        # v2.0.3：run #9 證明 zip 入面明明有 exe，但係 $listing 係 ~1,775 行
        # 嘅陣列，PowerShell 對陣列用 -notmatch 會返返所有唔啱嘅行 (永遠
        # truthy)，於是無論如何都會 throw。一定要用 -not ($listing -match …)。
        path = os.path.join(ROOT, ".github", "workflows", "build-windows-exe.yml")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertNotIn("$listing -notmatch", text,
                         "對陣列用 -notmatch 永遠誤判，唔可以用")
        self.assertNotIn("-notmatch", text,
                         "workflow 入面唔應該再有 -notmatch")
        self.assertIn('if (-not ($listing -match "CantoneseWhisper\\.exe"))',
                      text)

    def test_workflow_has_concurrency_cancel_in_progress(self):
        # v2.0.4：逐個檔案推上 main 嗰陣，每次 push 都觸發一次完整 run，
        # 推到一半 repo 未齊，嗰次 run 一定失敗仲會 send 失敗通知。
        # 加 concurrency 令新 push 取消緊跑緊嗰個舊 run (cancelled，
        # 唔係 failure)，淨係跑最新嗰次。
        import yaml
        path = os.path.join(ROOT, ".github", "workflows", "build-windows-exe.yml")
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.assertIn("concurrency", data)
        self.assertIn("build-app-", data["concurrency"]["group"],
                      "同一個 branch 嘅 run 要用同一個 group")
        self.assertTrue(data["concurrency"]["cancel-in-progress"],
                        "新 push 要取消緊跑緊嘅舊 run")


if __name__ == "__main__":
    unittest.main(verbosity=1)
