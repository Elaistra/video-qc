"""Exercise the CLI with synthetic pictures, silence and non-musical noise."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from urllib.parse import unquote


SCRIPT = Path(__file__).resolve().parents[1] / "video_qc.py"
FFMPEG = os.getenv("FFMPEG_BIN") or shutil.which("ffmpeg")
FFPROBE = os.getenv("FFPROBE_BIN") or shutil.which("ffprobe")


@unittest.skipUnless(FFMPEG and FFPROBE, "FFmpeg and FFprobe required")
class BatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)

        def clip(relative, image="testsrc2", audio=None):
            path = cls.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            cmd = [FFMPEG, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                   f"{image}=s=160x90:r=30:d=1"]
            if audio:
                cmd += ["-f", "lavfi", "-i", audio, "-c:a", "pcm_s16le"]
            subprocess.run([*cmd, "-c:v", "mpeg4", path], check=True)
            return path

        cls.preview = clip("甲/样片 A.mp4")
        cls.black = clip("乙/样片 A.mp4", "color")
        cls.noise = clip("甲/样片 A.mov", audio="anoisesrc=d=1:r=48000:c=pink:a=0.03:seed=3")
        cls.silent = clip("静音.mov", audio="anullsrc=d=1:r=48000:cl=stereo")
        cls.bad = cls.root / "坏片.mp4"
        cls.bad.write_bytes(b"not video")

    def check(self, code, *args, launcher=False):
        command = [SCRIPT.with_suffix(".cmd")] if launcher else [sys.executable, "-B", "-X", "utf8", SCRIPT]
        result = subprocess.run([*command, *args, "--target", "160x90", "--fps", "30"],
                                env={**os.environ, "VIDEO_QC_PYTHON": sys.executable, "PYTHONUTF8": "1"},
                                cwd=self.root, capture_output=True, encoding="utf-8", errors="replace")
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result

    def test_single_default_and_explicit_no_audio(self):
        self.check(1, self.preview)
        default = self.preview.with_name("样片 A_qc") / "qc_report.md"
        self.assertIn("| 音频轨 | 不通过 | 无 |", default.read_text(encoding="utf-8"))
        out = self.root / "单片"
        self.check(0, self.preview, "--allow-no-audio", "--out", out)
        report = (out / "qc_report.md").read_text(encoding="utf-8")
        self.assertIn("| 音频轨 | 通过 | 无 |", report)
        self.assertIn("| 声音分析 | 不适用 |", report)
        self.assertIn("--allow-no-audio", report)
        self.assertNotIn("声音与同步", report)
        self.assertNotIn("无法测量", report)
        self.assertTrue((out / "contact_sheet.jpg").is_file())
        self.assertFalse((out / "batch_report.md").exists())

    def test_single_same_stem_and_checked_notes_keep_distinct_stable_reports(self):
        mp4, mov = self.root / "单片 同名.mp4", self.root / "单片 同名.mov"
        shutil.copyfile(self.preview, mp4)
        shutil.copyfile(self.noise, mov)

        def run(path, *args):
            result = self.check(0, path, "--allow-no-audio", *args)
            report = Path(result.stdout.splitlines()[-1])
            self.assertIn(path.name, report.read_text(encoding="utf-8"))
            if report.parent.name != "单片 同名_qc":
                self.assertIn("已保留原目录", result.stdout)
            return report

        first = run(mp4)
        self.assertEqual(first.parent, self.root / "单片 同名_qc")
        before = first.read_bytes()
        second = run(mov)
        self.assertNotEqual(first, second)
        self.assertEqual(first.read_bytes(), before)
        notes = second.read_bytes().replace(b"- [ ]", b"- [x]", 1)
        self.assertIn(b"- [x]", notes)
        second.write_bytes(notes)
        third = run(mov)
        self.assertEqual(len({first, second, third}), 3)
        self.assertEqual(third, run(mov, "--no-checklist"))
        self.assertNotIn("人工检查清单", third.read_text(encoding="utf-8"))
        self.assertEqual(first, run(mp4))
        self.assertEqual(second.read_bytes(), notes)

    def test_single_default_preserves_nonempty_and_legacy_locations_unless_explicit(self):
        source = self.root / "旧版.mp4"
        shutil.copyfile(self.preview, source)
        default = self.root / "旧版_qc"
        default.mkdir()
        sheet = default / "contact_sheet.jpg"
        sheet.write_bytes(b"original picture")
        result = self.check(0, source, "--allow-no-audio")
        first = Path(result.stdout.splitlines()[-1])
        self.assertNotEqual(first.parent, default)
        self.assertFalse((default / "qc_report.md").exists())
        legacy = first.read_bytes().partition(b"\n")[2]
        self.assertTrue(legacy.startswith("# 视频质检报告".encode("utf-8")))
        first.write_bytes(legacy)
        result = self.check(0, source, "--allow-no-audio")
        second = Path(result.stdout.splitlines()[-1])
        self.assertNotIn(second.parent, {first.parent, default})
        self.assertEqual(first.read_bytes(), legacy)
        self.assertEqual(sheet.read_bytes(), b"original picture")
        result = self.check(0, source, "--allow-no-audio", "--out", first.parent, "--no-checklist")
        self.assertEqual(Path(result.stdout.splitlines()[-1]), first)
        self.assertNotIn("人工检查清单", first.read_text(encoding="utf-8"))
        self.assertNotIn("已保留原目录", result.stdout)

    def test_parallel_single_inputs_with_one_stem_keep_every_report(self):
        folder = self.root / "同时检查"
        folder.mkdir()
        clips = [folder / ("成片" + ext) for ext in (".mp4", ".mov", ".mkv", ".mpg")]
        for clip in clips:
            shutil.copyfile(self.preview, clip)

        def run(clip):
            result = self.check(0, clip, "--allow-no-audio", *(["--keyframe", "0.10"] * 4))
            return Path(result.stdout.splitlines()[-1])

        with ThreadPoolExecutor(max_workers=len(clips)) as pool:
            pages = list(pool.map(run, clips))
        self.assertEqual(len(set(pages)), len(clips))
        for clip, page in zip(clips, pages):
            self.assertIn(clip.name, page.read_text(encoding="utf-8"))
            self.assertTrue(page.with_name("contact_sheet.jpg").is_file())
        self.assertFalse(list(folder.rglob(".video-qc-writing")))

    def test_same_names_reverse_order_and_no_audio_limits(self):
        out = self.root / "重名"
        paths = [self.preview, self.black, self.noise, self.silent]

        def run(sources):
            result = self.check(1, *sources, "--allow-no-audio", "--out", out)
            self.assertIn("无不通过项 2 · 存在不通过项 2 · 执行失败 0", result.stdout)
            return {p.parent.name: p.read_text(encoding="utf-8") for p in out.glob("*/qc_report.md")}

        reports = run(paths)
        self.assertEqual(len(reports), 4)
        self.assertEqual(run(reversed(paths)), reports)
        self.assertEqual(sum("整轨静音" in r for r in reports.values()), 1)
        self.assertEqual(sum("| 首帧黑屏 | 不通过 |" in r for r in reports.values()), 1)
        self.assertEqual(sum("| 声音分析 | 不适用 |" in r for r in reports.values()), 2)
        self.assertEqual(sum("声音与同步" in r for r in reports.values()), 2)

    def test_batch_continues_past_invalid_and_missing_inputs(self):
        result = self.check(2, self.bad, self.silent, "--allow-no-audio", "缺失.mov", self.noise)
        self.assertIn("无不通过项 1 · 存在不通过项 1 · 执行失败 2 · 退出码 2", result.stdout)
        self.assertIn("[4/4] 无不通过项", result.stdout)
        self.assertIn(self.bad.name, result.stderr)
        self.assertIn("缺失.mov", result.stderr)
        self.assertEqual(len(list(self.noise.parent.glob("样片 A.mov_*_qc/qc_report.md"))), 1)
        self.assertEqual(len(list(self.root.glob("静音.mov_*_qc/qc_report.md"))), 1)

    def test_later_invalid_input_is_protected_before_any_replacement(self):
        out = self.root / "保护"
        self.check(0, self.preview, self.noise, "--allow-no-audio", "--out", out)
        first = next(out.glob("样片 A.mp4_*_qc"))
        report = first / "qc_report.md"
        missing = first / "keyframe_custom_01.jpg"
        before = report.read_bytes()
        sheet = first / "contact_sheet.jpg"
        sheet.write_bytes(b"input must survive")
        result = self.check(2, self.preview, sheet, self.noise, "--allow-no-audio", "--out", out)
        self.assertIn("输出文件与输入路径冲突", result.stderr)
        self.assertIn("[3/3] 无不通过项", result.stdout)
        self.assertEqual(report.read_bytes(), before)
        self.assertEqual(sheet.read_bytes(), b"input must survive")
        result = self.check(2, self.preview, missing, "--keyframe", "0.1", "--allow-no-audio", "--out", out)
        self.assertIn("输出文件与输入路径冲突", result.stderr)
        self.assertFalse(missing.exists())
        self.assertEqual(report.read_bytes(), before)
        report.write_bytes(b"input must survive")
        self.check(2, self.preview, report, self.noise, "--allow-no-audio", "--out", out)
        self.assertEqual(report.read_bytes(), b"input must survive")
        self.assertEqual(sheet.read_bytes(), b"input must survive")
        self.assertTrue((out / (first.name + "_2") / "qc_report.md").is_file())

    def test_edited_checklist_and_unknown_child_report_get_stable_alternates(self):
        out = self.root / "手记"

        def run(*paths):
            self.check(0, *paths, "--allow-no-audio", "--out", out)
            page = (out / "batch_report.md").read_text(encoding="utf-8")
            row = next(line for line in page.splitlines() if self.preview.name in line)
            link = re.search(r"\[打开报告\]\(([^)]+)\)", row)[1]
            report = out / unquote(link)
            self.assertTrue(report.is_file())
            return report, row

        first, _ = run(self.preview, self.noise)
        notes = first.read_bytes().replace(b"- [ ]", b"- [x]", 1)
        self.assertNotEqual(notes, first.read_bytes())
        first.write_bytes(notes)
        second, row = run(self.noise, self.preview)
        self.assertNotEqual(first, second)
        self.assertIn("已另存", row)
        self.assertEqual(second, run(self.preview, self.noise)[0])
        second.write_bytes(b"unknown report")
        third, _ = run(self.preview, self.noise)
        self.assertEqual(len({first, second, third}), 3)
        self.assertEqual(third, run(self.noise, self.preview)[0])
        self.assertEqual(first.read_bytes(), notes)
        self.assertEqual(second.read_bytes(), b"unknown report")
        self.assertIn("样片 A.mp4", third.read_text(encoding="utf-8"))

    def test_index_links_distinguish_same_names_and_do_not_reuse_stale_success(self):
        out = self.root / "导航 空格"
        good = self.root / "甲" / "中文 (预览) #50%.mp4"
        black = self.root / "乙" / good.name
        shutil.copyfile(self.preview, good)
        shutil.copyfile(self.black, black)
        self.check(1, good, black, "--out", out, "--allow-no-audio")
        index = out / "batch_report.md"
        page = index.read_text(encoding="utf-8")
        self.assertIn(str(good), page)
        self.assertIn(str(black), page)
        links = re.findall(r"\[打开报告\]\(([^)]+)\)", page)
        self.assertEqual(len(set(links)), 2)
        for link in links:
            self.assertIn("%20%28", link)
            self.assertIn("%23", link)
            self.assertIn("%25", link)
            relative = Path(unquote(link))
            self.assertFalse(relative.is_absolute())
            self.assertTrue((out / relative).is_file())
        self.assertIn("| 首帧黑屏 | 不通过 |", (out / unquote(links[1])).read_text(encoding="utf-8"))
        black.write_bytes(b"now broken")
        self.check(2, black, good, "--out", out, "--allow-no-audio")
        page = index.read_text(encoding="utf-8")
        self.assertEqual(page.count("[打开报告]"), 1)
        self.assertIn(links[0], page)
        self.assertNotIn(links[1], page)
        self.assertIn("**执行失败**", page)

    def test_index_respects_user_files_protected_inputs_and_edits(self):
        out = self.root / "人工记录"
        out.mkdir()
        original = out / "batch_report.md"
        original.write_bytes(b"my own notes")
        self.check(2, self.bad, "missing.mp4", "--out", out)
        generated = out / "batch_report_2.md"
        before = generated.read_bytes()
        self.check(2, self.bad, generated, "--out", out)
        self.assertEqual(generated.read_bytes(), before)
        edited = out / "batch_report_3.md"
        edited.write_bytes(edited.read_bytes() + b"reviewer notes")
        self.check(2, generated, self.bad, "--out", out)
        self.assertEqual(original.read_bytes(), b"my own notes")
        self.assertTrue(edited.read_bytes().endswith(b"reviewer notes"))
        self.assertTrue((out / "batch_report_4.md").is_file())
        missing = self.root / "missing-input.mp4"
        self.check(2, self.preview, missing, "--out", missing)
        self.assertFalse(missing.exists())

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_drop_preserves_multiple_paths_and_status(self):
        launcher = SCRIPT.with_name("video_qc_drop.cmd")
        clip = self.root / "中文 & 样片^!.mp4"
        shutil.copyfile(self.preview, clip)
        env = {**os.environ, "VIDEO_QC_PYTHON": sys.executable}
        for args, expected in [([], 2), ([self.bad, clip], 2),
                               ([clip, "--target", "160x90", "--allow-no-audio"], 0)]:
            result = subprocess.run([launcher, *args], input=b"\r\n", capture_output=True,
                                    cwd=self.root, env=env, timeout=30)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            self.assertIn(f"Exit code {expected}".encode(), result.stdout)
            if args:
                self.assertIn(b"qc_report.md", result.stdout)
        self.assertEqual(clip.read_bytes(), self.preview.read_bytes())
        detached = self.root / launcher.name
        shutil.copyfile(launcher, detached)
        result = subprocess.run([detached, clip], input=b"\r\n", capture_output=True,
                                cwd=self.root, env=env, timeout=20)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"shortcut", result.stdout)

    @unittest.skipUnless(os.name == "nt", "Windows launcher")
    def test_windows_multi_drag(self):
        out = self.root / "多选 有空格!"
        self.check(0, self.preview, self.noise, "--allow-no-audio", "--out", out, launcher=True)
        self.assertEqual(len(list(out.glob("*/qc_report.md"))), 2)
