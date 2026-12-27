import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


@unittest.skipUnless(os.name == "nt", "Windows batch launcher")
class LauncherTests(unittest.TestCase):
    def test_configured_python_forwards_exit_codes(self):
        launcher = Path(__file__).resolve().parents[1] / "video_qc.cmd"
        env = {**os.environ, "VIDEO_QC_PYTHON": sys.executable}
        with tempfile.TemporaryDirectory() as temp:
            def check(expected, *args):
                result = subprocess.run([launcher, *args], env=env, cwd=temp, capture_output=True)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

            check(0, "--help")
            check(2, "missing video.mp4")
            ffmpeg = env.get("FFMPEG_BIN") or shutil.which("ffmpeg")
            if ffmpeg and (env.get("FFPROBE_BIN") or shutil.which("ffprobe")):
                # A silent black clip must fail QC, even though the report is written.
                clip = Path(temp) / "black clip.mp4"
                subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                                "color=black:s=160x90:d=1", "-c:v", "mpeg4", clip], check=True)
                check(1, clip)
                self.assertTrue((Path(temp) / "black clip_qc" / "qc_report.md").is_file())
