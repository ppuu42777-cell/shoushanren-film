# -*- coding: utf-8 -*-
"""
《守山人的第二双眼睛》参赛交付全项本地检验套件
检验：MP4 ffprobe 参数、音画完整性、文件体积上限、海报与抽帧样图、
剧本一致性、作品简介字数、单页 HTML 零外部依赖合规性及诚实 AI/额度披露。
"""

import json
import os
import re
import subprocess
import unittest

import numpy as np
from PIL import Image

from script_data import EPISODES, FILM_META

HERE = os.path.dirname(os.path.abspath(__file__))
MP4_PATH = os.path.join(HERE, f"{FILM_META['title']}.mp4")


def ffprobe_json(path: str) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        path,
    ]
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


class TestFeitotoEntry(unittest.TestCase):
    def test_01_required_files_exist(self):
        required = [
            f"{FILM_META['title']}.mp4",
            "poster.png",
            "sample1.png",
            "sample2.png",
            "sample3.png",
            "index.html",
            "README.md",
            "剧本.md",
            "作品简介.md",
            "创作说明.md",
            "投稿清单.md",
            "script_data.py",
            "synth_bgm.py",
            "render_film.py",
        ]
        for fname in required:
            p = os.path.join(HERE, fname)
            self.assertTrue(os.path.isfile(p), f"Missing required file: {fname}")
            self.assertGreater(os.path.getsize(p), 0, f"Empty file: {fname}")

    def test_02_mp4_ffprobe_specs(self):
        info = ffprobe_json(MP4_PATH)
        fmt = info["format"]
        dur = float(fmt["duration"])
        size_mb = os.path.getsize(MP4_PATH) / (1024 * 1024)

        # Competition limits: ~20 min (19-21 min), < 500 MB
        self.assertGreaterEqual(dur, 1140.0, f"Duration too short: {dur:.2f}s")
        self.assertLessEqual(dur, 1260.0, f"Duration too long: {dur:.2f}s")
        self.assertLess(size_mb, 500.0, f"File too large: {size_mb:.2f} MB")

        vstreams = [s for s in info["streams"] if s["codec_type"] == "video"]
        astreams = [s for s in info["streams"] if s["codec_type"] == "audio"]
        self.assertEqual(len(vstreams), 1, "Expected 1 video stream")
        self.assertEqual(len(astreams), 1, "Expected 1 audio stream")

        vs = vstreams[0]
        self.assertEqual(vs["codec_name"], "h264")
        self.assertEqual(int(vs["width"]), 1280)
        self.assertEqual(int(vs["height"]), 720)
        self.assertEqual(vs["pix_fmt"], "yuv420p")
        num, den = map(int, vs["r_frame_rate"].split("/"))
        self.assertAlmostEqual(num / den, 24.0, places=2)

        as_ = astreams[0]
        self.assertEqual(as_["codec_name"], "aac")
        self.assertEqual(int(as_["channels"]), 2)
        self.assertEqual(int(as_["sample_rate"]), 44100)

    def test_03_audio_not_silent(self):
        # Measure mean volume over a 30s mid-film slice using ffmpeg volumedetect
        cmd = [
            "ffmpeg", "-v", "info", "-ss", "00:05:00", "-t", "30",
            "-i", MP4_PATH, "-af", "volumedetect", "-f", "null", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", res.stderr)
        self.assertIsNotNone(m, "volumedetect mean_volume not found")
        mean_db = float(m.group(1))
        self.assertGreater(mean_db, -45.0, f"Audio appears nearly silent: {mean_db} dB")
        self.assertLess(mean_db, -3.0, f"Audio appears clipped/too hot: {mean_db} dB")

    def test_04_stills_valid_and_distinct(self):
        arrays = {}
        for name in ("poster.png", "sample1.png", "sample2.png", "sample3.png"):
            img = Image.open(os.path.join(HERE, name))
            self.assertEqual(img.size, (1280, 720), f"Wrong size for {name}")
            arr = np.asarray(img.convert("RGB"), dtype=np.float32)
            self.assertGreater(float(arr.mean()), 15.0, f"{name} looks blank/black")
            self.assertGreater(float(arr.std()), 15.0, f"{name} lacks visual contrast")
            arrays[name] = arr

        # Verify the 3 extracted sample frames are visually distinct scenes
        for a, b in [("sample1.png", "sample2.png"), ("sample2.png", "sample3.png"), ("sample1.png", "sample3.png")]:
            diff = float(np.mean(np.abs(arrays[a] - arrays[b])))
            self.assertGreater(diff, 12.0, f"{a} and {b} look too similar (diff={diff:.2f})")

    def test_05_script_structure_and_sync(self):
        self.assertEqual(len(EPISODES), 10)
        self.assertGreaterEqual(FILM_META["episode_sec"], 60)
        script_md = _read_text(os.path.join(HERE, "剧本.md"))

        total_lines = 0
        for ep in EPISODES:
            self.assertIn(ep["title"], script_md)
            self.assertGreaterEqual(len(ep["lines"]), 12)
            prev_end = 0.0
            for t0, t1, spk, txt in ep["lines"]:
                self.assertGreater(t1, t0)
                self.assertGreaterEqual(t0, prev_end, f"Overlap in ep {ep['num']}")
                self.assertLessEqual(t1, FILM_META["episode_sec"] - FILM_META["fade_out_sec"])
                self.assertIn(txt, script_md, f"Line missing in 剧本.md: {txt}")
                prev_end = t1
                total_lines += 1
        self.assertEqual(total_lines, 150)

    def test_06_synopsis_length(self):
        txt = _read_text(os.path.join(HERE, "作品简介.md"))
        body = "\n".join(l for l in txt.splitlines() if not l.startswith("#")).strip()
        chars = len("".join(body.split()))
        self.assertGreaterEqual(chars, 260, f"作品简介 too short: {chars}")
        self.assertLessEqual(chars, 340, f"作品简介 too long: {chars}")

    def test_07_html_zero_dependency_and_content(self):
        html = _read_text(os.path.join(HERE, "index.html"))
        self.assertNotIn("data:video/mp4;base64", html)
        self.assertIsNone(re.search(r'(?:src|href)\s*=\s*["\']https?://', html, re.I), "External network dependency found in index.html")
        for needle in [
            "首届“飞兔兔杯”多彩青春AI短剧创作扶持计划",
            "未来畅想单元",
            "守山人的第二双眼睛",
            "poster.png",
            "sample1.png",
            "sample2.png",
            "sample3.png",
            "未使用",
            "免费",
        ]:
            self.assertIn(needle, html)
        for ep in EPISODES:
            self.assertIn(ep["title"], html)

    def test_08_honest_disclosure_docs(self):
        for doc in ("README.md", "创作说明.md", "投稿清单.md"):
            content = _read_text(os.path.join(HERE, doc))
            self.assertIn("未使用", content, f"{doc} missing honest non-free-token disclosure")
            self.assertIn("飞兔兔", content)
            self.assertIn("AI", content)
        checklist = _read_text(os.path.join(HERE, "投稿清单.md"))
        for item in ("ss.feitoto.com", "待本人", "身份证明", "报名表", "平台创作凭证"):
            self.assertIn(item, checklist)

    def test_09_opening_and_credits_frames_present(self):
        # Verify opening title card (00:08) and end AI disclosure card (19:48) are non-blank
        for ts in ("00:00:08", "00:19:48"):
            raw = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-ss", ts, "-i", MP4_PATH, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
            )
            arr = np.frombuffer(raw, dtype=np.uint8)
            self.assertEqual(arr.size, 1280 * 720 * 3)
            self.assertGreater(float(arr.mean()), 12.0, f"Frame at {ts} looks blank")
            self.assertGreater(float(arr.std()), 15.0, f"Frame at {ts} lacks content")


if __name__ == "__main__":
    unittest.main(verbosity=2)
