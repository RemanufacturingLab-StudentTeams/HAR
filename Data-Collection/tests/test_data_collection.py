"""Tests zonder internet, venster of ffmpeg.

Draaien vanuit deze map:  python -m unittest discover -s tests -v
"""
import csv
import io
import os
import shlex
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image

import collect
import dedup_frames
import gui
import menu
import split_dataset


class TempDirTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()


class CollectTest(TempDirTest):
    def test_resolution(self):
        self.assertEqual(collect.parse_resolution("640x640"), (640, 640))
        self.assertEqual(collect.parse_resolution("720p"), (1280, 720))
        self.assertEqual(collect.parse_resolution("641x481"), (640, 480))   # even maten
        with self.assertRaises(Exception):
            collect.parse_resolution("groot")

    def test_keywords_with_windows_line_endings(self):
        f = self.dir / "keywords.txt"
        f.write_bytes(b"# uitleg\r\ntool change | switch bits | 5\r\n\r\nlos woord\r\n")
        self.assertEqual(collect.read_keywords(f, 10),
                         [("tool_change", "switch bits", 5), ("los_woord", "los woord", 10)])

    def test_links(self):
        f = self.dir / "links.txt"
        f.write_text("https://a.nl/1\nUnscrewing | https://a.nl/2\n", encoding="utf-8")
        self.assertEqual(collect.read_links(f, "x"),
                         [("x", "https://a.nl/1"), ("unscrewing", "https://a.nl/2")])

    def test_rejected(self):
        (self.dir / "rejected.txt").write_text("Youtube:abc  # titel\n# niets\n", encoding="utf-8")
        self.assertEqual(collect.load_rejected(self.dir), {"Youtube:abc"})


class DedupTest(TempDirTest):
    def test_keeps_only_unique_frames(self):
        folder = self.dir / "frames" / "label" / "video"
        folder.mkdir(parents=True)
        left = Image.linear_gradient("L")
        left.save(folder / "frame_000001.png")
        left.save(folder / "frame_000002.png")                          # dubbel
        left.rotate(90).save(folder / "frame_000003.png")               # ander beeld
        Image.new("L", (256, 256)).save(folder / "frame_000004.png")    # leeg
        with redirect_stdout(io.StringIO()):
            stats = dedup_frames.run(self.dir)
        self.assertEqual((stats["unique"], stats["duplicate"], stats["blank"]), (2, 1, 1))
        kept = sorted(p.name for p in (self.dir / "frames_unique").rglob("*.png"))
        self.assertEqual(kept, ["frame_000001.png", "frame_000003.png"])


class SplitTest(TempDirTest):
    def test_clips_of_one_video_stay_together(self):
        rows = []
        for v in range(6):
            for c in range(3):
                path = f"videos/a/v{v}_clip{c}.mp4"
                (self.dir / path).parent.mkdir(parents=True, exist_ok=True)
                (self.dir / path).touch()
                rows.append({"video_key": f"Y:{v}", "label": "a", "clip_path": path})
        collect.append_csv(self.dir / "clips.csv", collect.CLIP_FIELDS, rows)
        with redirect_stdout(io.StringIO()):
            split_dataset.main([str(self.dir)])
        seen = []
        for s in split_dataset.SPLITS:
            with (self.dir / "splits" / f"{s}.csv").open(newline="", encoding="utf-8") as f:
                seen.append({r["video_key"] for r in csv.DictReader(f)})
        self.assertTrue(all(seen))
        self.assertEqual(sum(len(s) for s in seen), 6)      # geen video in twee splits


class MediaServerTest(TempDirTest):
    def test_serves_images_only_with_token(self):
        img, secret = self.dir / "een frame.jpg", self.dir / "geheim.txt"
        img.write_bytes(b"0123456789")
        secret.write_text("x")
        server = gui.MediaServer()
        self.addCleanup(server.httpd.server_close)
        self.addCleanup(server.httpd.shutdown)
        req = urllib.request.Request(server.url(img), headers={"Range": "bytes=2-4"})
        with urllib.request.urlopen(req) as r:
            self.assertEqual((r.status, r.read()), (206, b"234"))
        for url in (server.url(secret), server.url(img).replace(server.token, "fout")):
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(url)
            e.exception.close()


class LinuxTest(TempDirTest):
    """De Linux-kant van de app; draait ook op Windows."""

    def setUp(self):
        super().setUp()
        patcher = mock.patch.object(gui, "WINDOWS", False)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.api = gui.Api.__new__(gui.Api)     # zonder stdout om te leiden

    def test_open_and_reveal(self):
        f = self.dir / "a.mp4"
        f.touch()
        with mock.patch.object(gui.subprocess, "Popen") as popen:
            self.assertTrue(self.api.open_path(str(f)))
            self.assertEqual(popen.call_args.args[0], ["xdg-open", str(f)])
            self.assertTrue(self.api.reveal(str(f)))
            self.assertEqual(popen.call_args.args[0], ["xdg-open", str(self.dir)])
            popen.side_effect = FileNotFoundError
            self.assertFalse(self.api.open_path(str(f)))

    def test_shortcut(self):
        desktop = self.dir / "Bureaublad"
        desktop.mkdir()
        with mock.patch.object(gui.subprocess, "run", return_value=mock.Mock(stdout=f"{desktop}\n")), \
                mock.patch.dict(os.environ, {"XDG_DATA_HOME": str(self.dir / "share")}):
            result = self.api.make_shortcut()
        self.assertTrue(result["ok"], result)
        for folder in (desktop, self.dir / "share" / "applications"):
            text = (folder / "duplo-data-collection.desktop").read_text(encoding="utf-8")
            self.assertIn("start.sh", text)

    def test_desktop_entry_escapes_path(self):
        script = mock.Mock(__str__=lambda self: "/home/ik/50% $x/start.sh")
        self.assertIn('Exec=bash "/home/ik/50%% \\\\$x/start.sh"\n', gui._desktop_entry(script))

    def test_command_can_be_pasted_in_shell(self):
        argv = ["-s", "it's $HOME `x`", "-n", "5"]
        with mock.patch.object(menu.os, "name", "posix"):
            line = menu.cmdline("collect.py", argv)
        self.assertEqual(shlex.split(line), ["python", "collect.py", *argv])


if __name__ == "__main__":
    unittest.main()
