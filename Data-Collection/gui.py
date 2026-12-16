#!/usr/bin/env python
"""
Desktop-app voor DUPLO Data-Collection.

Start met:   python gui.py     (of DUPLO.pyw / start.bat, op Linux start.sh)

De interface is HTML/CSS (gui/index.html) in een eigen venster via pywebview.
Taken (verzamelen, ontdubbelen, splitsen) draaien in een achtergrondthread;
alle meldingen en voortgang komen via ui.set_sink() als events binnen en de
interface haalt ze op met poll().
"""

from __future__ import annotations

import base64
import csv
import io
import os
import shutil
import subprocess
import sys
import threading
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # relatieve paden (data, keywords.txt) altijd vanuit de projectmap
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ui            # noqa: E402
import collect       # noqa: E402
import dedup_frames  # noqa: E402
import split_dataset  # noqa: E402
from menu import cmdline  # noqa: E402

EDITABLE = {"keywords.txt", "links.txt"}
VIDEO_EXT = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
WINDOWS = sys.platform == "win32"


def _xdg_open(p: Path) -> bool:
    """Linux: open een map of bestand met het standaardprogramma."""
    try:
        subprocess.Popen(["xdg-open", str(p)], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:          # xdg-utils niet geïnstalleerd
        return False
    return True


def _desktop_entry(script: Path) -> str:
    """Inhoud van een Linux-snelkoppeling (.desktop) die dit script start."""
    path = str(script)
    for c in '\\"`$':       # tekens met een speciale betekenis binnen aanhalingstekens
        path = path.replace(c, "\\" + c)
    path = path.replace("\\", "\\\\").replace("%", "%%")
    return ("[Desktop Entry]\nType=Application\nName=DUPLO Data-Collection\n"
            f'Exec=bash "{path}"\nTerminal=false\nCategories=Utility;\n')


class MediaServer:
    """Kleine webserver op 127.0.0.1 die alleen foto's en video's levert.

    Het venster mag lokale bestanden (file://) niet direct tonen, via deze server
    wel. Alleen bereikbaar op deze computer, met een geheime sleutel in de link,
    en alleen voor beeld- en videobestanden. Ondersteunt 'Range' zodat je in
    video's kunt doorspoelen.
    """

    def __init__(self):
        import http.server
        import mimetypes
        import re
        import secrets
        import urllib.parse

        self.token = secrets.token_urlsafe(16)
        allowed = VIDEO_EXT | dedup_frames.IMAGE_EXT
        token = self.token

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                parts = urllib.parse.urlparse(self.path).path.split("/", 2)
                if len(parts) < 3 or parts[1] != token:
                    return self.send_error(404)
                p = Path(urllib.parse.unquote(parts[2]))
                if p.suffix.lower() not in allowed or not p.is_file():
                    return self.send_error(404)
                size = p.stat().st_size
                start, end, status = 0, size - 1, 200
                m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
                if m and size:
                    if m.group(1):
                        start = int(m.group(1))
                        end = int(m.group(2)) if m.group(2) else size - 1
                    elif m.group(2):  # laatste N bytes
                        start = max(0, size - int(m.group(2)))
                    end = min(end, size - 1)
                    if start > end:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        return self.end_headers()
                    status = 206
                self.send_response(status)
                self.send_header("Content-Type", mimetypes.guess_type(p.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Cache-Control", "max-age=600")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                try:
                    with p.open("rb") as f:
                        f.seek(start)
                        left = end - start + 1
                        while left > 0:
                            chunk = f.read(min(256 * 1024, left))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            left -= len(chunk)
                except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                    pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def url(self, p: Path) -> str:
        import urllib.parse
        path = urllib.parse.quote(p.resolve().as_posix(), safe="/")
        return f"http://127.0.0.1:{self.port}/{self.token}/{path}"


def _pretty(stem: str) -> str:
    """Bestandsnaam leesbaar maken als er geen titel bekend is."""
    import re
    stem = re.sub(r"_\d+x\d+_[\d.]+fps(_clip\d+)?$", "", stem)
    return stem.replace("_", " ").strip() or stem


class LineWriter(io.TextIOBase):
    """Vangt print()-uitvoer op en stuurt die regel voor regel door."""

    def __init__(self, emit):
        self.emit = emit
        self.buf = ""

    def write(self, s: str) -> int:
        self.buf += s.replace("\r", "\n")
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip():
                self.emit(line)
        return len(s)

    def flush(self) -> None:
        pass


class StreamRouter(io.TextIOBase):
    """Vervangt sys.stdout/stderr: uitvoer van de taak-thread gaat naar de app,
    al het andere naar de originele stream (zodat niets in een kringetje loopt)."""

    def __init__(self, orig, api: "Api"):
        self.orig = orig
        self.api = api

    def write(self, s: str) -> int:
        if threading.get_ident() == self.api._job_ident and self.api._writer:
            return self.api._writer.write(s)
        if self.orig:
            return self.orig.write(s)
        return len(s)

    def flush(self) -> None:
        if self.orig:
            self.orig.flush()

    def isatty(self) -> bool:
        return False


def _num(params: dict, key: str, kind=float, required=False):
    val = str(params.get(key, "")).strip()
    if not val:
        if required:
            raise ValueError(f"'{key}' is verplicht")
        return None
    try:
        num = kind(val)
    except ValueError:
        raise ValueError(f"'{val}' is geen geldig getal")
    if num < 0:
        raise ValueError(f"'{val}' mag niet negatief zijn")
    return num


def _g(v) -> str:
    """15.0 -> '15', 0.5 -> '0.5'"""
    return f"{v:g}" if isinstance(v, float) else str(v)


def _lines(text: str) -> list[str]:
    return [l.strip() for l in str(text or "").splitlines() if l.strip()]


def _write_csv(path: Path, fields, rows) -> None:
    """CSV veilig wegschrijven: eerst naar een tijdelijk bestand, dan in één keer vervangen.
    Valt het programma halverwege uit, dan blijft het oude bestand heel."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _clip_number(clip_path: str) -> str:
    """'..._clip003.mp4' -> 'clip 4' (leeg als het geen clipnummer is)."""
    try:
        return "clip " + str(int(clip_path.rsplit("_clip", 1)[1].split(".")[0]) + 1)
    except (IndexError, ValueError):
        return ""


class Api:
    """Alles wat de interface (JavaScript) kan aanroepen."""

    def __init__(self):
        self._lock = threading.Lock()
        self._events: list[dict] = []
        self._progress: dict | None = None
        self._running = False
        self._job_id = 0
        self._window = None
        self._job_ident = None
        self._media: MediaServer | None = None
        self._lib_cache: dict = {}              # bestandslijsten van de bibliotheek
        self._writer = LineWriter(lambda line: self._emit({"type": "log", "text": line}))
        sys.stdout = StreamRouter(sys.stdout, self)
        sys.stderr = StreamRouter(sys.stderr, self)

    # ---------------------------------------------------------------- events
    def _emit(self, ev: dict) -> None:
        with self._lock:
            if ev["type"] == "progress":
                self._progress = ev
                return
            if ev["type"] == "progress_end":
                self._progress = None
                return
            ev["job"] = self._job_id
            self._events.append(ev)

    def poll(self, cursor: int = 0) -> dict:
        with self._lock:
            return {"events": self._events[cursor:], "cursor": len(self._events),
                    "progress": self._progress, "running": self._running,
                    "job": self._job_id}

    # ----------------------------------------------------------------- taken
    def start(self, kind: str, params: dict) -> dict:
        if self._running:
            return {"ok": False, "error": "Er loopt al een taak."}
        try:
            func, script, argv, title = self._build(kind, params or {})
        except Exception as e:
            return {"ok": False, "error": str(e)}
        ui.CANCEL.clear()
        with self._lock:
            self._job_id += 1
            self._running = True
        self._emit({"type": "job_start", "title": title, "kind": kind,
                    "command": cmdline(script, argv),
                    "time": datetime.now().strftime("%H:%M")})
        threading.Thread(target=self._run, args=(func, argv), daemon=True).start()
        return {"ok": True, "job": self._job_id}

    def cancel(self) -> bool:
        if self._running:
            ui.CANCEL.set()
            self._emit({"type": "status", "kind": "warn", "label": "LET OP",
                        "text": "stoppen..."})
        return True

    def _run(self, func, argv: list[str]) -> None:
        ok, msg, cancelled = True, "", False
        self._job_ident = threading.get_ident()
        try:
            func(argv)
        except SystemExit as e:
            if isinstance(e.code, str):
                ok, msg = False, e.code
            else:
                ok = e.code in (0, None)
                if not ok:
                    msg = "Er ging iets mis."
        except KeyboardInterrupt:
            ok, cancelled, msg = False, True, "Gestopt."
        except Exception as e:
            ok, msg = False, f"{type(e).__name__}: {e}"
            self._emit({"type": "log", "text": traceback.format_exc()})
        finally:
            self._writer.write("\n")      # laatste halve regel doorsturen
            self._job_ident = None
            self._lib_cache.clear()       # er kunnen nieuwe bestanden zijn
            with self._lock:
                self._progress = None
            self._emit({"type": "job_end", "ok": ok, "cancelled": cancelled, "message": msg})
            with self._lock:
                self._running = False

    def _build(self, kind: str, p: dict):
        if kind == "collect":
            return self._build_collect(p)
        if kind == "dedup":
            data = str(p.get("data") or "data")
            argv = [data, "--threshold", str(_num(p, "threshold", int) or 10),
                    "--scope", p.get("scope") or "all"]
            if p.get("extract"):
                argv += ["--extract", _g(_num(p, "extract_fps") or 2)]
            return dedup_frames.main, "dedup_frames.py", argv, "Unieke frames maken"
        if kind == "split":
            argv = [str(p.get("data") or "data")]
            for k in ("train", "val", "test"):
                v = _num(p, k)
                if v is not None:
                    argv += [f"--{k}", _g(v)]
            argv += ["--seed", str(_num(p, "seed", int) or 42)]
            if p.get("copy"):
                argv.append("--copy")
            return split_dataset.main, "split_dataset.py", argv, "Splitsen"
        raise ValueError(f"Onbekende taak: {kind}")

    def _build_collect(self, p: dict):
        mode = p.get("mode", "links")
        argv: list[str] = []
        items = _lines(p.get("text"))
        if mode == "links":
            if not items:
                raise ValueError("Plak eerst een link.")
            argv += items
            title = f"{len(items)} link" + ("s" if len(items) > 1 else "")
        elif mode == "search":
            if not items:
                raise ValueError("Typ eerst een zoekterm.")
            for q in items:
                argv += ["-s", q]
            argv += ["-n", str(_num(p, "count", int) or 10)]
            title = "Zoeken: " + ", ".join(items[:2]) + (" ..." if len(items) > 2 else "")
        elif mode == "keywords":
            path = p.get("keywords_file") or "keywords.txt"
            if not Path(path).is_file():
                raise ValueError(f"Bestand '{path}' bestaat niet.")
            argv += ["-k", path, "-n", str(_num(p, "count", int) or 10)]
            title = f"Alle zoektermen ({Path(path).name})"
        else:
            raise ValueError(f"Onbekende modus: {mode}")

        if str(p.get("label") or "").strip() and mode != "keywords":
            argv += ["--label", p["label"].strip()]
            title += f", label {collect.label_name(p['label'])}"
        res = str(p.get("resolution") or "1280x720")
        try:
            collect.parse_resolution(res)
        except Exception as e:
            raise ValueError(str(e))
        argv += ["-r", res, "--fps", _g(_num(p, "fps") or 30), "--mode", p.get("fit") or "pad"]
        if p.get("clip"):
            argv += ["--clip-length", _g(_num(p, "clip_length") or 10)]
        for key, flag in (("max_duration", "--max-duration"), ("min_duration", "--min-duration")):
            v = _num(p, key)
            if v:
                argv += [flag, _g(v)]
        if p.get("no_audio"):
            argv.append("--no-audio")
        if p.get("frames"):
            argv.append("--frames")
            v = _num(p, "frame_fps")
            if v:
                argv += ["--frame-fps", _g(v)]
            if p.get("dedup"):
                argv += ["--dedup", "--dedup-threshold", str(_num(p, "dedup_threshold", int) or 10)]
        argv += ["-o", str(p.get("output") or "data")]
        if p.get("dry_run"):
            argv.append("--dry-run")
            short = title.split(": ", 1)[1] if title.startswith("Zoeken: ") else title[0].lower() + title[1:]
            title = "Preview: " + short
        return collect.main, "collect.py", argv, title

    # -------------------------------------------------------------- overzicht
    def overview(self, data: str = "data") -> dict:
        d = Path(data or "data")
        res = {"exists": d.is_dir(), "path": str(d.resolve()), "labels": [],
               "totals": {"videos": 0, "clips": 0, "frames": 0, "unique": 0}}
        if not d.is_dir():
            return res
        videos, clips = Counter(), Counter()
        if (d / "manifest.csv").exists():
            with (d / "manifest.csv").open(newline="", encoding="utf-8") as f:
                videos = Counter(r.get("label") or "(geen)" for r in csv.DictReader(f))
        if (d / "clips.csv").exists():
            with (d / "clips.csv").open(newline="", encoding="utf-8") as f:
                clips = Counter(r.get("label") or "(geen)" for r in csv.DictReader(f))
        from menu import count_files
        frames, unique = count_files(d / "frames"), count_files(d / "frames_unique")
        for label in sorted(set(videos) | set(clips) | set(frames) | set(unique)):
            row = {"label": label, "videos": videos[label], "clips": clips[label],
                   "frames": frames[label], "unique": unique[label]}
            res["labels"].append(row)
            for k in res["totals"]:
                res["totals"][k] += row[k]
        return res

    def thumbnails(self, data: str = "data", n: int = 12) -> list[dict]:
        """Kleine voorbeeldplaatjes, gelijkmatig verspreid over de (unieke) frames."""
        d = Path(data or "data")
        folder = d / "frames_unique" if (d / "frames_unique").is_dir() else d / "frames"
        if not folder.is_dir():
            return []
        files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in dedup_frames.IMAGE_EXT)
        if not files:
            return []
        step = max(1, len(files) // n)
        out = []
        from PIL import Image
        for p in files[::step][:n]:
            try:
                with Image.open(p) as im:
                    im.thumbnail((240, 240))
                    buf = io.BytesIO()
                    im.convert("RGB").save(buf, "JPEG", quality=75)
                rel = p.relative_to(folder)
                out.append({"src": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
                            "label": rel.parts[0] if len(rel.parts) >= 3 else ""})
            except Exception:
                continue
        return out

    # -------------------------------------------------------------- bestanden
    def read_text(self, name: str) -> str:
        if name not in EDITABLE:
            raise ValueError("Dit bestand kan hier niet bewerkt worden.")
        p = ROOT / name
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def save_text(self, name: str, text: str) -> bool:
        if name not in EDITABLE:
            raise ValueError("Dit bestand kan hier niet bewerkt worden.")
        (ROOT / name).write_text(text.replace("\r\n", "\n"), encoding="utf-8")
        return True

    def pick_folder(self) -> str:
        return self._pick("folder")

    def pick_file(self) -> str:
        return self._pick("file")

    def _pick(self, what: str) -> str:
        import webview
        if not self._window:
            return ""
        FD = getattr(webview, "FileDialog", None)
        kind = (FD.FOLDER if what == "folder" else FD.OPEN) if FD else \
            (webview.FOLDER_DIALOG if what == "folder" else webview.OPEN_DIALOG)
        res = self._window.create_file_dialog(kind, directory=str(ROOT))
        if not res:
            return ""
        p = Path(res[0] if isinstance(res, (list, tuple)) else res)
        try:
            return p.relative_to(ROOT).as_posix() or "."
        except ValueError:
            return str(p)

    def open_path(self, path: str) -> bool:
        p = (ROOT / path) if not Path(path).is_absolute() else Path(path)
        if not p.exists():
            return False
        if not WINDOWS:
            return _xdg_open(p)
        os.startfile(str(p))  # opent de map in Verkenner
        return True

    def reveal(self, path: str) -> bool:
        """Open Verkenner met dit bestand geselecteerd (Linux: alleen de map)."""
        p = Path(path)
        if not p.exists():
            return False
        if not WINDOWS:
            return _xdg_open(p.parent)
        subprocess.Popen(["explorer", f"/select,{p}"], creationflags=NO_WINDOW)
        return True

    # ------------------------------------------------------------- bibliotheek
    def library(self, data: str = "data", kind: str = "videos", label: str = "",
                offset: int = 0, limit: int = 60) -> dict:
        """Video's of frames in de datamap, per label, in pagina's."""
        d = Path(data or "data")
        folder = {"videos": d / "videos", "frames": d / "frames",
                  "unique": d / "frames_unique"}.get(kind, d / "videos")
        exts = VIDEO_EXT if kind == "videos" else dedup_frames.IMAGE_EXT
        res = {"exists": folder.is_dir(), "folder": str(folder.resolve()), "labels": [],
               "total": 0, "items": []}
        if not folder.is_dir():
            return res

        def label_of(p: Path) -> str:
            parts = p.relative_to(folder).parts
            depth = 2 if kind == "videos" else 3   # videos/<label>/x.mp4, frames/<label>/<video>/x.jpg
            return parts[0] if len(parts) >= depth else ""

        # Eerste pagina: altijd opnieuw scannen. Volgende pagina's ('Meer laden', bladeren
        # in de viewer): de lijst van de eerste pagina hergebruiken, dat is veel sneller.
        cache_key = (str(folder.resolve()), kind)
        cached = self._lib_cache.get(cache_key)
        if offset and cached:
            files, titles = cached
        else:
            files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in exts)
            titles = self._titles(d)
            self._lib_cache[cache_key] = (files, titles)
        counts = Counter(label_of(p) for p in files)
        res["labels"] = [{"label": k, "count": v} for k, v in sorted(counts.items())]
        chosen = [p for p in files if not label or label_of(p) == label]
        res["total"] = len(chosen)

        if self._media is None:
            self._media = MediaServer()
        for p in chosen[offset:offset + limit]:
            if kind == "videos":
                key = p.relative_to(d).as_posix()
                info = titles.get(key, {})
                name = info.get("title") or _pretty(p.stem)
                meta = info.get("clip", "")
            else:
                video_dir = p.parent.relative_to(folder).as_posix()
                info = titles.get("frames/" + video_dir, {})
                name = info.get("title") or _pretty(p.parent.name)
                meta = "frame " + p.stem.split("_")[-1].lstrip("0")
                if info.get("clip"):
                    meta = info["clip"] + ", " + meta
            res["items"].append({"url": self._media.url(p), "path": str(p.resolve()), "name": name,
                                 "key": info.get("key", ""),
                                 "meta": meta, "label": label_of(p)})
        return res

    def _titles(self, d: Path) -> dict:
        """Koppel bestandspaden aan de echte videotitel (uit manifest.csv en clips.csv)."""
        out: dict[str, dict] = {}
        man, clips = d / "manifest.csv", d / "clips.csv"
        if not (man.exists() and clips.exists()):
            return out
        with man.open(newline="", encoding="utf-8") as f:
            names = {f"{r['extractor']}:{r['id']}": r.get("title", "") for r in csv.DictReader(f)}
        with clips.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        per_video = Counter(r["video_key"] for r in rows)
        for r in rows:
            clip = _clip_number(r["clip_path"]) if per_video[r["video_key"]] > 1 else ""
            info = {"title": names.get(r["video_key"], ""), "clip": clip, "key": r["video_key"]}
            out[r["clip_path"]] = info
            if r.get("frames_dir"):
                out[r["frames_dir"]] = info
        return out

    # -------------------------------------------------------------- afwijzen
    def reject(self, data: str, key: str, title: str = "") -> bool:
        """Video op de afwijslijst zetten (wordt bij zoeken en downloaden overgeslagen)."""
        d = Path(data or "data")
        d.mkdir(parents=True, exist_ok=True)
        if key in collect.load_rejected(d):
            return True
        title = " ".join(str(title).split())[:100]
        with (d / collect.REJECT_FILE).open("a", encoding="utf-8") as f:
            f.write(f"{key}  # {title}\n" if title else f"{key}\n")
        return True

    def find_replacement(self, p: dict, query: str, exclude: list) -> dict:
        """Na afwijzen in een preview: zoek meteen de volgende geschikte video voor deze zoekterm."""
        try:
            _, _, argv, _ = self._build_collect(dict(p or {}, mode="search", text=query, dry_run=True))
            args = collect.build_parser().parse_args(argv)
            out = Path((p or {}).get("output") or "data")
            item = collect.find_candidate(args, query, set(exclude or []),
                                          collect.load_done_ids(out / "manifest.csv"),
                                          collect.load_rejected(out))
        except (Exception, SystemExit) as e:
            return {"ok": False, "error": str(e) or "zoeken mislukt"}
        return {"ok": True, "item": item}

    def unreject(self, data: str, key: str) -> bool:
        p = Path(data or "data") / collect.REJECT_FILE
        if p.exists():
            lines = [l for l in p.read_text(encoding="utf-8").splitlines()
                     if l.split("#", 1)[0].strip() != key]
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            os.replace(tmp, p)
        return True

    def reject_video(self, data: str, key: str, title: str = "") -> dict:
        """Gedownloade video uit de dataset halen: bestanden naar afgewezen/, regels uit de CSV's."""
        if self._running:
            return {"ok": False, "error": "Wacht tot de taak klaar is."}
        d = Path(data or "data")
        if not key:
            return {"ok": False, "error": "Onbekende video."}
        trash = d / "afgewezen"
        moved = 0

        def move(rel: str) -> None:
            nonlocal moved
            src = d / rel
            if rel and src.exists():
                dst = trash / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    shutil.rmtree(dst) if dst.is_dir() else dst.unlink()
                shutil.move(str(src), str(dst))
                moved += 1

        clips_csv, man_csv = d / "clips.csv", d / "manifest.csv"
        if clips_csv.exists():
            with clips_csv.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fields, rows = reader.fieldnames, list(reader)
            keep = [r for r in rows if r["video_key"] != key]
            for r in rows:
                if r["video_key"] == key:
                    move(r["clip_path"])
                    if r.get("frames_dir"):
                        move(r["frames_dir"])
                        move("frames_unique" + r["frames_dir"][len("frames"):])
            _write_csv(clips_csv, fields, keep)
        if man_csv.exists():
            with man_csv.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fields, rows = reader.fieldnames, list(reader)
            _write_csv(man_csv, fields, [r for r in rows if f"{r['extractor']}:{r['id']}" != key])
        self.reject(str(d), key, title)
        self._lib_cache.clear()
        return {"ok": True, "moved": moved}

    def labels(self, data: str = "data") -> list[str]:
        """Alle bekende labels: mappen in videos/, manifest, keywords.txt en links.txt."""
        d = Path(data or "data")
        found: set[str] = set()
        if (d / "videos").is_dir():
            found |= {p.name for p in (d / "videos").iterdir() if p.is_dir()}
        if (d / "manifest.csv").exists():
            with (d / "manifest.csv").open(newline="", encoding="utf-8") as f:
                found |= {r.get("label") or "" for r in csv.DictReader(f)}
        if (ROOT / "keywords.txt").exists():
            found |= {lab for lab, _, _ in collect.read_keywords(ROOT / "keywords.txt", 10)}
        if (ROOT / "links.txt").exists():
            found |= {lab for lab, _ in collect.read_links(ROOT / "links.txt", "")}
        found.discard("")
        return sorted(found)

    # -------------------------------------------------------------- extra's
    def make_shortcut(self) -> dict:
        """Snelkoppeling 'DUPLO Data-Collection' op het bureaublad (Linux: ook in het app-menu)."""
        if not WINDOWS:
            return self._make_linux_shortcut()
        target = str(ROOT / "DUPLO.pyw").replace("'", "''")
        workdir = str(ROOT).replace("'", "''")
        ps = ("$d=[Environment]::GetFolderPath('Desktop');"
              "$s=(New-Object -ComObject WScript.Shell).CreateShortcut(\"$d\\DUPLO Data-Collection.lnk\");"
              f"$s.TargetPath='{target}';$s.WorkingDirectory='{workdir}';$s.Save()")
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                           capture_output=True, text=True, creationflags=NO_WINDOW)
        return {"ok": r.returncode == 0, "error": r.stderr.strip()[-300:],
                "message": "Snelkoppeling staat op je bureaublad"}

    def _make_linux_shortcut(self) -> dict:
        home = Path.home()
        try:
            desktop = Path(subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True,
                                          text=True).stdout.strip() or home / "Desktop")
        except OSError:
            desktop = home / "Desktop"
        data_home = Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share")
        targets = [data_home / "applications"]
        # xdg-user-dir geeft de thuismap terug als er geen bureaublad is
        on_desktop = desktop.is_dir() and desktop != home
        if on_desktop:
            targets.append(desktop)
        try:
            for folder in targets:
                folder.mkdir(parents=True, exist_ok=True)
                f = folder / "duplo-data-collection.desktop"
                f.write_text(_desktop_entry(ROOT / "start.sh"), encoding="utf-8")
                f.chmod(0o755)
        except OSError as e:
            return {"ok": False, "error": str(e)}
        return {"ok": True, "error": "", "message": "Snelkoppeling staat in je app-menu"
                + (" en op je bureaublad" if on_desktop else "")}


def _clear_web_cache(storage: Path) -> None:
    """De interface altijd vers laden.

    Het venster bewaart pagina's in een cache. Zonder dit zie je na een update van
    gui/index.html nog de oude versie. Alleen de cache gaat weg: instellingen zoals
    thema, kleur en labels staan in 'Local Storage' en blijven bewaard.
    """
    base = storage / "EBWebView" / "Default"
    for name in ("Cache", "Code Cache", "GPUCache"):
        shutil.rmtree(base / name, ignore_errors=True)


def main() -> None:
    try:
        import webview
    except ImportError:
        sys.exit("pywebview ontbreekt. Installeer met:  pip install -r requirements.txt")
    if sys.platform == "linux":      # de Qt-versie komt mee via requirements.txt
        os.environ.setdefault("PYWEBVIEW_GUI", "qt")
    storage = ROOT / ".webview"
    _clear_web_cache(storage)
    api = Api()
    ui.set_sink(api._emit)
    window = webview.create_window(
        "DUPLO Data-Collection", url=str(ROOT / "gui" / "index.html"), js_api=api,
        width=1280, height=860, min_size=(940, 640), background_color="#F5F4EE")
    api._window = window
    webview.start(private_mode=False, storage_path=str(storage))


if __name__ == "__main__":
    main()
