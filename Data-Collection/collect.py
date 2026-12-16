#!/usr/bin/env python
"""
Automatische data-collectie voor Human Action Recognition (HAR) video-datasets.

Bronnen:
  * losse links of een lijst met links (alles wat yt-dlp ondersteunt)
  * zoektermen: automatisch N video's per zoekterm van YouTube

Elke video wordt omgezet naar een vaste resolutie en fps, optioneel geknipt in
clips van vaste lengte en/of omgezet naar losse frames (eventueel ontdubbeld).
Video's krijgen een label (actieklasse) en komen in een map per label terecht.

Voorbeelden:
    python collect.py                       (zonder opties: interactief menu)
    python collect.py https://youtu.be/XXXX
    python collect.py -f links.txt -r 640x640 --fps 15 --mode crop --frames
    python collect.py -s "laptop disassembly unscrewing" --label unscrewing -n 20
    python collect.py -k keywords.txt --max-duration 900 --frames --frame-fps 2 --dedup
    python collect.py -k keywords.txt --dry-run
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import ui

try:
    import yt_dlp
except ImportError:
    sys.exit("yt-dlp ontbreekt. Installeer met:  pip install -r requirements.txt")

MANIFEST_FIELDS = [
    "timestamp", "url", "id", "extractor", "label", "query", "title", "uploader",
    "duration_s", "src_width", "src_height", "src_fps",
    "out_width", "out_height", "out_fps", "mode", "clip_length", "audio",
    "clip_count", "frame_count",
]
CLIP_FIELDS = ["video_key", "label", "clip_path", "start_s", "end_s",
               "frames_dir", "frame_count"]


class YtdlLogger:
    """Vangt meldingen van yt-dlp op, zodat ze netjes in onze eigen uitvoer komen."""

    def __init__(self):
        self.last_error = ""

    def debug(self, msg):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        msg = re.sub(r"\x1b\[[0-9;]*m", "", str(msg))
        self.last_error = msg.replace("ERROR: ", "").strip()


@dataclass
class Ctx:
    args: argparse.Namespace
    ffmpeg: str
    out: Path
    raw: Path
    manifest: Path
    clips: Path
    done: set
    rejected: set = field(default_factory=set)     # afgewezen video's (rejected.txt)
    log: YtdlLogger = field(default_factory=YtdlLogger)
    bar: ui.Progress | None = None      # huidige download-voortgang
    dl_bytes: float = 0.0


# ----------------------------------------------------------------------------
# Hulpfuncties
# ----------------------------------------------------------------------------

def find_ffmpeg() -> str:
    """ffmpeg op PATH, anders de meegeleverde binary van imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        sys.exit("ffmpeg niet gevonden. Installeer met:  pip install imageio-ffmpeg  "
                 "(of zet ffmpeg op je PATH).")


def parse_resolution(text: str) -> tuple[int, int]:
    """'1280x720' -> (1280, 720);  '720' of '720p' -> (1280, 720) (16:9)."""
    t = text.lower().strip()
    m = re.fullmatch(r"(\d+)\s*[x×:]\s*(\d+)", t)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
    else:
        m = re.fullmatch(r"(\d+)p?", t)
        if not m:
            raise argparse.ArgumentTypeError(
                f"Ongeldige resolutie '{text}'. Gebruik bijv. 1280x720 of 720p.")
        h = int(m.group(1))
        w = round(h * 16 / 9)
    # libx264 + yuv420p vereist even afmetingen
    w -= w % 2
    h -= h % 2
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("Resolutie moet groter dan 0 zijn.")
    return w, h


def safe_name(text: str, max_len: int = 60) -> str:
    text = re.sub(r"[^\w\-]+", "_", str(text), flags=re.UNICODE).strip("_")
    return text[:max_len] or "video"


def label_name(text: str) -> str:
    return safe_name(text, 40).lower() if text else ""


def read_lines(path: Path) -> list[list[str]]:
    """Niet-lege regels zonder #-commentaar, opgesplitst op '|'."""
    if not path.exists():
        sys.exit(f"Bestand niet gevonden: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append([p.strip() for p in line.split("|")])
    return rows


def read_links(path: Path, default_label: str) -> list[tuple[str, str]]:
    """Regels 'url' of 'label | url'  ->  [(label, url), ...]"""
    out = []
    for parts in read_lines(path):
        if len(parts) == 1:
            out.append((default_label, parts[0]))
        elif parts[1]:
            out.append((label_name(parts[0]), parts[1]))
    return out


def read_keywords(path: Path, default_n: int) -> list[tuple[str, str, int]]:
    """Regels 'zoekterm', 'label | zoekterm' of 'label | zoekterm | aantal'."""
    out = []
    for parts in read_lines(path):
        if len(parts) == 1:
            out.append((label_name(parts[0]), parts[0], default_n))
        else:
            try:
                n = int(parts[2]) if len(parts) > 2 and parts[2] else default_n
            except ValueError:          # bijv. 'tien' i.p.v. 10: gewoon het standaardaantal
                n = default_n
            if parts[1]:
                out.append((label_name(parts[0]), parts[1], max(1, n)))
    return out


def done_key(extractor, vid, w, h, fps, mode, clip) -> str:
    """Unieke sleutel per video + uitvoerinstellingen."""
    return f"{extractor}:{vid}:{w}x{h}@{float(fps):g}:{mode}:clip{float(clip or 0):g}"


def ensure_header(path: Path, fields: list[str]) -> None:
    """Oud CSV-bestand met andere kolommen? Dan opzij zetten als .bak."""
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header != fields:
        bak = path.with_suffix(".csv.bak")
        path.replace(bak)
        ui.status("warn", f"{path.name} had een oud formaat en is hernoemd naar {bak.name}")


def load_done_ids(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    with manifest.open(newline="", encoding="utf-8") as f:
        return {done_key(r["extractor"], r["id"], r["out_width"], r["out_height"],
                         r["out_fps"], r["mode"], r.get("clip_length"))
                for r in csv.DictReader(f)}


REJECT_FILE = "rejected.txt"


def load_rejected(out: Path) -> set[str]:
    """Afgewezen video's: één 'Extractor:id' per regel (# = commentaar, bijv. de titel)."""
    p = out / REJECT_FILE
    if not p.exists():
        return set()
    keys = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        key = line.split("#", 1)[0].strip()
        if key:
            keys.add(key)
    return keys


def append_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerows(rows)


def duration_check(duration, args) -> str:
    """Lege string = ok, anders de reden van afwijzing."""
    if duration is None:
        return ""
    if args.min_duration and duration < args.min_duration:
        return f"te kort ({duration:.0f}s < {args.min_duration:g}s)"
    if args.max_duration and duration > args.max_duration:
        return f"te lang ({duration:.0f}s > {args.max_duration:g}s)"
    return ""


def rel(path: Path, base: Path) -> str:
    """Pad relatief aan de uitvoermap, zodat de dataset verplaatsbaar is."""
    return path.relative_to(base).as_posix()


# ----------------------------------------------------------------------------
# ffmpeg met voortgang
# ----------------------------------------------------------------------------

def run_ffmpeg(cmd: list[str], duration: float | None, bar: ui.Progress) -> None:
    """Draai ffmpeg en toon de voortgang (procent, tijd, snelheid, resterend)."""
    cmd = [cmd[0], "-progress", "pipe:1", "-nostats"] + cmd[1:]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL,   # anders leest ffmpeg mee met het menu
                            text=True, encoding="utf-8", errors="replace",
                            # geen zwart consolevenster tonen (vooral in de desktop-app)
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    err: list[str] = []
    reader = threading.Thread(target=lambda: err.append(proc.stderr.read()), daemon=True)
    reader.start()
    pos, speed = 0.0, ""
    try:
        bar.update(0, duration or None, "starten...", force=True)
        for line in proc.stdout:
            key, _, val = line.strip().partition("=")
            if key in ("out_time_us", "out_time_ms") and val.isdigit():
                pos = int(val) / 1_000_000
            elif key == "speed":
                speed = val.strip()
            elif key == "progress":
                extra = f"{ui.fmt_time(pos)} / {ui.fmt_time(duration)}"
                try:    # snelheid alleen gebruiken om de resterende tijd te berekenen
                    x = float(speed.rstrip("x"))
                    if duration and x > 0:
                        extra += f"  nog {ui.fmt_time((duration - pos) / x)}"
                except ValueError:
                    pass
                bar.update(pos, duration or None, extra)
        proc.wait()
    except KeyboardInterrupt:
        proc.kill()
        raise
    finally:
        reader.join(timeout=2)
        bar.finish()
    if proc.returncode != 0:
        tail = "\n".join("".join(err).strip().splitlines()[-8:])
        raise RuntimeError(f"ffmpeg faalde:\n{tail}")


# ----------------------------------------------------------------------------
# Omzetten
# ----------------------------------------------------------------------------

def video_filter(w: int, h: int, fps: float, mode: str) -> str:
    if mode == "pad":       # behoud beeldverhouding, zwarte balken
        scale = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                 f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black")
    elif mode == "crop":    # behoud beeldverhouding, randen wegsnijden
        scale = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
    else:                   # stretch: uitrekken naar exacte maat
        scale = f"scale={w}:{h}"
    return f"fps={fps},{scale},setsar=1"


def convert(ctx: Ctx, src: Path, out_dir: Path, stem: str, duration) -> list[tuple[Path, float, object]]:
    """Zet om naar doelresolutie/fps. Geeft [(pad, start, eind), ...] terug."""
    a = ctx.args
    w, h = a.resolution
    cmd = [ctx.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src),
           "-vf", video_filter(w, h, a.fps, a.mode),
           "-c:v", "libx264", "-preset", a.preset, "-crf", str(a.crf), "-pix_fmt", "yuv420p"]
    cmd += ["-an"] if a.no_audio else ["-c:a", "aac", "-b:a", "128k"]
    bar = ui.Progress("Omzetten", ui.magenta)

    if not a.clip_length:
        dst = out_dir / f"{stem}.mp4"
        run_ffmpeg(cmd + ["-movflags", "+faststart", str(dst)], duration, bar)
        return [(dst, 0.0, duration if duration is not None else "")]

    # In clips van vaste lengte knippen (keyframe op elke grens -> exacte knippen)
    L = a.clip_length
    min_clip = a.min_clip if a.min_clip is not None else L / 2
    seglist = out_dir / f"{stem}_segments.csv"
    run_ffmpeg(cmd + ["-force_key_frames", f"expr:gte(t,n_forced*{L})",
                      "-f", "segment", "-segment_time", str(L), "-reset_timestamps", "1",
                      "-segment_format_options", "movflags=+faststart",
                      "-segment_list", str(seglist), "-segment_list_type", "csv",
                      str(out_dir / f"{stem}_clip%03d.mp4")], duration, bar)
    outputs = []
    with seglist.open(newline="", encoding="utf-8") as f:
        for name, start, end in csv.reader(f):
            p = out_dir / name
            start, end = float(start), float(end)
            if end - start < min_clip:      # te korte restclip aan het eind
                p.unlink(missing_ok=True)
                continue
            outputs.append((p, round(start, 3), round(end, 3)))
    seglist.unlink(missing_ok=True)
    return outputs


def extract_frames(ctx: Ctx, video: Path, out_dir: Path, duration, label: str) -> int:
    a = ctx.args
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"frame_*.{a.frame_format}"):   # oude frames van een eerdere run weg
        old.unlink(missing_ok=True)
    cmd = [ctx.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video)]
    if a.frame_fps:
        cmd += ["-vf", f"fps={a.frame_fps}"]
    if a.frame_format == "jpg":
        cmd += ["-q:v", "2"]
    cmd.append(str(out_dir / f"frame_%06d.{a.frame_format}"))
    dur = float(duration) if duration not in (None, "") else None
    run_ffmpeg(cmd, dur, ui.Progress(label, ui.magenta))
    return len(list(out_dir.glob(f"*.{a.frame_format}")))


# ----------------------------------------------------------------------------
# Downloaden + verwerken
# ----------------------------------------------------------------------------

def make_ydl(ctx: Ctx) -> "yt_dlp.YoutubeDL":
    h = ctx.args.resolution[1]
    max_h = max(h, 360)  # niet onnodig hoge resolutie downloaden

    def on_progress(d):
        bar = ctx.bar
        if bar is None:
            return
        if d["status"] == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            done = d.get("downloaded_bytes") or 0
            info = d.get("info_dict") or {}
            kind = "geluid" if info.get("vcodec") == "none" else "beeld"
            extra = f"{kind}  {ui.fmt_bytes(done)} / {ui.fmt_bytes(total)}"
            if d.get("speed"):
                extra += f"  {ui.fmt_bytes(d['speed'])}/s"
            if d.get("eta") is not None:
                extra += f"  nog {ui.fmt_time(d['eta'])}"
            bar.update(done, total, extra)
        elif d["status"] == "finished":
            ctx.dl_bytes += d.get("total_bytes") or d.get("downloaded_bytes") or 0

    def on_postprocess(d):
        if ctx.bar is not None and d.get("status") == "started":
            ctx.bar.message("beeld en geluid samenvoegen...")

    opts = {
        "format": f"bv*[height<={max_h}]+ba/b[height<={max_h}]/bv*+ba/b",
        "outtmpl": str(ctx.raw / "%(extractor)s_%(id)s.%(ext)s"),
        "merge_output_format": "mp4",
        "ffmpeg_location": ctx.ffmpeg,
        "noplaylist": not ctx.args.playlist,
        "ignoreerrors": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "restrictfilenames": True,
        "logger": ctx.log,
        "progress_hooks": [on_progress],
        "postprocessor_hooks": [on_postprocess],
    }
    if ctx.args.cookies_from_browser:
        opts["cookiesfrombrowser"] = (ctx.args.cookies_from_browser,)
    return yt_dlp.YoutubeDL(opts)


def iter_entries(info: dict):
    """Vlakt playlists/kanalen af tot losse video-entries."""
    if info is None:
        return
    if info.get("_type") in ("playlist", "multi_video") or "entries" in info:
        for e in info.get("entries") or []:
            yield from iter_entries(e)
    else:
        yield info


def downloaded_path(ydl, entry: dict) -> Path | None:
    for d in entry.get("requested_downloads") or []:
        p = d.get("filepath") or d.get("_filename")
        if p and Path(p).exists():
            return Path(p)
    p = Path(ydl.prepare_filename(entry))
    if p.exists():
        return p
    matches = list(p.parent.glob(p.stem + ".*"))  # na merge kan extensie anders zijn
    return matches[0] if matches else None


def entry_key(ctx: Ctx, extractor, vid) -> str:
    a = ctx.args
    w, h = a.resolution
    return done_key(extractor, vid, w, h, a.fps, a.mode, a.clip_length)


def fetch_info(ctx: Ctx, ydl, url: str, what: str = "Video-informatie ophalen"):
    ctx.log.last_error = ""
    with ui.Spinner(what):
        return ydl.extract_info(url, download=False)


def process_entry(ctx: Ctx, ydl, entry: dict, label: str, query: str, url: str,
                  pos: str = "") -> str:
    """Download + verwerk één video. Geeft 'ok', 'skip', 'filtered' of 'fail'."""
    a = ctx.args
    w, h = a.resolution
    extractor = entry.get("extractor_key") or entry.get("extractor") or "web"
    title = entry.get("title") or entry.get("id")
    duration = entry.get("duration")
    key = entry_key(ctx, extractor, entry.get("id"))

    if key in ctx.done and not a.force:
        ui.status("skip", f"al verwerkt: {title}")
        return "skip"
    if f"{extractor}:{entry.get('id')}" in ctx.rejected:
        ui.status("skip", f"afgewezen: {title}")
        return "skip"
    if entry.get("live_status") in ("is_live", "is_upcoming"):
        ui.status("filter", f"livestream: {title}")
        return "filtered"
    reason = duration_check(duration, a)
    if reason:
        ui.status("filter", f"{reason}: {title}")
        return "filtered"

    ui.out(f"\n  {ui.bold(title)}  {ui.dim(f'({ui.fmt_time(duration)})')}"
           + (f"  {ui.dim(pos)}" if pos else ""))
    try:
        # 1. downloaden
        ctx.bar, ctx.dl_bytes = ui.Progress("Downloaden", ui.blue), 0.0
        ctx.log.last_error = ""
        entry = ydl.process_ie_result(entry, download=True)
        secs = ctx.bar.elapsed
        ctx.bar.finish()
        ctx.bar = None
        src = downloaded_path(ydl, entry) if entry else None
        if not src:
            raise RuntimeError(ctx.log.last_error or "download mislukt")
        size = ui.fmt_bytes(ctx.dl_bytes or src.stat().st_size)
        ui.status("down", f"gedownload  {ui.dim(f'{size} in {secs:.0f}s')}")

        # 2. omzetten (+ knippen)
        vid_dir = ctx.out / "videos" / label if label else ctx.out / "videos"
        vid_dir.mkdir(parents=True, exist_ok=True)
        stem = (f"{safe_name(extractor)}_{entry['id']}_{safe_name(title, 40)}"
                f"_{w}x{h}_{a.fps:g}fps")
        t0 = time.monotonic()
        outputs = convert(ctx, src, vid_dir, stem, duration)
        what = f"{len(outputs)} clips van {a.clip_length:g}s" if a.clip_length else "1 video"
        ui.status("conv", f"{w}x{h} @ {a.fps:g} fps ({a.mode}), {what}  "
                          f"{ui.dim(f'in {time.monotonic() - t0:.0f}s')}")

        # 3. frames
        clip_rows, total_frames = [], 0
        t0 = time.monotonic()
        for i, (path, start, end) in enumerate(outputs, 1):
            frames_dir, n = "", ""
            if a.frames:
                fd = ctx.out / "frames" / label / path.stem if label else ctx.out / "frames" / path.stem
                clip_dur = (end - start) if isinstance(end, (int, float)) else duration
                step = f"Frames {i}/{len(outputs)}" if len(outputs) > 1 else "Frames"
                n = extract_frames(ctx, path, fd, clip_dur, step)
                total_frames += n
                frames_dir = rel(fd, ctx.out)
            clip_rows.append({
                "video_key": f"{extractor}:{entry['id']}", "label": label,
                "clip_path": rel(path, ctx.out), "start_s": start, "end_s": end,
                "frames_dir": frames_dir, "frame_count": n,
            })
        if a.frames:
            ui.status("frames", f"{total_frames} frames opgeslagen  "
                                f"{ui.dim(f'in {time.monotonic() - t0:.0f}s')}")

        if not a.keep_raw:
            src.unlink(missing_ok=True)

        append_csv(ctx.clips, CLIP_FIELDS, clip_rows)
        append_csv(ctx.manifest, MANIFEST_FIELDS, [{
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "url": entry.get("webpage_url") or url,
            "id": entry.get("id"), "extractor": extractor,
            "label": label, "query": query, "title": title,
            "uploader": entry.get("uploader", ""),
            "duration_s": duration if duration is not None else "",
            "src_width": entry.get("width", ""), "src_height": entry.get("height", ""),
            "src_fps": entry.get("fps", ""),
            "out_width": w, "out_height": h, "out_fps": a.fps, "mode": a.mode,
            "clip_length": a.clip_length or "", "audio": not a.no_audio,
            "clip_count": len(outputs), "frame_count": total_frames if a.frames else "",
        }])
        ctx.done.add(key)
        ui.status("ok", f"klaar  {ui.dim(rel(vid_dir, ctx.out) + '/')}")
        return "ok"
    except KeyboardInterrupt:
        raise
    except Exception as e:
        if ctx.bar:
            ctx.bar.finish()
            ctx.bar = None
        ui.status("fail", f"{title}: {e}")
        return "fail"


def process_url(ctx: Ctx, ydl, url: str, label: str) -> dict:
    stats = {"ok": 0, "skip": 0, "filtered": 0, "fail": 0}
    try:
        info = fetch_info(ctx, ydl, url)
    except Exception as e:
        ctx.log.last_error = str(e)
        info = None
    if info is None:
        ui.status("fail", f"kon {url} niet ophalen"
                          + (f": {ctx.log.last_error}" if ctx.log.last_error else ""))
        stats["fail"] += 1
        return stats
    entries = list(iter_entries(info))
    for i, entry in enumerate(entries, 1):
        if entry is None:
            stats["fail"] += 1
            continue
        pos = f"video {i}/{len(entries)}" if len(entries) > 1 else ""
        stats[process_entry(ctx, ydl, entry, label, "", url, pos)] += 1
    return stats


def search(query: str, pool: int) -> list[dict]:
    """Snelle (platte) YouTube-zoekopdracht: alleen id/titel/duur, nog geen download."""
    opts = {"quiet": True, "no_warnings": True, "extract_flat": "in_playlist",
            "ignoreerrors": True, "logger": YtdlLogger()}
    with yt_dlp.YoutubeDL(opts) as s:
        res = s.extract_info(f"ytsearch{pool}:{query}", download=False)
    return [e for e in (res or {}).get("entries") or [] if e and e.get("id")]


MAX_SEARCH = 1000  # nooit meer dan zoveel zoekresultaten bekijken per zoekterm


def find_candidate(args, query: str, exclude: set[str], done: set[str], rejected: set[str]) -> dict | None:
    """Zoek de eerstvolgende video die door de filters komt en niet in 'exclude' zit.

    Wordt gebruikt om na het afwijzen in een preview meteen een vervanger te vinden.
    """
    w, h = args.resolution
    pool = 20
    while True:
        cands = search(query, pool)
        for e in cands:
            vid_key = f"{e.get('ie_key') or 'Youtube'}:{e['id']}"
            if vid_key in exclude or vid_key in rejected:
                continue
            if done_key(e.get("ie_key") or "Youtube", e["id"], w, h, args.fps, args.mode,
                        args.clip_length) in done:
                continue
            if e.get("live_status") in ("is_live", "is_upcoming") or duration_check(e.get("duration"), args):
                continue
            return {"key": vid_key, "title": e.get("title") or "", "duration": ui.fmt_time(e.get("duration")),
                    "query": query}
        if len(cands) < pool or pool >= MAX_SEARCH:
            return None
        pool = min(pool * 2, MAX_SEARCH)


def process_search(ctx: Ctx, ydl, query: str, label: str, n: int) -> dict:
    """Blijf zoeken en downloaden tot er n nieuwe video's gelukt zijn voor deze zoekterm.

    Er worden steeds meer zoekresultaten opgevraagd (telkens 2x zoveel) tot het doel
    gehaald is, YouTube geen nieuwe resultaten meer geeft, of MAX_SEARCH bereikt is.
    """
    a = ctx.args
    stats = {"ok": 0, "skip": 0, "filtered": 0, "fail": 0}
    pool = min(max(n * a.search_factor, n + 5), MAX_SEARCH)  # eerste ronde, extra ivm filters/fouten
    seen: set[str] = set()
    shown = 0                                                # alleen voor de preview
    label_txt = label or "-"
    ui.status("search", f"\"{query}\"  " + ui.dim(f"label: {label_txt}, doel: {n}"))

    while True:
        try:
            with ui.Spinner(f"YouTube doorzoeken ({pool} resultaten)"):
                cands = search(query, pool)
        except Exception as e:
            ui.status("fail", f"zoeken mislukt: {e}")
            stats["fail"] += 1
            return stats
        new = [e for e in cands if e["id"] not in seen]
        if not new:
            if not seen:
                ui.status("warn", "geen resultaten gevonden")
            break
        seen.update(e["id"] for e in new)

        for e in new:
            done = shown if a.dry_run else stats["ok"]
            vid_key = f"{e.get('ie_key') or 'Youtube'}:{e['id']}"
            key = entry_key(ctx, e.get("ie_key") or "Youtube", e["id"])
            reason = ("afgewezen" if vid_key in ctx.rejected else
                      "al verwerkt" if key in ctx.done and not a.force else
                      "livestream" if e.get("live_status") in ("is_live", "is_upcoming") else
                      duration_check(e.get("duration"), a))

            if a.dry_run:                                    # alleen laten zien, niets downloaden
                if reason:
                    ui.preview("x", e.get("duration"), e.get("title") or "", vid_key, reason, query)
                elif done < n:
                    ui.preview("+", e.get("duration"), e.get("title") or "", vid_key, query=query)
                    shown += 1
                if shown >= n:
                    break
                continue

            if done >= n:
                break
            # goedkope voorfilters op de zoekresultaten, vóór de volledige extractie
            if reason:
                stats["skip" if reason in ("al verwerkt", "afgewezen") else "filtered"] += 1
                continue
            url = e.get("url") or f"https://www.youtube.com/watch?v={e['id']}"
            info = fetch_info(ctx, ydl, url)
            if info is None:
                ui.status("fail", f"{e.get('title', url)}: {ctx.log.last_error or 'niet beschikbaar'}")
                stats["fail"] += 1
                continue
            pos = f"video {stats['ok'] + 1} van {n}"
            stats[process_entry(ctx, ydl, info, label, query, url, pos)] += 1

        done = shown if a.dry_run else stats["ok"]
        if done >= n:
            break
        if len(cands) < pool or pool >= MAX_SEARCH:          # YouTube heeft er niet meer
            break
        pool = min(pool * 2, MAX_SEARCH)
        ui.status("search", f"nog {n - done} nodig, verder zoeken  {ui.dim(f'({pool} resultaten)')}")

    if a.dry_run:
        ui.out(f"  {ui.bold(f'{min(shown, n)} van {n}')} zouden gedownload worden  "
               f"{ui.dim('(+ = downloaden, x = gefilterd)')}")
    elif stats["ok"] < n:
        ui.status("warn", f"maar {stats['ok']} van {n} nieuwe video's gevonden na {len(seen)} "
                          f"zoekresultaten. Probeer een andere zoekterm of ruimere filters.")
    return stats


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Verzamel video's (links of zoektermen) en zet ze om naar een vaste "
                    "resolutie en fps voor een HAR-dataset. Zonder opties start het menu.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    src = p.add_argument_group("bronnen")
    src.add_argument("urls", nargs="*", help="Eén of meer links")
    src.add_argument("-f", "--file", type=Path,
                     help="Bestand met links: 'url' of 'label | url' per regel")
    src.add_argument("-s", "--search", action="append", default=[], metavar="ZOEKTERM",
                     help="Zoek op YouTube en download -n video's (meerdere keren mogelijk)")
    src.add_argument("-k", "--keywords", type=Path,
                     help="Bestand met zoektermen: 'label | zoekterm | aantal' per regel")
    src.add_argument("-n", "--count", type=int, default=10,
                     help="Aantal video's per zoekterm")
    src.add_argument("--label", default="",
                     help="Label (actieklasse) voor links/zoektermen zonder eigen label")
    src.add_argument("--playlist", action="store_true",
                     help="Bij een playlist-link alle video's downloaden")
    src.add_argument("--search-factor", type=int, default=3,
                     help="Zoek n x factor kandidaten, om filters/fouten op te vangen")
    src.add_argument("--dry-run", action="store_true",
                     help="Toon alleen wat zoektermen opleveren, download niets")

    flt = p.add_argument_group("filters")
    flt.add_argument("--min-duration", type=float, default=None, metavar="SEC",
                     help="Sla video's korter dan dit over")
    flt.add_argument("--max-duration", type=float, default=None, metavar="SEC",
                     help="Sla video's langer dan dit over")

    out = p.add_argument_group("uitvoer")
    out.add_argument("-r", "--resolution", type=parse_resolution, default="1280x720",
                     help="Doelresolutie, bijv. 1920x1080, 1280x720, 640x640 of 720p")
    out.add_argument("--fps", type=float, default=30, help="Doel-framerate")
    out.add_argument("-m", "--mode", choices=["pad", "crop", "stretch"], default="pad",
                     help="pad = zwarte balken, crop = bijsnijden, stretch = uitrekken")
    out.add_argument("-o", "--output", type=Path, default=Path("data"), help="Uitvoermap")
    out.add_argument("--clip-length", type=float, default=None, metavar="SEC",
                     help="Knip elke video in clips van zoveel seconden")
    out.add_argument("--min-clip", type=float, default=None, metavar="SEC",
                     help="Gooi een restclip korter dan dit weg (standaard: halve clip-lengte)")
    out.add_argument("--no-audio", action="store_true", help="Audio verwijderen")
    out.add_argument("--keep-raw", action="store_true", help="Originele download bewaren")
    out.add_argument("--force", action="store_true", help="Opnieuw verwerken, ook als al gedaan")
    out.add_argument("--crf", type=int, default=20, help="Kwaliteit (lager = beter, 18-28)")
    out.add_argument("--preset", default="medium", help="x264 preset (ultrafast ... veryslow)")
    out.add_argument("--cookies-from-browser", metavar="BROWSER",
                     help="Gebruik cookies uit je browser (chrome/firefox/edge)")

    fr = p.add_argument_group("frames")
    fr.add_argument("--frames", action="store_true", help="Ook losse frames exporteren")
    fr.add_argument("--frame-fps", type=float, default=None,
                    help="Frames per seconde voor export (standaard = --fps)")
    fr.add_argument("--frame-format", choices=["jpg", "png"], default="jpg")
    fr.add_argument("--dedup", action="store_true",
                    help="Na afloop vergelijkbare frames wegfilteren -> frames_unique/")
    fr.add_argument("--dedup-threshold", type=int, default=10,
                    help="Hoe verschillend frames moeten zijn (0-64, hoger = strenger filteren)")

    p.add_argument("--plain", action="store_true",
                   help="Geen kleuren en geen bewegende voortgang (screenreaders, logbestanden)")
    return p


def main(argv: list[str] | None = None) -> None:
    if argv is None and len(sys.argv) == 1 and sys.stdin.isatty():
        import menu  # geen opties opgegeven -> interactief menu
        return menu.main()
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.plain:
        ui.set_plain()
    if args.dedup and not args.frames:
        parser.error("--dedup werkt alleen samen met --frames")
    default_label = label_name(args.label)

    # Taken verzamelen: ("url", label, url, 0) of ("search", label, query, n)
    tasks = [("url", default_label, u, 0) for u in args.urls]
    if args.file:
        tasks += [("url", lab, u, 0) for lab, u in read_links(args.file, default_label)]
    tasks += [("search", default_label or label_name(q), q, args.count) for q in args.search]
    if args.keywords:
        tasks += [("search", lab, q, n) for lab, q, n in read_keywords(args.keywords, args.count)]
    tasks = list(dict.fromkeys(tasks))  # dubbele taken weg, volgorde behouden
    if not tasks:
        parser.print_help()
        sys.exit("\nGeef een link, -f links.txt, -s \"zoekterm\" of -k keywords.txt op.")

    out = args.output
    ctx = Ctx(args=args, ffmpeg=find_ffmpeg(), out=out, raw=out / "raw",
              manifest=out / "manifest.csv", clips=out / "clips.csv", done=set())
    if not args.dry_run:
        ctx.raw.mkdir(parents=True, exist_ok=True)
        ensure_header(ctx.manifest, MANIFEST_FIELDS)
        ensure_header(ctx.clips, CLIP_FIELDS)
    ctx.done = load_done_ids(ctx.manifest)
    ctx.rejected = load_rejected(out)

    w, h = args.resolution
    settings = [f"{w}x{h}", f"{args.fps:g} fps", args.mode]
    if args.clip_length:
        settings.append(f"clips van {args.clip_length:g}s")
    if args.frames:
        settings.append("frames" + (" + ontdubbelen" if args.dedup else ""))
    settings_txt = ", ".join(settings)
    ui.out(f"{ui.bold(str(len(tasks)))} taak/taken  {ui.dim(settings_txt)}  "
           f"{ui.dim('-> ' + str(out))}" + (ui.yellow("  [DRY RUN]") if args.dry_run else ""))

    start = time.monotonic()
    totals = {"ok": 0, "skip": 0, "filtered": 0, "fail": 0}
    per_label: dict[str, int] = {}
    with make_ydl(ctx) as ydl:
        for i, (kind, label, target, n) in enumerate(tasks, 1):
            ui.header(f"Taak {i}/{len(tasks)}: {'link' if kind == 'url' else 'zoekterm'}"
                      + (f"  [{label}]" if label else ""))
            if kind == "url":
                if args.dry_run:
                    ui.status("info", f"{target}  {ui.dim('(dry run: links worden niet gecontroleerd)')}")
                    continue
                stats = process_url(ctx, ydl, target, label)
            else:
                stats = process_search(ctx, ydl, target, label, n)
            for k, v in stats.items():
                totals[k] += v
            per_label[label or "(geen)"] = per_label.get(label or "(geen)", 0) + stats["ok"]

    if ctx.raw.exists() and not args.keep_raw and not any(ctx.raw.iterdir()):
        ctx.raw.rmdir()

    if args.dry_run:
        ui.out(f"\n{ui.yellow('Dry run klaar')}, er is niets gedownload.")
        return

    if args.dedup and totals["ok"]:
        import dedup_frames
        ui.header("Frames ontdubbelen")
        dedup_frames.run(out, threshold=args.dedup_threshold)

    ui.header("Klaar")
    ok, skip, filtered, fail = totals["ok"], totals["skip"], totals["filtered"], totals["fail"]
    ui.out(f"  {ui.green(f'{ok} gelukt')}   {ui.dim(f'{skip} overgeslagen')}   "
           f"{ui.yellow(f'{filtered} gefilterd')}   "
           + (ui.red(f"{fail} mislukt") if fail else ui.dim("0 mislukt"))
           + f"   {ui.dim('tijd ' + ui.fmt_time(time.monotonic() - start))}")
    if any(per_label.values()):
        ui.out("  Nieuw per label: " + ", ".join(f"{ui.bold(k)} {v}" for k, v in per_label.items() if v))
    ui.out(f"  {ui.dim('Manifest:')} {ctx.manifest}\n  {ui.dim('Clips:   ')} {ctx.clips}")
    sys.exit(1 if totals["fail"] and not totals["ok"] else 0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        ui.out(f"\n{ui.yellow('Afgebroken door gebruiker.')}")
        sys.exit(130)
