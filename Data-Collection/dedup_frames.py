#!/usr/bin/env python
"""
Vergelijk alle frames en houd alleen de unieke over.

Hoe het werkt:
  1. Elk frame krijgt een 'perceptual hash' (dHash): een vingerafdruk van 64 bits
     die beschrijft hoe het beeld eruitziet (lichte/donkere overgangen), niet
     de exacte pixels. Bijna gelijke beelden krijgen bijna gelijke hashes.
  2. Frames worden op volgorde (per video chronologisch) langsgelopen. Elk frame
     wordt vergeleken met ALLE frames die al bewaard zijn. Verschillen er minder
     dan --threshold bits met één ervan, dan is het een duplicaat.
  3. Lege frames (zwart beeld, overgangen) worden ook weggefilterd.
  4. De unieke frames worden gekopieerd naar frames_unique/ (zelfde mappen).
     De originele frames blijven staan, tenzij je --delete gebruikt.

Voorbeelden:
    python dedup_frames.py                         # data/frames -> data/frames_unique
    python dedup_frames.py data --threshold 10     # agressiever filteren
    python dedup_frames.py data --scope video      # alleen binnen dezelfde video vergelijken
    python dedup_frames.py data --extract 2        # eerst 2 frames/s uit data/videos halen
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ui

try:
    import numpy as np
    from PIL import Image
except ImportError:
    sys.exit("numpy/Pillow ontbreken. Installeer met:  pip install -r requirements.txt")

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------------------
# Hashen
# ----------------------------------------------------------------------------

def frame_hash(path: Path, size: int) -> tuple[np.ndarray, float]:
    """dHash (size*size bits, als uint64-woorden) + helderheidsspreiding (std)."""
    with Image.open(path) as img:
        img.draft("L", (size * 16, size * 16))   # JPEG sneller verkleind decoderen
        gray = img.convert("L")
        std = float(np.asarray(gray.resize((32, 32))).std())
        small = gray.resize((size + 1, size), Image.Resampling.LANCZOS)
    a = np.asarray(small, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return np.packbits(bits).view(np.uint64), std


def safe_hash(path: Path, size: int):
    """Zoals frame_hash, maar een kapotte/onleesbare afbeelding geeft None i.p.v. een crash."""
    try:
        return frame_hash(path, size)
    except Exception:
        return None


def group_key(rel: Path, scope: str) -> str:
    """Bepaal binnen welke groep frames met elkaar vergeleken worden."""
    if scope == "all":
        return ""
    if scope == "video":
        return rel.parent.as_posix()
    # label: frames/<label>/<video>/frame.jpg -> <label>; zonder label -> ""
    return rel.parts[0] if len(rel.parts) >= 3 else ""


# ----------------------------------------------------------------------------
# Frames uit bestaande video's halen (optioneel)
# ----------------------------------------------------------------------------

def extract_missing(data: Path, frames_root: Path, fps: float, fmt: str) -> int:
    import collect
    ffmpeg = collect.find_ffmpeg()
    videos_root = data / "videos"
    videos = sorted(videos_root.rglob("*.mp4")) if videos_root.exists() else []
    todo = [v for v in videos
            if not (frames_root / v.relative_to(videos_root).parent / v.stem).exists()]
    if not todo:
        ui.status("info", "alle video's hebben al frames")
        return 0
    ui.status("frames", f"frames uit {len(todo)} video('s) halen ({fps:g} per seconde)")
    for i, v in enumerate(todo, 1):
        out_dir = frames_root / v.relative_to(videos_root).parent / v.stem
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(v),
               "-vf", f"fps={fps}"] + (["-q:v", "2"] if fmt == "jpg" else [])
        collect.run_ffmpeg(cmd + [str(out_dir / f"frame_%06d.{fmt}")], None,
                           ui.Progress(f"Video {i}/{len(todo)}", ui.magenta))
    ui.status("ok", f"frames uit {len(todo)} video('s) gehaald")
    return len(todo)


# ----------------------------------------------------------------------------
# Ontdubbelen
# ----------------------------------------------------------------------------

def run(data: Path, threshold: int = 10, scope: str = "all", hash_size: int = 8,
        blank: float = 8.0, keep_blank: bool = False, delete: bool = False,
        out_name: str = "frames_unique") -> dict:
    data = Path(data)
    frames_root = data / "frames" if (data / "frames").is_dir() else data
    files = sorted(p for p in frames_root.rglob("*")
                   if p.suffix.lower() in IMAGE_EXT and out_name not in p.parts)
    if not files:
        ui.status("warn", f"geen frames gevonden in {frames_root}")
        return {"total": 0, "unique": 0, "duplicate": 0, "blank": 0, "broken": 0}

    out_root = frames_root.parent / out_name
    if not delete and out_root.exists():
        if out_root.resolve() == frames_root.resolve():
            sys.exit("Uitvoermap mag niet gelijk zijn aan de framesmap.")
        shutil.rmtree(out_root)  # wordt volledig opnieuw opgebouwd

    total = len(files)
    ui.status("info", f"{total} frames vergelijken  {ui.dim(f'(drempel {threshold}, '
                      f'bereik: {scope})')}")

    # 1. hashen (parallel, volgorde blijft behouden)
    t0 = time.monotonic()
    bar = ui.Progress("Hashen", ui.cyan)
    hashes: list = []
    with ThreadPoolExecutor() as pool:
        for i, h in enumerate(pool.map(lambda p: safe_hash(p, hash_size), files,
                                       chunksize=32), 1):
            hashes.append(h)
            bar.update(i, total, f"{i}/{total} frames")
    bar.finish()

    # 2. vergelijken met alle reeds bewaarde frames (per groep)
    bar = ui.Progress("Vergelijken", ui.cyan)
    kept: dict[str, tuple[np.ndarray, list[int], int]] = {}
    rows, stats = [], {"total": total, "unique": 0, "duplicate": 0, "blank": 0, "broken": 0}
    for i, (path, hashed) in enumerate(zip(files, hashes)):
        rel = path.relative_to(frames_root)
        if hashed is None:                               # onleesbaar bestand: overslaan
            rows.append((rel, "broken", "", ""))
            stats["broken"] += 1
            bar.update(i + 1, total)
            continue
        h, std = hashed
        if not keep_blank and std < blank:
            rows.append((rel, "blank", "", ""))
            stats["blank"] += 1
        else:
            g = group_key(rel, scope)
            arr, idx, n = kept.get(g, (np.empty((64, h.size), np.uint64), [], 0))
            dup = None
            if n:
                dist = np.bitwise_count(arr[:n] ^ h).sum(axis=1)
                j = int(dist.argmin())
                if dist[j] <= threshold:
                    dup = (j, int(dist[j]))
            if dup:
                rows.append((rel, "duplicate", files[idx[dup[0]]].relative_to(frames_root), dup[1]))
                stats["duplicate"] += 1
            else:
                if n == len(arr):                        # array laten groeien
                    arr = np.concatenate([arr, np.empty_like(arr)])
                arr[n] = h
                idx.append(i)
                kept[g] = (arr, idx, n + 1)
                rows.append((rel, "unique", "", ""))
                stats["unique"] += 1
        bar.update(i + 1, total, f"{stats['unique']} uniek, "
                                 f"{stats['duplicate']} dubbel, {stats['blank']} leeg")
    bar.finish()

    # 3. resultaat wegschrijven
    bar = ui.Progress("Opslaan", ui.cyan)
    for i, (rel, status, _, _) in enumerate(rows, 1):
        src = frames_root / rel
        if delete:
            if status in ("duplicate", "blank"):     # onleesbare bestanden laten we staan
                src.unlink(missing_ok=True)
        elif status == "unique":
            dst = out_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        bar.update(i, total)
    bar.finish()

    report = frames_root.parent / "dedup_report.csv"
    with report.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "status", "duplicate_of", "distance"])
        for rel, status, of, dist in rows:
            w.writerow([Path(rel).as_posix(), status, Path(of).as_posix() if of else "", dist])

    pct = 100 * stats["unique"] / total
    detail = (f"{stats['duplicate']} dubbel, {stats['blank']} leeg"
              + (f", {stats['broken']} onleesbaar" if stats["broken"] else "")
              + f", in {time.monotonic() - t0:.0f}s")
    ui.status("ok", f"{ui.green(str(stats['unique']))} unieke frames over van {total} "
                    f"({pct:.0f}%)  {ui.dim(detail)}")
    where = frames_root if delete else out_root
    ui.status("info", f"unieke frames: {where}")
    ui.status("info", f"rapport:       {report}")
    return stats


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Vergelijk alle frames en houd alleen de unieke over.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("data", type=Path, nargs="?", default=Path("data"),
                   help="Datamap (met frames/) of direct een map met frames")
    p.add_argument("-t", "--threshold", type=int, default=10,
                   help="Max. aantal verschillende bits (van 64) om als duplicaat te tellen. "
                        "Hoger = meer wegfilteren. 0 = alleen (bijna) identiek")
    p.add_argument("--scope", choices=["all", "label", "video"], default="all",
                   help="Vergelijk met alle frames, alleen binnen hetzelfde label, "
                        "of alleen binnen dezelfde video")
    p.add_argument("--hash-size", type=int, choices=[8, 16], default=8,
                   help="16 = fijnere vergelijking (drempel dan x4 nemen)")
    p.add_argument("--blank", type=float, default=8.0,
                   help="Frames met minder helderheidsspreiding dan dit gelden als leeg")
    p.add_argument("--keep-blank", action="store_true", help="Lege frames niet wegfilteren")
    p.add_argument("--delete", action="store_true",
                   help="Duplicaten en lege frames definitief verwijderen i.p.v. kopiëren")
    p.add_argument("--extract", type=float, metavar="FPS",
                   help="Eerst frames halen uit data/videos (voor video's zonder frames)")
    p.add_argument("--frame-format", choices=["jpg", "png"], default="jpg")
    p.add_argument("--plain", action="store_true", help="Geen kleuren/animaties")
    args = p.parse_args(argv)
    if args.plain:
        ui.set_plain()

    if args.extract:
        extract_missing(args.data, args.data / "frames", args.extract, args.frame_format)
    run(args.data, args.threshold, args.scope, args.hash_size, args.blank,
        args.keep_blank, args.delete)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        ui.out(f"\n{ui.yellow('Afgebroken door gebruiker.')}")
        sys.exit(130)
