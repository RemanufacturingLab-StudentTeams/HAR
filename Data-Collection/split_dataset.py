#!/usr/bin/env python
"""
Verdeel de verzamelde clips in train / val / test.

Er wordt per *bronvideo* gesplitst: alle clips uit dezelfde video komen in
dezelfde split. Anders lekken bijna identieke beelden van train naar test en
zijn je evaluatiescores te optimistisch. De splitsing gebeurt per label, zodat
elke klasse in elke split voorkomt (voor zover er genoeg video's zijn).

Voorbeelden:
    python split_dataset.py
    python split_dataset.py data --train 0.7 --val 0.15 --test 0.15 --seed 42
    python split_dataset.py --copy      # ook mappen dataset/<split>/<label>/ maken
"""

from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

SPLITS = ("train", "val", "test")


def split_counts(n: int, ratios: dict[str, float]) -> dict[str, int]:
    """Aantal video's per split; train krijgt er altijd minstens één."""
    val = round(n * ratios["val"])
    test = round(n * ratios["test"])
    if n >= 3:  # kleine datasets: elke split minstens één video (als gevraagd)
        val = max(val, 1) if ratios["val"] > 0 else 0
        test = max(test, 1) if ratios["test"] > 0 else 0
    while val + test >= n and (val or test):   # houd minstens 1 video voor train
        if test >= val and test:
            test -= 1
        else:
            val -= 1
    return {"train": n - val - test, "val": val, "test": test}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("data", type=Path, nargs="?", default=Path("data"),
                   help="Uitvoermap van collect.py (met clips.csv)")
    p.add_argument("--train", type=float, default=0.7)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42, help="Voor een reproduceerbare splitsing")
    p.add_argument("--copy", action="store_true",
                   help="Kopieer clips naar data/dataset/<split>/<label>/")
    args = p.parse_args(argv)

    if min(args.train, args.val, args.test) < 0:
        sys.exit("De verhoudingen mogen niet negatief zijn.")
    total = args.train + args.val + args.test
    if total <= 0:
        sys.exit("De verhoudingen moeten samen groter dan 0 zijn.")
    ratios = {"train": args.train / total, "val": args.val / total, "test": args.test / total}

    clips_csv = args.data / "clips.csv"
    if not clips_csv.exists():
        sys.exit(f"{clips_csv} niet gevonden. Draai eerst collect.py.")
    with clips_csv.open(newline="", encoding="utf-8") as f:
        clips = [r for r in csv.DictReader(f) if (args.data / r["clip_path"]).exists()]
    if not clips:
        sys.exit("Geen (bestaande) clips gevonden in clips.csv.")

    # label -> video -> [clips]
    groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in clips:
        groups[r["label"] or "unlabeled"][r["video_key"]].append(r)

    rng = random.Random(args.seed)
    assigned: dict[str, list[dict]] = {s: [] for s in SPLITS}
    summary = []
    for label in sorted(groups):
        videos = sorted(groups[label])      # sorteren -> reproduceerbaar met seed
        rng.shuffle(videos)
        counts = split_counts(len(videos), ratios)
        i = 0
        row = {"label": label, "videos": len(videos)}
        for s in SPLITS:
            chosen = videos[i:i + counts[s]]
            i += counts[s]
            for v in chosen:
                for c in groups[label][v]:
                    assigned[s].append({**c, "label": label})
            row[s] = sum(len(groups[label][v]) for v in chosen)
        summary.append(row)
        if len(videos) < 3:
            print(f"Let op: label '{label}' heeft maar {len(videos)} video('s); "
                  f"niet elke split krijgt voorbeelden.")

    out_dir = args.data / "splits"
    out_dir.mkdir(exist_ok=True)
    fields = ["clip_path", "label", "video_key", "start_s", "end_s", "frames_dir"]
    for s in SPLITS:
        with (out_dir / f"{s}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(sorted(assigned[s], key=lambda r: r["clip_path"]))
    (out_dir / "classes.txt").write_text("\n".join(sorted(groups)) + "\n", encoding="utf-8")

    if args.copy:
        ds = args.data / "dataset"
        if ds.exists():
            shutil.rmtree(ds)
        for s in SPLITS:
            for r in assigned[s]:
                src = args.data / r["clip_path"]
                dst = ds / s / r["label"] / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

    # Overzicht (aantallen clips)
    print(f"\n{'label':<24}{'video''s':>8}{'train':>8}{'val':>8}{'test':>8}")
    for r in summary:
        print(f"{r['label']:<24}{r['videos']:>8}{r['train']:>8}{r['val']:>8}{r['test']:>8}")
    print(f"{'totaal':<24}{sum(r['videos'] for r in summary):>8}"
          + "".join(f"{len(assigned[s]):>8}" for s in SPLITS))
    print(f"\nSplits geschreven naar {out_dir}"
          + (f", kopieën in {args.data / 'dataset'}" if args.copy else ""))


if __name__ == "__main__":
    main()
