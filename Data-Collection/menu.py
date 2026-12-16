#!/usr/bin/env python
"""
Interactief menu voor collect.py, dedup_frames.py en split_dataset.py.

Start met:   python menu.py      (of terminal.bat / terminal.sh)
Het menu stelt de vragen, laat het bijbehorende commando zien en voert het uit.
Enter = de standaardwaarde tussen [haakjes].
Geen kleur/animatie gewenst (bijv. met een screenreader)?  python menu.py --plain
"""

from __future__ import annotations

import argparse
import csv
import os
import shlex
import sys
from collections import Counter
from pathlib import Path

import ui
import collect
import dedup_frames
import split_dataset


# ----------------------------------------------------------------------------
# Vraag-hulpjes
# ----------------------------------------------------------------------------

def _prompt(text: str, default: str = "") -> str:
    hint = f" {ui.dim('[' + default + ']')}" if default else ""
    return input(f"{ui.bold(text)}{hint}: ")


def error(text: str) -> None:
    ui.out(f"  {ui.red(ui.sym('fail') + ' Ongeldig:')} {text}")


def ask(prompt: str, default: str | None = None, validate=None) -> str:
    """Vraag een waarde. default=None -> verplicht, default='' -> mag leeg."""
    while True:
        val = _prompt(prompt, default or "").strip().strip('"')
        if not val:
            if default is None:
                error("dit veld is verplicht.")
                continue
            val = default
        if validate and val:
            try:
                validate(val)
            except (ValueError, argparse.ArgumentTypeError) as e:
                error(str(e))
                continue
        return val


def ask_yes(prompt: str, default: bool = True) -> bool:
    hint = "J/n" if default else "j/N"
    while True:
        val = input(f"{ui.bold(prompt)} {ui.dim('(' + hint + ')')}: ").strip().lower()
        if not val:
            return default
        if val in ("j", "ja", "y", "yes"):
            return True
        if val in ("n", "nee", "no"):
            return False
        error("typ j (ja) of n (nee).")


def ask_choice(prompt: str, options: list[tuple[str, str]], default: str) -> str:
    ui.out(ui.bold(prompt))
    for i, (key, text) in enumerate(options, 1):
        mark = ui.dim("  (standaard)") if key == default else ""
        ui.out(f"  {ui.cyan(str(i) + ')')} {text}{mark}")
    while True:
        val = input(f"{ui.bold('Keuze')} {ui.dim('[Enter = standaard]')}: ").strip()
        if not val:
            return default
        if val.isdigit() and 1 <= int(val) <= len(options):
            return options[int(val) - 1][0]
        error(f"kies een nummer van 1 t/m {len(options)}.")


def ask_list(prompt: str) -> list[str]:
    """Meerdere waarden: één per regel, lege regel = klaar."""
    ui.out(f"{ui.bold(prompt)}  {ui.dim('(één per regel, lege regel = klaar)')}")
    items = []
    while True:
        val = input(f"  {ui.cyan(str(len(items) + 1) + '>')} ").strip().strip('"')
        if not val:
            if items:
                return items
            error("geef er minstens één.")
            continue
        items.append(val)


def positive(v: str) -> None:
    if float(v) <= 0:
        raise ValueError("moet een getal groter dan 0 zijn")


def positive_int(v: str) -> None:
    if not v.isdigit() or int(v) <= 0:
        raise ValueError("moet een heel getal groter dan 0 zijn")


def threshold(v: str) -> None:
    if not v.isdigit() or not 0 <= int(v) <= 64:
        raise ValueError("moet een heel getal van 0 t/m 64 zijn")


def existing_file(v: str) -> None:
    if not Path(v).is_file():
        raise ValueError(f"bestand '{v}' bestaat niet")


def existing_dir(v: str) -> None:
    if not Path(v).is_dir():
        raise ValueError(f"map '{v}' bestaat niet")


def ratio(v: str) -> None:
    if not 0 <= float(v) <= 1:
        raise ValueError("moet tussen 0 en 1 liggen")


# ----------------------------------------------------------------------------
# Uitvoeren
# ----------------------------------------------------------------------------

def cmdline(script: str, argv: list[str]) -> str:
    if os.name != "nt":
        return shlex.join(["python", script, *argv])

    def q(a: str) -> str:
        return f'"{a}"' if any(c in a for c in ' &|<>()^;') else a
    return f"python {script} " + " ".join(q(a) for a in argv)


def run(func, script: str, argv: list[str], confirm: bool = True) -> bool:
    ui.out(f"\n{ui.dim('Commando (kun je later ook zelf gebruiken):')}\n"
           f"  {ui.yellow(cmdline(script, argv))}\n")
    if confirm and not ask_yes("Starten?", True):
        ui.out(ui.dim("Niet gestart."))
        return False
    ui.out()
    try:
        func(argv)
    except SystemExit as e:          # de scripts eindigen met sys.exit()
        if isinstance(e.code, str):
            ui.out(ui.red(e.code))
        return e.code in (0, None)
    return True


def ask_frame_settings() -> list[str]:
    argv = ["--frames"]
    ffps = ask("Hoeveel frames per seconde? (leeg = zelfde als FPS)", "", validate=positive)
    if ffps:
        argv += ["--frame-fps", ffps]
    if ask_yes("Vergelijkbare frames wegfilteren (alleen unieke frames houden)?", True):
        argv += ["--dedup", "--dedup-threshold", ask_threshold()]
    return argv


def ask_threshold() -> str:
    ui.out(ui.dim("  Hoe streng filteren?  0 = alleen identieke frames weg,  "
                  "6 = licht,  10 = normaal,  14+ = alleen echt andere beelden"))
    return ask("Drempel", "10", validate=threshold)


def ask_output_settings(searching: bool) -> list[str]:
    ui.header("Uitvoerinstellingen  (Enter = standaard)")
    argv = []
    res = ask("Resolutie (bijv. 1920x1080, 1280x720, 640x640, 720p)", "1280x720",
              validate=collect.parse_resolution)
    fps = ask("FPS", "30", validate=positive)
    mode = ask_choice("Als de beeldverhouding niet past:",
                      [("pad", "zwarte balken toevoegen"),
                       ("crop", "randen bijsnijden"),
                       ("stretch", "uitrekken")], "pad")
    argv += ["-r", res, "--fps", fps, "--mode", mode]

    if ask_yes("Video's in korte clips knippen? (nee = volledige video's houden)", False):
        clip = ask("Clip-lengte in seconden", "10", validate=positive)
        argv += ["--clip-length", clip]

    max_dur = ask("Maximale videolengte in seconden (leeg = geen limiet)",
                  "600" if searching else "", validate=positive)
    if max_dur:
        argv += ["--max-duration", max_dur]
    min_dur = ask("Minimale videolengte in seconden (leeg = geen)", "", validate=positive)
    if min_dur:
        argv += ["--min-duration", min_dur]

    if ask_yes("Audio verwijderen? (niet nodig voor HAR)", True):
        argv.append("--no-audio")
    if ask_yes("Ook losse frames opslaan (bijv. om te labelen)?", False):
        argv += ask_frame_settings()

    out = ask("Uitvoermap", "data")
    argv += ["-o", out]
    if not ui.COLOR:
        argv.append("--plain")
    return argv


def preview_then_run(argv: list[str]) -> None:
    """Eerst dry-run tonen, daarna vragen of er echt gedownload moet worden."""
    if ask_yes("\nEerst een preview van de zoekresultaten tonen?", True):
        run(collect.main, "collect.py", argv + ["--dry-run"], confirm=False)
        if not ask_yes("\nNu echt downloaden?", True):
            ui.out(ui.dim("Niet gestart."))
            return
        run(collect.main, "collect.py", argv, confirm=False)
    else:
        run(collect.main, "collect.py", argv)


# ----------------------------------------------------------------------------
# Menu-opties
# ----------------------------------------------------------------------------

def menu_links() -> None:
    ui.header("Video's downloaden van link(s)")
    urls = ask_list("Plak de link(s)")
    label = ask("Label/actieklasse (leeg = geen, bijv. unscrewing)", "")
    argv = urls + (["--label", label] if label else []) + ask_output_settings(False)
    run(collect.main, "collect.py", argv)


def menu_links_file() -> None:
    ui.header("Links uit een bestand")
    path = ask("Bestand met links", "links.txt", validate=existing_file)
    label = ask("Label voor regels zonder eigen label (leeg = geen)", "")
    argv = ["-f", path] + (["--label", label] if label else []) + ask_output_settings(False)
    run(collect.main, "collect.py", argv)


def menu_search() -> None:
    ui.header("Zoeken op trefwoord")
    queries = ask_list("Zoekterm(en), bijv. 'laptop teardown remove battery'")
    label = ask("Label/actieklasse (leeg = afgeleid van de zoekterm)", "")
    n = ask("Hoeveel video's per zoekterm?", "10", validate=positive_int)
    argv = []
    for q in queries:
        argv += ["-s", q]
    argv += ["-n", n] + (["--label", label] if label else []) + ask_output_settings(True)
    preview_then_run(argv)


def menu_keywords() -> None:
    ui.header("Alle klassen uit keywords.txt")
    path = ask("Bestand met zoektermen", "keywords.txt", validate=existing_file)
    n = ask("Aantal per zoekterm als er in het bestand geen aantal staat", "10",
            validate=positive_int)
    argv = ["-k", path, "-n", n] + ask_output_settings(True)
    preview_then_run(argv)


def menu_dedup() -> None:
    ui.header("Frames ontdubbelen (alleen unieke frames houden)")
    ui.out(ui.dim("  Elk frame krijgt een 'vingerafdruk' van hoe het eruitziet. Frames die\n"
                  "  bijna hetzelfde zijn als een eerder frame worden weggefilterd. De unieke\n"
                  "  frames komen in frames_unique/, de originelen blijven staan."))
    data = ask("Map met de verzamelde data", "data", validate=existing_dir)
    argv = [data]
    if not (Path(data) / "frames").is_dir() or ask_yes(
            "Ook frames halen uit video's die nog geen frames hebben?", False):
        argv += ["--extract", ask("Hoeveel frames per seconde uit de video's?", "2",
                                  validate=positive)]
    argv += ["--threshold", ask_threshold()]
    scope = ask_choice("Waarmee vergelijken?",
                       [("all", "met alle frames (ook uit andere video's)"),
                        ("label", "alleen binnen hetzelfde label"),
                        ("video", "alleen binnen dezelfde video")], "all")
    argv += ["--scope", scope]
    if not ui.COLOR:
        argv.append("--plain")
    run(dedup_frames.main, "dedup_frames.py", argv)


def menu_split() -> None:
    ui.header("Dataset splitsen in train / val / test")
    data = ask("Map met de verzamelde data", "data", validate=existing_dir)
    train = ask("Deel train", "0.7", validate=ratio)
    val = ask("Deel val", "0.15", validate=ratio)
    test = ask("Deel test", "0.15", validate=ratio)
    seed = ask("Seed (zelfde seed = zelfde verdeling)", "42", validate=positive_int)
    argv = [data, "--train", train, "--val", val, "--test", test, "--seed", seed]
    if ask_yes("Ook kopiëren naar mappen dataset/<split>/<label>/?", False):
        argv.append("--copy")
    run(split_dataset.main, "split_dataset.py", argv)


def count_files(folder: Path) -> Counter:
    """Aantal afbeeldingen per label (eerste submap)."""
    c = Counter()
    if folder.is_dir():
        for p in folder.rglob("*"):
            if p.suffix.lower() in dedup_frames.IMAGE_EXT:
                rel = p.relative_to(folder)
                c[rel.parts[0] if len(rel.parts) >= 3 else "(geen)"] += 1
    return c


def menu_overview() -> None:
    ui.header("Overzicht")
    data = Path(ask("Map met de verzamelde data", "data"))
    manifest = data / "manifest.csv"
    if not manifest.exists():
        ui.status("warn", f"nog geen data in {data}")
        return
    with manifest.open(newline="", encoding="utf-8") as f:
        videos = Counter(r["label"] or "(geen)" for r in csv.DictReader(f))
    clips = Counter()
    if (data / "clips.csv").exists():
        with (data / "clips.csv").open(newline="", encoding="utf-8") as f:
            clips = Counter(r["label"] or "(geen)" for r in csv.DictReader(f))
    frames = count_files(data / "frames")
    unique = count_files(data / "frames_unique")

    cols = ["video's", "clips", "frames", "uniek"]
    ui.out("\n  " + ui.bold(f"{'label':<24}" + "".join(f"{c:>9}" for c in cols)))
    labels = sorted(set(videos) | set(frames))
    for label in labels:
        ui.out(f"  {label:<24}{videos[label]:>9}{clips[label]:>9}"
               f"{frames[label]:>9}{unique[label]:>9}")
    ui.out("  " + ui.bold(f"{'totaal':<24}{sum(videos.values()):>9}{sum(clips.values()):>9}"
                          f"{sum(frames.values()):>9}{sum(unique.values()):>9}"))


MENU = [
    ("Video's downloaden van link(s)", menu_links),
    ("Links uit een bestand (links.txt)", menu_links_file),
    ("Zoeken op trefwoord en N video's downloaden", menu_search),
    ("Alle klassen uit keywords.txt verzamelen", menu_keywords),
    ("Frames ontdubbelen (alleen unieke frames houden)", menu_dedup),
    ("Dataset splitsen in train/val/test", menu_split),
    ("Overzicht: wat heb ik al verzameld?", menu_overview),
]


def main() -> None:
    if "--plain" in sys.argv[1:]:
        ui.set_plain()
    ui.title("DUPLO Data-Collection")
    ui.out(ui.dim("  Tip: Enter kiest de standaardwaarde [tussen haakjes], "
                  "Ctrl+C breekt een taak af."))
    while True:
        ui.out(f"\n{ui.bold('Wat wil je doen?')}")
        for i, (text, _) in enumerate(MENU, 1):
            ui.out(f"  {ui.cyan(str(i) + ')')} {text}")
        ui.out(f"  {ui.cyan('0)')} Afsluiten")
        choice = input(f"{ui.bold('Keuze')}: ").strip()
        if choice in ("0", "q", "exit"):
            ui.out("Tot ziens!")
            return
        if not (choice.isdigit() and 1 <= int(choice) <= len(MENU)):
            error(f"kies een nummer van 0 t/m {len(MENU)}.")
            continue
        try:
            MENU[int(choice) - 1][1]()
        except KeyboardInterrupt:
            ui.out(f"\n  {ui.yellow('Afgebroken, terug naar het menu.')}")
        input(ui.dim("\nDruk op Enter om terug te gaan naar het menu..."))


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        ui.out("\nAfgesloten.")
        sys.exit(0)
