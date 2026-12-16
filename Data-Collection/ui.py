"""
Kleine console-UI: kleuren, statusregels, voortgangsbalken en een 'bezig'-spinner.

Toegankelijkheid:
  * Kleur is nooit de enige aanwijzing: elke status heeft ook een tekstlabel.
  * Kleuren/animaties gaan automatisch uit als de uitvoer geen console is
    (bijv. doorgestuurd naar een bestand).
  * Zet NO_COLOR=1 voor geen kleur, of gebruik set_plain() / --plain voor
    geen kleur én geen bewegende regels (prettiger voor screenreaders).
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time

try:  # nooit crashen op tekens die de console niet kan tonen
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass


def _enable_windows_vt() -> bool:
    """Zet ANSI-kleurcodes aan in de klassieke Windows-console."""
    if os.name != "nt":
        return True
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # VT processing
        return True
    except Exception:
        return False


if sys.stdout is None:   # pythonw (desktop-app): er is geen console
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

INTERACTIVE = sys.stdout.isatty()
COLOR = INTERACTIVE and "NO_COLOR" not in os.environ and _enable_windows_vt()
ANIMATE = INTERACTIVE and "NO_ANIMATION" not in os.environ
UNICODE = (sys.stdout.encoding or "").lower().replace("-", "") in ("utf8", "utf16", "utf32")


def set_plain() -> None:
    """Geen kleur en geen bewegende regels."""
    global COLOR, ANIMATE
    COLOR = False
    ANIMATE = False


# ----------------------------------------------------------------------------
# Koppeling met de desktop-app (gui.py)
# ----------------------------------------------------------------------------
# Is er een 'sink' ingesteld, dan gaan alle meldingen en voortgang als events
# naar die functie in plaats van naar de console.

_sink = None
CANCEL = threading.Event()


class Cancelled(KeyboardInterrupt):
    """Gebruiker heeft op Stoppen gedrukt (gedraagt zich als Ctrl+C)."""


def set_sink(fn) -> None:
    global _sink
    _sink = fn
    if fn:
        set_plain()


def check_cancel() -> None:
    if CANCEL.is_set():
        raise Cancelled()


def _strip(text) -> str:
    import re
    return re.sub(r"\x1b\[[0-9;]*m", "", str(text))


# ----------------------------------------------------------------------------
# Kleuren
# ----------------------------------------------------------------------------

def _style(code: str):
    def apply(text) -> str:
        return f"\033[{code}m{text}\033[0m" if COLOR else str(text)
    return apply


bold = _style("1")
dim = _style("2")
red = _style("91")
green = _style("92")
yellow = _style("93")
blue = _style("94")
magenta = _style("95")
cyan = _style("96")


def sym(name: str) -> str:
    fancy = {"ok": "✓", "fail": "✗", "warn": "!", "skip": "»", "filter": "-",
             "down": "↓", "conv": "»", "frames": "»", "search": "?", "info": "i",
             "full": "█", "empty": "░", "line": "─"}
    plain = {"ok": "+", "fail": "x", "warn": "!", "skip": ">", "filter": "-",
             "down": "v", "conv": ">", "frames": ">", "search": "?", "info": "i",
             "full": "#", "empty": ".", "line": "-"}
    return (fancy if UNICODE else plain)[name]


# ----------------------------------------------------------------------------
# Regels
# ----------------------------------------------------------------------------

def width() -> int:
    return max(40, min(shutil.get_terminal_size((100, 20)).columns, 120))


_line_active = False
_lock = threading.Lock()


def _write_transient(text: str, visible_len: int) -> None:
    """Overschrijf de huidige regel (alleen in een echte console)."""
    global _line_active
    w = width() - 1
    pad = " " * max(0, w - visible_len)
    with _lock:
        sys.stdout.write("\r" + text + pad)
        sys.stdout.flush()
        _line_active = True


def clear_line() -> None:
    global _line_active
    if _sink:
        return
    with _lock:
        if _line_active:
            sys.stdout.write("\r" + " " * (width() - 1) + "\r")
            sys.stdout.flush()
            _line_active = False


def out(text: str = "") -> None:
    if _sink:
        if str(text).strip():
            _sink({"type": "log", "text": _strip(text).strip("\n")})
        return
    clear_line()
    print(text, flush=True)


STATUS = {
    #  soort      label        kleur
    "ok":      ("OK",        green),
    "fail":    ("FOUT",      red),
    "warn":    ("LET OP",    yellow),
    "skip":    ("SKIP",      dim),
    "filter":  ("FILTER",    yellow),
    "down":    ("DOWNLOAD",  blue),
    "conv":    ("OMZETTEN",  magenta),
    "frames":  ("FRAMES",    magenta),
    "search":  ("ZOEKEN",    cyan),
    "info":    ("INFO",      cyan),
}


def status(kind: str, text: str) -> None:
    """Statusregel met symbool + tekstlabel (kleur is extra, niet nodig)."""
    label, color = STATUS[kind]
    if _sink:
        _sink({"type": "status", "kind": kind, "label": label, "text": _strip(text)})
        check_cancel()
        return
    symbol = sym(kind if kind in ("ok", "fail", "warn", "skip", "filter", "down",
                                  "conv", "frames", "search") else "info")
    out(f"  {color(f'{symbol} {label:<9}')} {text}")


def preview(mark: str, duration, title: str, key: str = "", reason: str = "", query: str = "") -> None:
    """Eén regel uit een preview: '+' = zou downloaden, 'x' = gefilterd."""
    if _sink:
        _sink({"type": "preview", "mark": mark, "duration": fmt_time(duration), "title": title,
               "key": key, "reason": reason, "query": query})
        return
    d = f"{fmt_time(duration):>7}"
    t = title[:70]
    if mark == "+":
        out(f"   {green('+')} {d}  {t}")
    elif mark == "x":
        out(f"   {yellow('x')} {d}  {dim(t)}   {yellow('[' + reason + ']')}")
    else:
        out(f"     {d}  {dim(t)}")


def header(text: str) -> None:
    if _sink:
        _sink({"type": "header", "text": _strip(text)})
        return
    line = sym("line") * max(0, width() - len(text) - 6)
    out(f"\n{bold(cyan(sym('line') * 2 + ' ' + text + ' '))}{dim(line)}")


def title(text: str) -> None:
    bar = "=" * min(width(), 60)
    out(f"\n{cyan(bar)}\n  {bold(text)}\n{cyan(bar)}")


# ----------------------------------------------------------------------------
# Formatteren
# ----------------------------------------------------------------------------

def fmt_time(sec) -> str:
    if sec is None:
        return "?:??"
    sec = int(max(0, sec))
    h, rest = divmod(sec, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fmt_bytes(n) -> str:
    if not n:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return "?"


# ----------------------------------------------------------------------------
# Voortgang
# ----------------------------------------------------------------------------

class Progress:
    """Voortgangsbalk op één regel. Zonder console: stil (alleen eindregel)."""

    BAR = 24
    SPIN = "|/-\\"

    def __init__(self, label: str, color=cyan):
        self.label = label
        self.color = color
        self.start = time.monotonic()
        self._last = 0.0
        self._tick = 0

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def update(self, done: float, total: float | None = None, extra: str = "",
               force: bool = False) -> None:
        check_cancel()
        now = time.monotonic()
        if _sink:
            if force or now - self._last >= 0.15:
                self._last = now
                frac = max(0.0, min(1.0, done / total)) if total else None
                _sink({"type": "progress", "label": self.label, "frac": frac,
                       "extra": _strip(extra), "elapsed": self.elapsed})
            return
        if not ANIMATE:
            return
        if not force and now - self._last < 0.1:
            return
        self._last = now
        self._tick += 1
        label = f"{self.label:<12}"
        if total:
            frac = max(0.0, min(1.0, done / total))
            n = int(frac * self.BAR)
            bar = sym("full") * n + sym("empty") * (self.BAR - n)
            core = f"[{bar}] {frac * 100:3.0f}%"
        else:  # totaal onbekend: spinner + verstreken tijd
            core = f"[{self.SPIN[self._tick % 4]}] bezig {fmt_time(self.elapsed)}"
        # extra tekst inkorten zodat de regel niet over de rand loopt
        room = width() - 4 - len(label) - len(core) - 3
        extra = extra[:max(0, room)]
        visible = 2 + len(label) + 1 + len(core) + 2 + len(extra)
        _write_transient(f"  {self.color(label)} {core}  {dim(extra)}", visible)

    def message(self, text: str) -> None:
        """Tijdelijke tekst op de voortgangsregel (bijv. 'samenvoegen...')."""
        if _sink:
            _sink({"type": "progress", "label": self.label, "frac": None,
                   "extra": text, "elapsed": self.elapsed})
        elif ANIMATE:
            label = f"{self.label:<12}"
            _write_transient(f"  {self.color(label)} {text}", 3 + len(label) + len(text))

    def finish(self) -> None:
        if _sink:
            _sink({"type": "progress_end"})
        clear_line()


class Spinner:
    """'Bezig'-indicator voor iets dat geen voortgang meldt.

        with Spinner("YouTube doorzoeken"):
            langzame_functie()
    """

    def __init__(self, text: str, color=cyan):
        self.text = text
        self.color = color
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        if _sink:
            check_cancel()
            _sink({"type": "progress", "label": self.text, "frac": None,
                   "extra": "bezig...", "elapsed": 0})
        elif ANIMATE:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        start = time.monotonic()
        i = 0
        while not self._stop.wait(0.12):
            frame = "|/-\\"[i % 4]
            i += 1
            text = f"{self.text}... {fmt_time(time.monotonic() - start)}"
            _write_transient(f"  {self.color(frame)} {text}", 4 + len(text))

    def __exit__(self, *exc) -> bool:
        self._stop.set()
        if self._thread:
            self._thread.join()
        if _sink:
            _sink({"type": "progress_end"})
        clear_line()
        return False
