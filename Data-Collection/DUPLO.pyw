"""
Dubbelklik dit bestand om DUPLO Data-Collection te starten.

Er verschijnt geen terminalvenster. De eerste keer (of na een update van
requirements.txt) wordt alles geïnstalleerd. Je ziet dan een klein venster
met de voortgang.
"""

import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
if sys.platform == "win32":
    PY = VENV / "Scripts" / "python.exe"
    PYW = VENV / "Scripts" / "pythonw.exe"    # zonder consolevenster
else:
    PY = PYW = VENV / "bin" / "python"
REQ = ROOT / "requirements.txt"
STAMP = VENV / ".requirements-ok"   # inhoud van requirements.txt na een geslaagde installatie
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def needs_setup() -> bool:
    if not PYW.exists():
        return True
    try:
        return STAMP.read_text(encoding="utf-8") != REQ.read_text(encoding="utf-8")
    except OSError:
        return True


def launch_app() -> None:
    subprocess.Popen([str(PYW), str(ROOT / "gui.py")], cwd=str(ROOT), creationflags=NO_WINDOW)


def run(cmd: list[str], log) -> None:
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
    lines = []
    for line in proc.stdout:
        line = line.strip()
        if line:
            lines.append(line)
            log(line)
    if proc.wait() != 0:
        raise RuntimeError("\n".join(lines[-8:]) or "onbekende fout")


def setup(status, log) -> None:
    if not PY.exists():
        status("Python-omgeving maken...")
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":        # venv maken met de console-versie
            python = python.with_name("python.exe")
        run([str(python), "-m", "venv", str(VENV)], log)
    status("Onderdelen installeren...\nDe eerste keer kan dit een paar minuten duren.")
    run([str(PY), "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off",
         "-r", str(REQ)], log)
    STAMP.write_text(REQ.read_text(encoding="utf-8"), encoding="utf-8")


def setup_window() -> None:
    import tkinter as tk
    from tkinter import messagebox, ttk

    root = tk.Tk()
    root.title("DUPLO Data-Collection")
    root.configure(bg="#FAF9F5")
    root.resizable(False, False)
    w, h = 440, 190
    root.geometry(f"{w}x{h}+{(root.winfo_screenwidth() - w) // 2}+{(root.winfo_screenheight() - h) // 3}")

    tk.Label(root, text="DUPLO Data-Collection", font=("Georgia", 15), bg="#FAF9F5",
             fg="#1F1E1D").pack(pady=(22, 6))
    status = tk.Label(root, text="Even voorbereiden...", font=("Segoe UI", 10), bg="#FAF9F5",
                      fg="#1F1E1D", justify="center")
    status.pack()
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("A.Horizontal.TProgressbar", background="#C2603E", troughcolor="#EAE6DB",
                    bordercolor="#EAE6DB", lightcolor="#C2603E", darkcolor="#C2603E")
    bar = ttk.Progressbar(root, mode="indeterminate", length=340, style="A.Horizontal.TProgressbar")
    bar.pack(pady=12)
    bar.start(12)
    detail = tk.Label(root, text="", font=("Segoe UI", 8), bg="#FAF9F5", fg="#96938A")
    detail.pack()

    q: queue.Queue = queue.Queue()

    def work():
        try:
            setup(lambda t: q.put(("status", t)), lambda t: q.put(("log", t)))
            q.put(("done", None))
        except Exception as e:
            q.put(("error", str(e)))

    def pump():
        try:
            while True:
                kind, val = q.get_nowait()
                if kind == "status":
                    status.config(text=val)
                elif kind == "log":
                    detail.config(text=val[:70])
                elif kind == "done":
                    launch_app()
                    root.destroy()
                    return
                elif kind == "error":
                    bar.stop()
                    messagebox.showerror("Installatie mislukt",
                                         "Er ging iets mis bij het installeren.\n\n" + val[-600:])
                    root.destroy()
                    return
        except queue.Empty:
            pass
        root.after(100, pump)

    threading.Thread(target=work, daemon=True).start()
    root.after(100, pump)
    root.mainloop()


if __name__ == "__main__":
    if needs_setup():
        setup_window()
    else:
        launch_app()
