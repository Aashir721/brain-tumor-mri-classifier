"""
Brain Tumor MRI Classifier: one-click launcher.

Double-click this file, or run:  python run.py

It opens a small window that:
  1. creates the virtual environment (.venv) if it is missing or broken,
  2. installs requirements.txt if any library is missing,
  3. starts the web app (main.py) and opens it in your browser.
Press "Stop" or close the window to shut the app down.

Uses only the Python standard library, so it runs before anything is installed.
"""
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
import tkinter as tk

HERE     = os.path.dirname(os.path.abspath(__file__))
VENV_DIR = os.path.join(HERE, ".venv")
VENV_PY  = os.path.join(VENV_DIR, "Scripts", "python.exe") if os.name == "nt" \
           else os.path.join(VENV_DIR, "bin", "python")
MAIN_PY  = os.path.join(HERE, "main.py")
REQS     = os.path.join(HERE, "requirements.txt")
MODEL    = os.path.join(HERE, "models", "brain_tumor_model.h5")

HOST, PORT = "127.0.0.1", 5000
URL        = f"http://{HOST}:{PORT}"
MODULES    = ["tensorflow", "keras", "numpy", "PIL", "matplotlib", "flask", "werkzeug", "h5py"]
NO_WINDOW  = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Colours match the web app
BG, CARD, BORDER = "#0f0f23", "#1a1a2e", "#2d2d50"
TXT, TXT2        = "#e2e8f0", "#94a3b8"
ACCENT, OK, ERR, WARN = "#6366f1", "#10b981", "#ef4444", "#f59e0b"

STEPS = [
    ("env",    "Python environment", "Creates .venv if needed"),
    ("libs",   "Libraries",          "TensorFlow, Keras, Flask ..."),
    ("model",  "AI model",           "Loads the ResNet50V2 model"),
    ("server", "Web app",            URL),
]
ICONS = {"wait": ("○", TXT2), "busy": ("●", WARN), "ok": ("✔", OK), "fail": ("✖", ERR)}


# ─────────────────────────────────────────────────────────────────
#  Background work (never touches Tk directly: it posts to a queue)
# ─────────────────────────────────────────────────────────────────
class Worker:
    def __init__(self, post):
        self.post = post          # post(kind, *args) -> handled on the Tk thread
        self.server = None
        self.stopping = False

    def log(self, text):
        self.post("log", text)

    def step(self, key, state):
        self.post("step", key, state)

    def run_logged(self, cmd):
        """Run a command, stream its output to the log, return its exit code."""
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace",
                                creationflags=NO_WINDOW)
        for line in proc.stdout:
            self.log(line.rstrip())
        return proc.wait()

    def venv_ok(self):
        if not os.path.exists(VENV_PY):
            return False
        try:
            return subprocess.run([VENV_PY, "-c", "import sys"], capture_output=True,
                                  creationflags=NO_WINDOW, timeout=30).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def missing_modules(self):
        code = ("import importlib.util, sys; "
                "print(','.join(m for m in sys.argv[1:] if importlib.util.find_spec(m) is None))")
        out = subprocess.run([VENV_PY, "-c", code, *MODULES], capture_output=True, text=True,
                             creationflags=NO_WINDOW, timeout=60).stdout.strip()
        return [m for m in out.split(",") if m]

    @staticmethod
    def port_in_use():
        with socket.socket() as s:
            s.settimeout(1)
            return s.connect_ex((HOST, PORT)) == 0

    @staticmethod
    def is_our_app():
        try:
            with urllib.request.urlopen(URL, timeout=3) as r:
                return "Brain Tumor Classification" in r.read().decode("utf-8", "replace")
        except OSError:
            return False

    def fail(self, key, message):
        self.step(key, "fail")
        self.post("failed", message)

    # The whole start-up sequence
    def start(self):
        self.stopping = False
        try:
            # 1. Virtual environment
            self.step("env", "busy")
            if not self.venv_ok():
                if os.path.isdir(VENV_DIR):
                    self.log("The existing .venv does not work on this computer, rebuilding it ...")
                    shutil.rmtree(VENV_DIR, ignore_errors=True)
                base_py = getattr(sys, "_base_executable", sys.executable)
                self.log(f"Creating virtual environment with {base_py} ...")
                if self.run_logged([base_py, "-m", "venv", VENV_DIR]) != 0 or not self.venv_ok():
                    return self.fail("env", "Could not create the virtual environment. See details.")
            self.step("env", "ok")

            # 2. Libraries
            self.step("libs", "busy")
            missing = self.missing_modules()
            if missing:
                self.post("status", "Installing libraries. The first time this downloads about "
                                    "400 MB and can take a while ...", WARN)
                self.log(f"Missing: {', '.join(missing)}. Installing requirements.txt ...")
                self.run_logged([VENV_PY, "-m", "pip", "install", "--upgrade", "pip", "-q"])
                code = self.run_logged([VENV_PY, "-m", "pip", "install", "--progress-bar", "off",
                                        "--timeout", "60", "--retries", "10", "-r", REQS])
                missing = self.missing_modules()
                if code != 0 or missing:
                    return self.fail("libs", "Installing libraries failed. Check your internet "
                                             "connection and press Start again.")
            self.step("libs", "ok")

            # 3. Model file + port
            if not os.path.exists(MODEL):
                return self.fail("model", f"Model file not found:\n{MODEL}")
            if self.port_in_use():
                if self.is_our_app():
                    self.log("The app is already running, opening it.")
                    self.step("model", "ok")
                    self.step("server", "ok")
                    self.post("ready", False)
                    return
                return self.fail("server", f"Port {PORT} is used by another program. "
                                           "Close it and press Start again.")

            # 4. Start the web app and watch its output
            if self.stopping:      # user pressed Stop during set-up
                return
            self.step("model", "busy")
            self.post("status", "Loading the AI model (10–30 seconds) ...", WARN)
            env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8")
            proc = subprocess.Popen([VENV_PY, "-u", MAIN_PY], cwd=HERE, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace",
                                    creationflags=NO_WINDOW)
            self.server = proc
            for line in proc.stdout:
                line = line.rstrip()
                self.log(line)
                if "[OK] Loaded" in line:
                    self.step("model", "ok")
                    self.step("server", "busy")
                elif "Model load failed" in line:
                    self.step("model", "fail")
                elif "Running on" in line:
                    self.step("server", "ok")
                    self.post("ready", True)
            code = proc.wait()
            if self.server is proc:     # stop() clears self.server, so this was not a Stop
                self.fail("server", f"The web app stopped unexpectedly (exit code {code}). "
                                    "See details.")
        except Exception as e:  # anything unexpected is shown, never swallowed
            self.post("failed", f"Unexpected error: {e}")

    def stop(self):
        self.stopping = True
        proc, self.server = self.server, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


# ─────────────────────────────────────────────────────────────────
#  Window
# ─────────────────────────────────────────────────────────────────
class Launcher:
    def __init__(self, root):
        self.root = root
        self.q = queue.Queue()
        self.worker = Worker(lambda *a: self.q.put(a))
        self.thread = None
        self.running = False
        self.model_started = None   # time the model step began, for the live counter

        root.title("Brain Tumor MRI Classifier")
        root.configure(bg=BG)
        root.geometry("560x600")
        root.minsize(480, 520)
        root.protocol("WM_DELETE_WINDOW", self.on_close)

        wrap = tk.Frame(root, bg=BG, padx=22, pady=18)
        wrap.pack(fill="both", expand=True)

        tk.Label(wrap, text="🧠", font=("Segoe UI Emoji", 30), bg=BG, fg=ACCENT).pack()
        tk.Label(wrap, text="Brain Tumor MRI Classifier", font=("Segoe UI", 18, "bold"),
                 bg=BG, fg=TXT).pack()
        tk.Label(wrap, text="Glioma · Meningioma · No Tumor · Pituitary",
                 font=("Segoe UI", 10), bg=BG, fg=TXT2).pack(pady=(2, 14))

        # Steps card
        card = tk.Frame(wrap, bg=CARD, highlightbackground=BORDER, highlightthickness=1,
                        padx=16, pady=10)
        card.pack(fill="x")
        self.icons = {}
        for key, title, sub in STEPS:
            row = tk.Frame(card, bg=CARD)
            row.pack(fill="x", pady=5)
            icon = tk.Label(row, font=("Segoe UI Symbol", 14), width=2, bg=CARD)
            icon.pack(side="left")
            text = tk.Frame(row, bg=CARD)
            text.pack(side="left", padx=(8, 0))
            tk.Label(text, text=title, font=("Segoe UI", 11, "bold"), bg=CARD, fg=TXT,
                     anchor="w").pack(anchor="w")
            tk.Label(text, text=sub, font=("Segoe UI", 9), bg=CARD, fg=TXT2,
                     anchor="w").pack(anchor="w")
            self.icons[key] = icon
        self.reset_steps()

        # Status line
        self.status = tk.Label(wrap, text="Press Start to launch the app.", font=("Segoe UI", 10),
                               bg=BG, fg=TXT2, wraplength=500, justify="center")
        self.status.pack(pady=14)

        # Buttons
        btns = tk.Frame(wrap, bg=BG)
        btns.pack()
        self.start_btn = self.button(btns, "▶  Start", OK, self.on_start)
        self.open_btn  = self.button(btns, "🌐  Open in Browser", ACCENT, self.open_browser)
        self.stop_btn  = self.button(btns, "■  Stop", ERR, self.on_stop)
        self.set_buttons(start=True, open_=False, stop=False)

        # Details (log), hidden until asked for
        self.details_btn = tk.Label(wrap, text="Show details ▾", font=("Segoe UI", 9, "underline"),
                                    bg=BG, fg=TXT2, cursor="hand2")
        self.details_btn.pack(pady=(14, 4))
        self.details_btn.bind("<Button-1>", lambda e: self.toggle_details())
        self.log_frame = tk.Frame(wrap, bg=BG)
        self.log = tk.Text(self.log_frame, height=10, bg="#0b0b1a", fg=TXT2, insertbackground=TXT,
                           relief="flat", font=("Consolas", 9), wrap="word", state="disabled")
        sb = tk.Scrollbar(self.log_frame, command=self.log.yview)
        self.log.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log.pack(side="left", fill="both", expand=True)

        tk.Label(wrap, text="Research & educational use only. Not for clinical diagnosis.",
                 font=("Segoe UI", 8), bg=BG, fg=TXT2).pack(side="bottom", pady=(8, 0))

        self.root.after(100, self.poll)

    # UI helpers
    def button(self, parent, text, color, cmd):
        b = tk.Button(parent, text=text, command=cmd, bg=color, fg="white", activebackground=color,
                      activeforeground="white", disabledforeground="#c7c7d1", relief="flat",
                      font=("Segoe UI", 10, "bold"), padx=14, pady=7, cursor="hand2", bd=0)
        b.pack(side="left", padx=5)
        b.color = color
        return b

    def set_buttons(self, start, open_, stop):
        for b, on in ((self.start_btn, start), (self.open_btn, open_), (self.stop_btn, stop)):
            b.configure(state="normal" if on else "disabled",
                        bg=b.color if on else BORDER, cursor="hand2" if on else "arrow")

    def reset_steps(self):
        for key in self.icons:
            self.set_step(key, "wait")

    def set_step(self, key, state):
        sym, col = ICONS[state]
        self.icons[key].configure(text=sym, fg=col)
        if key == "model":
            self.model_started = time.time() if state == "busy" else None

    def set_status(self, text, color=TXT2):
        self.status.configure(text=text, fg=color)

    def append_log(self, text):
        self.log.configure(state="normal")
        self.log.insert("end", text + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def toggle_details(self):
        if self.log_frame.winfo_ismapped():
            self.log_frame.pack_forget()
            self.details_btn.configure(text="Show details ▾")
        else:
            self.log_frame.pack(fill="both", expand=True)
            self.details_btn.configure(text="Hide details ▴")
            self.root.update_idletasks()
            # make room for the log, without growing past the bottom of the screen
            w, h = self.root.winfo_width(), self.root.winfo_height()
            target = min(780, self.root.winfo_screenheight() - self.root.winfo_rooty() - 60)
            if h < target:
                self.root.geometry(f"{w}x{target}")

    # Messages from the worker thread
    def poll(self):
        try:
            while True:
                kind, *args = self.q.get_nowait()
                if kind == "log":
                    self.append_log(args[0])
                elif kind == "step":
                    self.set_step(*args)
                elif kind == "status":
                    self.set_status(*args)
                elif kind == "ready":
                    self.set_status(f"✔ The app is running at {URL}", OK)
                    self.set_buttons(start=False, open_=True, stop=bool(args[0]))
                    self.open_browser()
                elif kind == "failed":
                    self.running = False
                    self.set_status("✖ " + args[0], ERR)
                    self.set_buttons(start=True, open_=False, stop=False)
                    if not self.log_frame.winfo_ismapped():
                        self.toggle_details()
        except queue.Empty:
            pass
        if self.model_started is not None:
            secs = int(time.time() - self.model_started)
            self.set_status(f"Loading TensorFlow and the AI model ... {secs} s\n"
                            "(usually 10–30 s; the first run after a reboot can take a minute)",
                            WARN)
        self.root.after(100, self.poll)

    # Button actions
    def on_start(self):
        if self.running:
            return
        self.running = True
        self.reset_steps()
        self.set_status("Starting ...", WARN)
        self.set_buttons(start=False, open_=False, stop=True)
        self.thread = threading.Thread(target=self.worker.start, daemon=True)
        self.thread.start()

    def on_stop(self):
        self.worker.stop()
        self.running = False
        self.reset_steps()
        self.set_status("Stopped. Press Start to launch the app again.")
        self.set_buttons(start=True, open_=False, stop=False)

    def open_browser(self):
        webbrowser.open(URL)

    def on_close(self):
        self.worker.stop()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    Launcher(root)
    root.mainloop()
