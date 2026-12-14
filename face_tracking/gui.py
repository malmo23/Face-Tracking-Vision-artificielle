"""Interface graphique Tkinter : démonstration cliquable du projet.

L'interface lance la même chaîne de traitement que la ligne de commande, mais
dans un fil d'exécution séparé pour ne pas figer la fenêtre. Les images
arrivent dans une file (`queue.Queue`) et sont converties en PPM avant d'être
affichées : Tkinter décode ce format nativement, sans Pillow et sans le coût
d'une compression PNG.
"""
from __future__ import annotations

import queue
import sys
import threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2

from . import __version__
from .config import ASSETS_DIR, OUTPUT_DIR, AppConfig, DisplayConfig, DetectorConfig, TrackerConfig
from .detectors import available_detectors, create_detector
from .fileio import VideoSink, write_image
from .pipeline import FrameProcessor
from .video import VideoSource

BG = "#12161b"
PANEL = "#1a1f26"
FIELD = "#232a33"
FG = "#e7ecf3"
MUTED = "#93a0b1"
ACCENT = "#f0b429"
ERROR = "#f87171"


def _platform_fonts() -> tuple[str, str]:
    """Polices disponibles sur le système (Tk applique un repli si absentes)."""
    if sys.platform.startswith("win"):
        return "Segoe UI", "Consolas"
    if sys.platform == "darwin":
        return "Helvetica Neue", "Menlo"
    return "DejaVu Sans", "DejaVu Sans Mono"


UI_FONT, MONO_FONT = _platform_fonts()


class FaceTrackingApp(tk.Tk):
    """Fenêtre principale."""

    def __init__(self, initial_source: str = "0", auto_start: bool = False) -> None:
        super().__init__()
        self.title(f"Détection et suivi de visages — projet vision artificielle (v{__version__})")
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        width = min(1280, max(860, screen_width - 100))
        height = min(760, max(560, screen_height - 120))
        self.minsize(min(1000, width), min(620, height))
        self.configure(bg=BG)
        self._center_on_screen(width, height)

        self.source_value = tk.StringVar(value=str(initial_source))
        self.detector_choice = tk.StringVar(value="yunet")
        self.scale_value = tk.DoubleVar(value=1.0)
        self.score_value = tk.DoubleVar(value=0.6)
        self.neighbors_value = tk.DoubleVar(value=5)
        self.memory_value = tk.DoubleVar(value=20)
        self.show_trails = tk.BooleanVar(value=True)
        self.show_landmarks = tk.BooleanVar(value=False)
        self.mirror = tk.BooleanVar(value=False)
        self.record_video = tk.BooleanVar(value=False)
        self.full_resolution = tk.BooleanVar(value=False)

        self.status_text = tk.StringVar(value="Prêt. Choisissez une source puis cliquez sur Démarrer.")
        self.counter_text = tk.StringVar(value="Visages : 0    Identifiants : 0    FPS : 0.0    Images : 0")

        self._stop_event = threading.Event()
        self._frame_queue: queue.Queue = queue.Queue(maxsize=2)
        self._message_queue: queue.Queue = queue.Queue()
        self._worker: threading.Thread | None = None
        self._photo: tk.PhotoImage | None = None
        self._last_frame = None
        # Dimensions de l'aperçu, mises à jour par le fil principal uniquement :
        # le fil de capture ne doit jamais appeler Tkinter (non thread-safe).
        self._preview_size = (720, 405)

        self._build_styles()
        self._build_layout()
        self._update_detector_availability()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.report_callback_exception = self._on_tk_error
        self.after(30, self._poll)
        if auto_start:
            self.after(400, self.start)

    # -- construction de l'interface -----------------------------------------
    def _center_on_screen(self, width: int, height: int) -> None:
        """Place la fenêtre au centre de l'écran, sans dépasser de la barre des tâches."""
        self.update_idletasks()
        screen_w = self.winfo_screenwidth()
        screen_h = self.winfo_screenheight()
        width = max(860, min(width, screen_w - 60))
        height = max(540, min(height, screen_h - 90))
        x = max(0, (screen_w - width) // 2)
        y = max(0, (screen_h - height) // 2 - 20)
        self.geometry(f"{width}x{height}+{x}+{y}")

    def _build_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", background=BG, foreground=FG, fieldbackground=FIELD,
                        bordercolor=FIELD, lightcolor=BG, darkcolor=BG)
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=FG)
        style.configure("Panel.TLabel", background=PANEL, foreground=FG)
        style.configure("Title.TLabel", background=BG, foreground=FG, font=(UI_FONT, 15, "bold"))
        style.configure("Sub.TLabel", background=BG, foreground=MUTED, font=(UI_FONT, 9))
        style.configure("Section.TLabel", background=PANEL, foreground=ACCENT,
                        font=(UI_FONT, 10, "bold"))
        style.configure("Value.TLabel", background=PANEL, foreground=MUTED, font=(MONO_FONT, 9))
        style.configure("Counter.TLabel", background=BG, foreground=FG, font=(MONO_FONT, 11))
        style.configure("Status.TLabel", background=BG, foreground=MUTED, font=(UI_FONT, 9))
        style.configure("Error.Status.TLabel", background=BG, foreground=ERROR, font=(UI_FONT, 9))
        style.configure("TButton", background=FIELD, foreground=FG, padding=(10, 6),
                        borderwidth=0, focusthickness=0)
        style.map("TButton", background=[("active", "#2c3542"), ("disabled", "#1b2027")],
                  foreground=[("disabled", "#5b6675")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#16202b",
                        font=(UI_FONT, 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#ffc94d"), ("disabled", "#5d5026")])
        style.configure("Stop.TButton", background="#3a2626", foreground=ERROR)
        style.map("Stop.TButton", background=[("active", "#4d2f2f")])
        style.configure("TCheckbutton", background=PANEL, foreground=FG)
        style.map("TCheckbutton", background=[("active", PANEL)], foreground=[("disabled", MUTED)])
        style.configure("TCombobox", foreground=FG, fieldbackground=FIELD, background=FIELD,
                        arrowcolor=FG)
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", FIELD), ("disabled", FIELD)],
            foreground=[("readonly", FG), ("disabled", MUTED)],
            background=[("readonly", FIELD), ("active", "#2c3542")],
            selectbackground=[("readonly", FIELD)],
            selectforeground=[("readonly", FG)],
        )
        self.option_add("*TCombobox*Listbox.background", FIELD)
        self.option_add("*TCombobox*Listbox.foreground", FG)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.option_add("*TCombobox*Listbox.selectForeground", "#16202b")
        style.configure("TScale", background=PANEL, troughcolor=FIELD)
        style.configure("TSeparator", background="#2a323c")

    def _build_layout(self) -> None:
        header = ttk.Frame(self, padding=(18, 12, 18, 4))
        header.pack(fill="x")
        ttk.Label(header, text="Détection et suivi de visages", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="OpenCV · YuNet / Haar Cascade · suivi par IoU et prédiction de mouvement",
            style="Sub.TLabel",
        ).pack(anchor="w")

        body = ttk.Frame(self, padding=(16, 4, 16, 4))
        body.pack(fill="both", expand=True)

        # Zone vidéo
        video_frame = tk.Frame(body, bg="#0a0d11", highlightthickness=0)
        video_frame.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(video_frame, bg="#0a0d11", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self._image_item = self.canvas.create_image(0, 0, anchor="center")
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.placeholder = self.canvas.create_text(
            0, 0, text="Aucune source active\n\nChoisissez un fichier ou une webcam, puis Démarrer",
            fill="#4d5866", font=(UI_FONT, 12), justify="center",
        )

        ttk.Frame(body, width=14).pack(side="left")

        # Panneau de commandes
        panel = ttk.Frame(body, style="Panel.TFrame", padding=12)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        panel.configure(width=352)

        ttk.Label(panel, text="SOURCE", style="Section.TLabel").pack(anchor="w")
        source_row = ttk.Frame(panel, style="Panel.TFrame")
        source_row.pack(fill="x", pady=(3, 1))
        self.source_box = ttk.Combobox(
            source_row, textvariable=self.source_value, values=["0", "1", "2"],
            width=18, font=(MONO_FONT, 10),
        )
        self.source_box.pack(side="left", fill="x", expand=True)
        ttk.Button(source_row, text="…", width=3, command=self._choose_file).pack(side="left", padx=(6, 0))
        ttk.Button(source_row, text="Démo", width=5, command=self._use_demo).pack(side="left", padx=(4, 0))
        ttk.Label(panel, text="0 = webcam par défaut, ou un fichier vidéo / image. « Démo » charge la séquence fournie.",
                  style="Value.TLabel", wraplength=320).pack(anchor="w")

        ttk.Separator(panel).pack(fill="x", pady=6)
        ttk.Label(panel, text="DÉTECTEUR", style="Section.TLabel").pack(anchor="w")
        self.detector_box = ttk.Combobox(
            panel, textvariable=self.detector_choice, state="readonly",
            values=["yunet", "haar"], font=(MONO_FONT, 10),
        )
        self.detector_box.pack(fill="x", pady=(3, 1))
        self.detector_box.bind("<<ComboboxSelected>>", lambda _e: self._update_detector_availability())
        self.detector_hint = ttk.Label(panel, text="", style="Value.TLabel", wraplength=320)
        self.detector_hint.pack(anchor="w")

        ttk.Separator(panel).pack(fill="x", pady=6)
        ttk.Label(panel, text="RÉGLAGES", style="Section.TLabel").pack(anchor="w")
        self.scale_label = self._add_slider(panel, "Échelle de détection (0.4 – 1.0)", self.scale_value, 0.4, 1.0)
        self.score_label = self._add_slider(panel, "Confiance minimale (YuNet)", self.score_value, 0.3, 0.9)
        self.neighbors_label = self._add_slider(panel, "Voisins minimum (Haar)", self.neighbors_value, 3, 12,
                                                integer=True)
        self.memory_label = self._add_slider(panel, "Mémoire d'une piste (images)", self.memory_value, 5, 40,
                                             integer=True)
        ttk.Label(panel, text="Réduction auto à 1280 px ; réglages appliqués au prochain démarrage.",
                  style="Value.TLabel", wraplength=320).pack(anchor="w", pady=(2, 0))

        ttk.Separator(panel).pack(fill="x", pady=6)
        ttk.Label(panel, text="AFFICHAGE", style="Section.TLabel").pack(anchor="w")
        options = ttk.Frame(panel, style="Panel.TFrame")
        options.pack(fill="x")
        for index, (text, variable) in enumerate((
            ("Traînées", self.show_trails),
            ("Points du visage", self.show_landmarks),
            ("Miroir", self.mirror),
            ("Enregistrer", self.record_video),
            ("Pleine résolution", self.full_resolution),
        )):
            row, column = divmod(index, 2)
            ttk.Checkbutton(options, text=text, variable=variable).grid(
                row=row, column=column, sticky="w", padx=(0, 10), pady=1)

        ttk.Separator(panel).pack(fill="x", pady=6)
        buttons = ttk.Frame(panel, style="Panel.TFrame")
        buttons.pack(fill="x")
        self.start_button = ttk.Button(buttons, text="▶  Démarrer", style="Accent.TButton",
                                       command=self.start)
        self.start_button.pack(side="left", fill="x", expand=True)
        self.stop_button = ttk.Button(buttons, text="■  Arrêter", style="Stop.TButton",
                                      command=self.stop, state="disabled")
        self.stop_button.pack(side="left", fill="x", expand=True, padx=(6, 0))
        ttk.Button(panel, text="Capture PNG", command=self.save_snapshot).pack(fill="x", pady=(5, 0))

        ttk.Label(panel, text="JOURNAL", style="Section.TLabel").pack(anchor="w", pady=(8, 2))
        self.log = tk.Text(panel, height=4, bg=FIELD, fg=MUTED, insertbackground=FG,
                           relief="flat", font=(MONO_FONT, 8), wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True)

        # Barre d'état
        footer = ttk.Frame(self, padding=(16, 2, 16, 8))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.counter_text, style="Counter.TLabel").pack(anchor="w")
        self.status_label = ttk.Label(footer, textvariable=self.status_text, style="Status.TLabel")
        self.status_label.pack(anchor="w")

    def _add_slider(self, parent: ttk.Frame, text: str, variable: tk.Variable,
                    minimum: float, maximum: float, integer: bool = False) -> ttk.Label:
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=(4, 0))
        ttk.Label(row, text=text, style="Panel.TLabel").pack(side="left")

        value_label = ttk.Label(row, text="", style="Value.TLabel")
        value_label.pack(side="right")

        def on_change(_value: str) -> None:
            value = float(variable.get())
            value_label.configure(text=str(int(round(value))) if integer else f"{value:.2f}")

        scale = ttk.Scale(row, from_=minimum, to=maximum, orient="horizontal", variable=variable,
                          command=on_change)
        scale.pack(fill="x", pady=(0, 0))
        on_change("")
        return value_label

    # -- démarrage / arrêt ----------------------------------------------------
    def _collect_config(self) -> AppConfig:
        kind = self.detector_choice.get() or "yunet"
        return AppConfig(
            detector=DetectorConfig(
                kind=kind,
                scale=round(float(self.scale_value.get()), 2),
                max_side=0 if self.full_resolution.get() else 1280,
                score_threshold=round(float(self.score_value.get()), 2),
                haar_min_neighbors=int(self.neighbors_value.get()),
            ),
            tracker=TrackerConfig(max_missed=int(self.memory_value.get())),
            display=DisplayConfig(
                show_trails=bool(self.show_trails.get()),
                show_landmarks=bool(self.show_landmarks.get()),
                mirror=bool(self.mirror.get()),
            ),
        )

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        source = self.source_value.get().strip()
        if not source:
            messagebox.showwarning("Source manquante", "Indiquez un index de webcam ou un fichier.")
            return

        self._stop_event.clear()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self._set_status("Démarrage…")
        self.counter_text.set("Visages : 0    Identifiants : 0    FPS : 0.0    Images : 0")
        config = self._collect_config()
        self.show_placeholder(False)
        record = bool(self.record_video.get())
        self._worker = threading.Thread(target=self._run, args=(source, config, record), daemon=True)
        self._worker.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._set_status("Arrêt demandé…")

    def _run(self, source_value: str, config: AppConfig, record: bool) -> None:
        """Boucle de capture exécutée dans un fil séparé.

        Ce fil ne touche jamais aux variables Tkinter : les réglages lui sont
        transmis en paramètres et les images passent par une file.
        """
        source = None
        sink = None
        frames = 0
        try:
            source = VideoSource(source_value)
            self._message_queue.put(("log", f"Source ouverte : {source.label} ({source.width}x{source.height})"))
            detector = create_detector(config.detector.kind, config.detector)
            self._message_queue.put(("log", f"Détecteur : {detector.name}"))
            processor = FrameProcessor(config, detector=detector)

            if record and not source.is_image:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                path = OUTPUT_DIR / f"gui_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                sink = VideoSink(path, source.fps, (source.width, source.height))
                if sink.opened:
                    self._message_queue.put(("log", f"Enregistrement vers {path}"))
                else:
                    self._message_queue.put(("log", f"Enregistrement impossible : {path}"))
                    sink = None
            elif record and source.is_image:
                self._message_queue.put(
                    ("log", "Une image fixe ne peut pas être enregistrée en vidéo ; utilisez Capture PNG.")
                )

            while not self._stop_event.is_set():
                ok, frame = source.read()
                if not ok or frame is None:
                    break
                frames += 1
                result = processor.process(frame, frames)
                self._last_frame = result.frame.copy()
                if frames == 1:
                    self._message_queue.put(("running", source.label))
                if sink is not None:
                    sink.write(result.frame)

                preview = self._fit(result.frame)
                # PPM : aucune compression à calculer, Tkinter le décode nativement.
                # (Le PNG coûtait plusieurs millisecondes par image pour rien.)
                ok_encoded, buffer = cv2.imencode(".ppm", preview)
                if ok_encoded:
                    try:
                        if self._frame_queue.full():
                            self._frame_queue.get_nowait()
                        self._frame_queue.put_nowait((buffer.tobytes(), len(result.tracks),
                                                      processor.tracker.created, result.fps, frames))
                    except queue.Full:
                        pass
                if source.is_image:
                    # Une image fixe n'est traitée qu'une fois : on garde le résultat.
                    break

            if not source.is_image and not self._stop_event.is_set():
                self._message_queue.put(("log", "Fin de la vidéo."))
            self._message_queue.put(("stopped", None))
        except Exception as error:  # noqa: BLE001 - on remonte le message à l'utilisateur
            self._message_queue.put(("error", f"{error}"))
        finally:
            if sink is not None:
                sink.release()
                if sink.saved:
                    self._message_queue.put(("log", f"Vidéo enregistrée : {sink.path}"))
                else:
                    self._message_queue.put(("log", "Échec de l'enregistrement vidéo."))
            if source is not None:
                source.release()

    def _fit(self, frame):
        """Réduit l'image pour l'aperçu afin de garder l'interface fluide."""
        canvas_width, canvas_height = self._preview_size
        canvas_width = max(canvas_width, 320)
        canvas_height = max(canvas_height, 240)
        height, width = frame.shape[:2]
        ratio = min(canvas_width / width, canvas_height / height, 1.0)
        if ratio >= 1.0:
            return frame
        return cv2.resize(frame, (int(width * ratio), int(height * ratio)),
                          interpolation=cv2.INTER_AREA)

    # -- boucle d'affichage ---------------------------------------------------
    def _poll(self) -> None:
        try:
            while True:
                payload = self._frame_queue.get_nowait()
                self._render(payload)
        except queue.Empty:
            pass

        try:
            while True:
                kind, message = self._message_queue.get_nowait()
                if kind == "log":
                    self._log(str(message))
                elif kind == "running":
                    self._set_status(f"En cours — {message}")
                elif kind == "error":
                    self._log(f"ERREUR : {message}")
                    self._set_status(f"Erreur : {message}", error=True)
                    messagebox.showerror("Erreur", str(message))
                    self._finish_run()
                elif kind == "stopped":
                    self._log("Arrêt terminé.")
                    self._set_status("Arrêté.")
                    self._finish_run()
        except queue.Empty:
            pass

        self.after(20, self._poll)

    def _render(self, payload) -> None:
        image_bytes, visible, created, fps, frames = payload
        try:
            self._photo = tk.PhotoImage(data=image_bytes)
        except tk.TclError:
            return
        self.canvas.itemconfigure(self._image_item, image=self._photo)
        self._center_image()
        self.counter_text.set(
            f"Visages : {visible}    Identifiants : {created}    FPS : {fps:5.1f}    Images : {frames}"
        )

    def _center_image(self) -> None:
        width = self.canvas.winfo_width()
        height = self.canvas.winfo_height()
        self.canvas.coords(self._image_item, width // 2, height // 2)
        self.canvas.coords(self.placeholder, width // 2, height // 2)

    def _on_canvas_configure(self, event) -> None:
        """Mémorise la taille utile de l'aperçu (lu ensuite par le fil de capture)."""
        self._preview_size = (max(event.width, 1), max(event.height, 1))
        self._center_image()

    def show_placeholder(self, visible: bool) -> None:
        """Affiche ou masque le texte d'invite au centre de la zone vidéo."""
        self.canvas.itemconfigure(self.placeholder, state="normal" if visible else "hidden")

    # -- actions --------------------------------------------------------------
    def _choose_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Choisir une vidéo ou une image",
            filetypes=[
                ("Vidéos et images", "*.mp4 *.avi *.mov *.mkv *.webm *.jpg *.jpeg *.png *.bmp"),
                ("Tous les fichiers", "*.*"),
            ],
            initialdir=str(Path.cwd()),
        )
        if path:
            self.source_value.set(path)

    def _use_demo(self) -> None:
        """Charge la séquence fournie, y compris dans l'exécutable autonome."""
        demo = ASSETS_DIR / "demo_sequence.mp4"
        if demo.exists():
            self.source_value.set(str(demo))
            self._set_status(f"Séquence de démonstration : {demo.name}")
        else:
            self._set_status("Séquence de démonstration absente (assets/demo_sequence.mp4).", error=True)

    def save_snapshot(self) -> None:
        if self._last_frame is None:
            self._log("Aucune image à capturer.")
            return
        path = OUTPUT_DIR / "snapshots" / f"capture_{datetime.now():%Y%m%d_%H%M%S}.png"
        if write_image(path, self._last_frame):
            self._log(f"Capture : {path}")
            self._set_status(f"Capture enregistrée dans {path}")
        else:
            self._log(f"Impossible d'enregistrer {path}")
            self._set_status("Échec de la capture.", error=True)

    def _update_detector_availability(self) -> None:
        availability = available_detectors()
        if not availability["yunet"]:
            self.detector_choice.set("haar")
        hints = {
            "yunet": "Réseau de neurones (YuNet). Détecte les petits visages et les profils.",
            "haar": "Méthode classique Viola-Jones. Rapide à expliquer, sensible à la pose.",
        }
        kind = self.detector_choice.get()
        text = hints.get(kind, "")
        if not availability.get(kind, False):
            text += "  ⚠ Modèle indisponible : lancez python tools/fetch_models.py"
        self.detector_hint.configure(text=text)

    def _finish_run(self) -> None:
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        if self._last_frame is None:
            self.show_placeholder(True)

    def _log(self, message: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", f"{datetime.now():%H:%M:%S}  {message}\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _set_status(self, message: str, error: bool = False) -> None:
        self.status_text.set(message)
        self.status_label.configure(style="Error.Status.TLabel" if error else "Status.TLabel")

    def _on_tk_error(self, exc, value, _traceback) -> None:
        self._log(f"Erreur interne : {value}")
        messagebox.showerror("Erreur interne", str(value))

    def _on_close(self) -> None:
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.5)
        self.destroy()


def run_gui(initial_source: str = "0", auto_start: bool = False) -> int:
    """Point d'entrée de l'interface graphique."""
    app = FaceTrackingApp(initial_source, auto_start=auto_start)
    app.mainloop()
    return 0


if __name__ == "__main__":
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    raise SystemExit(run_gui(source, auto_start=source != "0"))
