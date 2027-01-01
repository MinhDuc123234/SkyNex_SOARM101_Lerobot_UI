"""Optional YOLO preview on the simulator's top camera; recordings stay unmodified."""
import queue
import os
import shutil
import sys
import tempfile
import time
import threading
import tkinter as tk
from tkinter import filedialog
from pathlib import Path

from sim_auto_leader import scene_shown

_torch_lock = threading.Lock()


class _CudaTorch:
    """Import hook: PyTorch of the VISTA server (CUDA build) instead of the simulator's own CPU build."""
    NAMES = ('torch', 'torchvision', 'torchgen', 'functorch')

    def __init__(self, folder):
        self.folder = str(folder)

    def find_spec(self, name, path=None, target=None):
        if name in self.NAMES:
            from importlib.machinery import PathFinder
            return PathFinder.find_spec(name, [self.folder])
        return None


def import_torch():
    """PyTorch for YOLO, on the NVIDIA card when the server's CUDA build is there (both use the same Python)."""
    with _torch_lock:
        if 'torch' not in sys.modules:
            folder = Path(__file__).resolve().parent / '.venv-windows' / 'Lib' / 'site-packages'
            if any(folder.glob('torch-*+cu*.dist-info')) and any(folder.glob('torchvision-*+cu*.dist-info')):
                sys.meta_path.insert(0, _CudaTorch(folder))
        import torch
        return torch


def preload_torch():
    """The library takes several seconds: read it while MuJoCo opens. The models wait for the scene."""
    def load():
        try:
            import_torch()
            from ultralytics import YOLO  # noqa: F401
        except Exception as exc:  # the model load reports the same problem in the YOLO window
            print('[YOLO] PyTorch:', exc, flush=True)
    threading.Thread(target=load, daemon=True).start()


def classify_placement(lamp_boxes, hole_masks, shape, threshold=0.2):
    """Use fraction of lamp bounding box covered by hole mask, independently per frame."""
    import cv2
    import numpy as np
    height, width = shape[:2]
    masks = [cv2.resize(m.astype("uint8"), (width, height), interpolation=cv2.INTER_NEAREST) > 0
             for m in hole_masks]
    lamps = set()
    holes = set()
    for idx, (x1, y1, x2, y2) in enumerate(lamp_boxes):
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
        if x2 <= x1 or y2 <= y1 or not masks:
            continue
        scores = [float(mask[y1:y2, x1:x2].mean()) for mask in masks]
        best = int(np.argmax(scores))
        if scores[best] >= threshold:
            lamps.add(idx)
            holes.add(best)
    return lamps, holes


def draw_top_labels(image, labels):
    import cv2
    height, width = image.shape[:2]
    scale = max(0.32, width / 1600)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for role, box in labels:
        text, color = {'lamp': ('Lamp', (0, 194, 255)), 'hole': ('Hole', (235, 220, 70)), 'placed': ('Placed', (80, 220, 80)), 'filled': ('Filled', (80, 220, 80))}[role]
        (tw, th), baseline = cv2.getTextSize(text, font, scale, 1)
        x = max(0, min(round((box[0] + box[2] - tw) / 2) - 2, width - tw - 6))
        h = th + baseline + 3
        y = round(box[1]) - h - 1
        if y < 0:
            y = max(0, min(round(box[3]) + 1, height - h - 1))
        cv2.rectangle(image, (x, y), (x + tw + 4, y + h), color, -1)
        cv2.putText(image, text, (x + 2, y + th + 1), font, scale, (20, 22, 24), 1, cv2.LINE_AA)


def model_dir():
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "SkyNex" / "TopYOLO"


def bundled_model(role):
    """The weights that come with VISTA, used until the user loads others."""
    return Path(__file__).resolve().parent / 'models' / 'builtin' / 'yolo' / (role + '.pt')


def available_models():
    found = {}
    for role in ('lamp', 'hole'):
        path = next((p for p in (model_dir() / (role + '.pt'), bundled_model(role)) if p.is_file()), None)
        if path:
            found[role] = path
    return found


def save_model(role, source):
    if Path(source).resolve() == bundled_model(role):
        return
    folder = model_dir()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (role + ".pt")
    if Path(source).resolve() == target.resolve():
        return
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        shutil.copyfile(source, tmp)
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def restore_top_yolo(app, sim):
    if "top" in app.tiles and available_models():
        app._vision_window = VisionWindow(app, sim)
        app._vision_window.win.withdraw()


class VisionWindow:
    def __init__(self, app, sim):
        self.app, self.sim = app, sim
        self.win = tk.Toplevel(app)
        self.win.title('VISTA | Simulator YOLO')
        self.win.configure(bg='#111c2d')
        self.win.protocol('WM_DELETE_WINDOW', self.win.withdraw)
        self.commands, self.results = queue.Queue(), queue.Queue()
        self.overlay = None
        self.updated = 0.0
        self.loaded = False
        self.device = ''          # what the models run on
        self.restore = available_models()
        self.enabled = tk.BooleanVar(value=True)
        tk.Checkbutton(self.win, text="YOLO on Top", variable=self.enabled, command=self._toggle,
                       fg="white", bg="#111c2d", selectcolor="#115e59",
                       activebackground="#111c2d", activeforeground="white").pack(anchor="w", padx=10)
        self.pending = False
        self.ready = set()        # roles with a loaded model
        self.hole_memory = None   # GLF-ACT: masks of all holes, also those now hidden under a lamp
        self.photo = None
        self.win.title('VISTA | YOLO - Camera Top')
        self.labels, self.buttons = {}, {}
        self.status = tk.StringVar(value='Top camera | Preview only')
        for role, title in (('lamp', 'Halogen'), ('hole', 'Hole')):
            row = tk.Frame(self.win, bg='#111c2d')
            row.pack(fill='x', padx=10, pady=4)
            tk.Label(row, text=title, width=9, anchor='w', bg='#111c2d', fg='white').pack(side='left')
            btn = tk.Button(row, text='Load / change .pt', command=lambda r=role: self.choose(r),
                            bg='#115e59', fg='white', relief='flat', padx=10, pady=4)
            btn.pack(side='left')
            self.buttons[role] = btn
            label = self.labels[role] = tk.StringVar(value='Not loaded')
            tk.Label(row, textvariable=label, bg='#111c2d', fg='#99f6e4', wraplength=410).pack(side='left', padx=10)
        tk.Label(self.win, textvariable=self.status, bg='#111c2d', fg='white', wraplength=600).pack(fill='x')
        self.preview = tk.Label(self.win, bg='#07101d')
        self.preview.pack(padx=8, pady=8)
        threading.Thread(target=self._worker, daemon=True).start()
        self.win.after(100, self._refresh)

    def scan(self, image):
        """Raw detections of one top image: a queue that receives (lamp boxes, hole masks) or an exception."""
        reply = queue.Queue(1)
        self.commands.put(('scan', image, reply))
        return reply

    def _toggle(self):
        if not self.enabled.get():
            self.overlay = None

    def show(self):
        self.win.deiconify()
        self.win.lift()

    def choose(self, role):
        path = filedialog.askopenfilename(parent=self.win, title='Choose YOLO .pt model',
                                         filetypes=[('YOLO weights', '*.pt')])
        if path:
            image = self.app.last_imgs.get('top')
            if image is None:
                self.status.set('Top camera is not available.')
                return
            self.restore.pop(role, None)
            self.buttons[role].configure(state='disabled')
            self.status.set('Testing ' + Path(path).name + '...')
            self.commands.put(('load', role, path, image.copy()))

    def _worker(self):
        models = {}
        while True:
            command = self.commands.get()
            try:
                if command[0] == 'load':
                    torch = import_torch()
                    from ultralytics import YOLO
                    import cv2
                    _, role, path, frame = command
                    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
                    candidate = YOLO(path)
                    try:
                        candidate.predict(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), device=device, verbose=False)[0]
                        save_model(role, path)
                        models[role] = candidate
                        self.ready.add(role)
                        self.device = torch.cuda.get_device_name(0) if device != 'cpu' else 'CPU'
                    finally:
                        del candidate
                    self.results.put(('loaded', (role, Path(path).name + ' | ' + device)))
                elif command[0] == 'scan':
                    import cv2
                    _, frame, reply = command
                    try:
                        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        height, width = frame.shape[:2]
                        lamps = models['lamp'].predict(frame, verbose=False)[0]
                        holes = models['hole'].predict(frame, verbose=False)[0]
                        masks = [] if holes.masks is None else [
                            cv2.resize(m.astype('uint8'), (width, height), interpolation=cv2.INTER_NEAREST) > 0
                            for m in holes.masks.data.cpu().numpy()]
                        reply.put((lamps.boxes.xyxy.cpu().tolist(), masks))
                    except Exception as exc:
                        reply.put(exc)
                else:
                    import cv2
                    source = cv2.cvtColor(command[1], cv2.COLOR_RGB2BGR)
                    bgr = source.copy()
                    detections = {}
                    for role, model in models.items():
                        result = model.predict(source, verbose=False)[0]
                        bgr = result.plot(img=bgr, labels=False, conf=False, line_width=1)
                        boxes = result.boxes.xyxy.cpu().tolist() if result.boxes is not None else []
                        masks = result.masks.data.cpu().numpy() if result.masks is not None else []
                        detections[role] = (boxes, masks)
                    lamp_boxes = detections.get('lamp', ([], []))[0]
                    hole_boxes, hole_masks = detections.get('hole', ([], []))
                    placed, filled = classify_placement(lamp_boxes, hole_masks, source.shape)
                    memory = self.hole_memory
                    if memory:  # a filled hole is not segmented any more: judge the lamps by the remembered holes
                        from sim_top_vision import OVERLAP_MIN
                        placed, _ = classify_placement(lamp_boxes, memory, source.shape, OVERLAP_MIN)
                    labels = [('placed' if i in placed else 'lamp', box)
                              for i, box in enumerate(lamp_boxes)]
                    labels += [('filled' if i in filled else 'hole', box)
                               for i, box in enumerate(hole_boxes)]
                    if command[2]:
                        h, w = bgr.shape[:2]
                        bgr = cv2.rotate(bgr, cv2.ROTATE_180)
                        labels = [(role, (w-x2, h-y2, w-x1, h-y1))
                                  for role, (x1, y1, x2, y2) in labels]
                    draw_top_labels(bgr, labels)
                    self.results.put(('frame', (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), command[2])))
            except Exception as exc:
                role = command[1] if command[0] == 'load' else None
                self.results.put(('error', (role, str(exc)[:350])))

    def _refresh(self):
        if not self.win.winfo_exists():
            return
        while True:
            try:
                kind, value = self.results.get_nowait()
            except queue.Empty:
                break
            if kind == 'frame':
                self.pending = False
                frame, rotated = value
                if self.enabled.get() and rotated == ('top' in self.app.rotated_views):
                    self.overlay = frame
                    self.updated = time.monotonic()
            elif kind == 'loaded':
                self.loaded = True
                self.overlay = None
                role, name = value
                self.buttons[role].configure(state='normal')
                self.labels[role].set(name)
                self.status.set('Top camera | Loaded ' + name)
            else:
                role, error = value
                if role:
                    if self.labels[role].get() == 'Loading...':
                        self.labels[role].set('Load failed')
                    self.buttons[role].configure(state='normal')
                else:
                    self.pending = False
                self.status.set('YOLO: ' + error)
        image = self.app.last_imgs.get('top')
        if image is not None and self.restore and scene_shown(self.app):  # MuJoCo first, then the models
            for role, path in self.restore.items():
                self.buttons[role].configure(state='disabled')
                self.labels[role].set('Loading...')
                self.commands.put(('load', role, str(path), image.copy()))
            self.restore.clear()
        if image is not None and self.win.state() == 'normal':
            frame = self.app.camera_preview('top', image)
            self.photo = self.sim.to_photo(frame, self.photo, (640, 480))
            self.preview.configure(image=self.photo)
        if self.loaded and self.enabled.get() and image is not None and not self.pending:
            self.pending = True
            self.commands.put(('frame', image.copy(), 'top' in self.app.rotated_views))
        self.win.after(100, self._refresh)
