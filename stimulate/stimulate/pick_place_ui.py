"""
pick_place_ui.py  -  own interactive UI for pick_place.py  (replaces the MuJoCo passive viewer)

Put it in the SAME folder as  pick_place.py  /  test.py  /  so101/  and run:

    python pick_place_ui.py
    python pick_place_ui.py --zone-x 0.2 --zone-y -0.22 --tray-x 0.2 --tray-y 0.22

Mouse (in the 3D view)
    left  drag on a LAMP        pick it up and move it on the table (it is dropped when you release)
    left  drag on a TRAY        move the tray (the lamps lying in it travel with it)
    left  drag on empty space   orbit the camera
    right / middle drag         pan the camera
    wheel                       zoom
Keys:  Space = run   Esc = stop   R = reset

Nothing in pick_place.py has to change: this file imports it and re-uses build_model / Kinematics / Robot /
choose_tilt / pick_and_place / report / check_layout.  The UI is Tkinter (stdlib) + mujoco.Renderer (offscreen),
so there is no extra dependency.  `pip install pillow` is optional (smoother frame upload).
"""
from __future__ import annotations

import argparse
import importlib.util
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import mujoco
import numpy as np

try:
    from PIL import Image, ImageTk  # optional

    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False

HERE = Path(__file__).resolve().parent
LIFT = 0.04  # m: a dragged lamp is held this high above its rest height (clears tray walls)
MAX_W, MAX_H = 1920, 1200  # offscreen framebuffer size
GROUPS_PICK = np.array([1, 0, 1, 1, 1, 1], dtype=np.uint8)  # ray ignores geom group 1 (workspace overlay)


def load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pp = load_module("pick_place", "pick_place.py")

# the brown-tray mesh is decimated on every build_model() call (slow) -> cache it, rebuilds become fast
_orig_prepare = pp.prepare_place_tray
_tray_cache: dict = {}


def _cached_prepare(scene, so101_dir):
    info = _tray_cache.get(str(so101_dir))
    if info is None or (info["visual"] is not None and not Path(info["visual"]).exists()):
        info = _tray_cache[str(so101_dir)] = _orig_prepare(scene, so101_dir)
    return info


pp.prepare_place_tray = _cached_prepare


# =======================================================================================
class Aborted(Exception):
    pass


class UIRobot(pp.Robot):
    """pp.Robot with: a lock around mj_step (render thread vs. task thread), a hook that runs inside the lock
    (used for dragging), a Stop flag, and wall-clock pacing with a speed factor (re-syncs after long pauses)."""

    def __init__(self, model, data, kin, lock, hook=None):
        super().__init__(model, data, kin, viewer=None, realtime=False)
        self.lock, self.hook = lock, hook
        self.pace, self.speed, self.abort = False, 1.0, False
        self._t0, self._n0 = time.time(), 0

    def resync(self):
        self._t0, self._n0 = time.time(), self._n

    def step(self):
        if self.abort:
            raise Aborted()
        self.d.ctrl[:5] = self.q_ref + self.d.qfrc_bias[self.dofadr] / self.kp  # gravity compensation
        self.d.ctrl[5] = self.g_ref
        with self.lock:
            if self.hook:
                self.hook()
            mujoco.mj_step(self.m, self.d)
        self._n += 1
        if self.pace and self._n % 8 == 0:
            lag = self._t0 + (self._n - self._n0) * self.dt / self.speed - time.time()
            if lag > 0:
                time.sleep(lag)
            elif lag < -0.25:  # we were busy (IK planning ...) -> do not fast-forward to catch up
                self.resync()


    # ---- straight line with IK fallbacks (warm-started DLS can stall; looser orientation / multistart rescue it)
    def _solve(self, p, R, q_prev):
        q, ok = self.kin.ik(p, R, q_prev)
        if ok:
            return q
        q, ok = self.kin.ik(p, R, q_prev, iters=600, w_rot=0.1)
        if ok:
            return q
        q2 = self.kin.ik_multistart(p, R, seed=q_prev, tries=20)
        if q2 is not None and np.abs(q2 - q_prev).max() < 0.4:  # reject a jump to another joint branch
            return q2
        return None

    def move_line(self, p_start, p_end, tilt, g=None, seed=None):
        p_start, p_end = np.asarray(p_start, float), np.asarray(p_end, float)
        dist = float(np.linalg.norm(p_end - p_start))
        n = max(2, int(dist / 0.01))
        q_prev = self.q_ref.copy() if seed is None else seed
        qs = []
        for i in range(1, n + 1):  # plan the whole line first -> nothing moves if a waypoint is unreachable
            p = p_start + (p_end - p_start) * i / n
            R, _, _ = pp.gripper_frame(p, tilt)
            q = self._solve(p, R, q_prev)
            if q is None:
                raise RuntimeError(f"IK failed on a straight line at {np.round(p, 3)} (tilt={tilt})")
            qs.append(q)
            q_prev = q
        t_seg = max(0.3, dist / pp.CART_SPEED) / n
        g0 = self.g_ref
        g_goal = g0 if g is None else g
        for i, q in enumerate(qs, 1):
            steps = max(1, int(t_seg / self.dt))
            qa = self.q_ref.copy()
            for k in range(1, steps + 1):
                s = k / steps
                self.q_ref = qa + (q - qa) * s
                self.g_ref = g0 + (g_goal - g0) * (i - 1 + s) / n
                self.step()
            self.min_pinch_z = min(self.min_pinch_z, self.pinch()[0][2])


# =======================================================================================
#  Safer pick & place (same motions as pick_place.pick_and_place, plus grip monitoring and recovery)
# =======================================================================================
class LampLost(RuntimeError):
    pass


def safe_retreat(rob, tilt, dist, g, log=print):
    """Back away from the current pose: along the approach axis, else straight up, else joint-space home."""
    p = rob.pinch()[0]
    _, a, _ = pp.gripper_frame(p, tilt)
    for tgt in (p - a * dist, p + np.array([0.0, 0.0, dist])):
        try:
            rob.move_line(p, tgt, tilt, g=g)
            return True
        except RuntimeError:
            continue
    log("        retreat: no straight path -> joint-space move home")
    rob.move_joints(rob.home_q, g)
    return False


def pick_and_place_safe(rob, model, data, lamp_idx, slot_xy, tilt, log=print, g_close=None):
    G_CLOSE = pp.G_CLOSE if g_close is None else g_close
    G_OPEN = pp.G_OPEN
    lamp = pp.lamp_body_pos(model, data, lamp_idx)
    neck = lamp + np.array([0, 0, pp.NECK_Z])
    _, a, x_axis = pp.gripper_frame(neck, tilt)

    # ---------------- PICK ----------------
    grasp = neck - pp.GRASP_SHIFT * x_axis
    pre = grasp - a * pp.APPROACH_DIST
    log(f"  pick  lamp {lamp_idx} at ({lamp[0]:.3f}, {lamp[1]:.3f})   tilt={np.degrees(tilt):.0f} deg   squeeze={G_CLOSE:+.2f}")
    rob.goto_pose(pre - a * pp.SAFE_LIFT, tilt, g=G_OPEN)
    rob.move_line(pre - a * pp.SAFE_LIFT, pre, tilt, g=G_OPEN)
    rob.move_line(pre, grasp, tilt, g=G_OPEN)
    rob.hold(0.3)
    rob.gripper(G_CLOSE, 0.9)
    rob.hold(0.4)
    offset = pp.lamp_body_pos(model, data, lamp_idx) - rob.pinch()[0]
    log(f"        grasp offset lamp-pinch = {np.round(offset * 1000, 1)} mm")

    def grip_check(stage, tol=0.02):
        """Is the lamp still where it was in the hand?  (lamp - pinch must stay close to `offset`)"""
        dev = float(np.linalg.norm((pp.lamp_body_pos(model, data, lamp_idx) - rob.pinch()[0]) - offset))
        if dev > 0.006:
            log(f"        grip check [{stage}]: lamp moved {dev * 1000:.1f} mm in the hand")
        if dev > tol:
            raise LampLost(f"lamp {lamp_idx} left the gripper during '{stage}' (drift {dev * 1000:.0f} mm)")

    try:
        rob.move_line(grasp, pre, tilt, g=G_CLOSE)
        grip_check("lift")
        rob.move_line(pre, pre - a * pp.SAFE_LIFT, tilt, g=G_CLOSE)
        grip_check("lift-high")

        # ---------------- PLACE ----------------
        floor_z = pp.PLACE["floor_z"]
        seat_z = floor_z + pp.PLACE_CLEAR
        target_lamp = np.array([slot_xy[0], slot_xy[1], seat_z])
        place_pinch = target_lamp - offset
        _, a2, _ = pp.gripper_frame(place_pinch, tilt)
        pre2 = place_pinch - a2 * pp.APPROACH_DIST
        top2 = pre2 - a2 * pp.SAFE_LIFT
        log(f"  place lamp {lamp_idx} at ({slot_xy[0]:.3f}, {slot_xy[1]:.3f})")
        rob.goto_pose(top2, tilt, g=G_CLOSE, speed=pp.CARRY_SPEED)
        grip_check("carry")
        rob.move_line(top2, pre2, tilt, g=G_CLOSE)
        grip_check("pre-place")

        def lamp_in_hand():
            return pp.lamp_body_pos(model, data, lamp_idx) - rob.pinch()[0]

        hover_lamp = np.array([slot_xy[0], slot_xy[1], floor_z + 0.014])
        rob.hold(0.5)
        grip_check("hold")
        rob.move_line(pre2, hover_lamp - lamp_in_hand(), tilt, g=G_CLOSE)
        for _ in range(5):
            rob.hold(0.6)
            grip_check("hover")
            err = hover_lamp - pp.lamp_body_pos(model, data, lamp_idx)
            if np.linalg.norm(err) < 0.001:
                break
            log(f"        hover correction {np.round(err * 1000, 1)} mm")
            p_now = rob.pinch()[0]
            rob.move_line(p_now, p_now + err, tilt, g=G_CLOSE)
        p_now = rob.pinch()[0]
        drop = pp.lamp_body_pos(model, data, lamp_idx)[2] - seat_z + pp.SEAT_PUSH
        rob.move_line(p_now, p_now - np.array([0.0, 0.0, drop]), tilt, g=G_CLOSE)
        rob.hold(0.6)
    except LampLost as exc:
        log(f"        [LOST] {exc}")
        rob.gripper(G_OPEN, 0.8)
        safe_retreat(rob, tilt, pp.APPROACH_DIST + pp.SAFE_LIFT, G_OPEN, log)
        return False

    # ---- release: relax squeeze, open just enough, lift off the neck, open fully, retreat
    rob.gripper(pp.RELEASE_GAP_G, 1.5)
    rob.hold(0.6)
    p_free = rob.pinch()[0]
    try:
        rob.move_line(p_free, p_free - a2 * 0.030, tilt, g=pp.RELEASE_GAP_G)
    except RuntimeError as exc:
        log(f"        [WARN] {exc}")
    rob.hold(0.2)
    rob.gripper(G_OPEN, 0.8)
    safe_retreat(rob, tilt, pp.APPROACH_DIST + pp.SAFE_LIFT - 0.030, G_OPEN, log)
    return True


def lamp_seated(w, idx, slot):
    p = pp.lamp_body_pos(w.model, w.data, idx)
    up = w.data.xmat[w.model.body(f"halogen_{idx}").id][8]
    return bool(p[2] < pp.PLACE["floor_z"] + 0.0035 and np.hypot(p[0] - slot[0], p[1] - slot[1]) < 0.004 and up > 0.97)


def run_lamp(rob, w, idx, slot, tilt, log):
    """pick & place one lamp; if it slips out of the gripper, check where it landed and retry once with a firmer squeeze."""
    for attempt, extra in enumerate((0.0, -0.12)):
        try:
            if pick_and_place_safe(rob, w.model, w.data, idx, slot, tilt, log, g_close=pp.G_CLOSE + extra):
                return True
        except RuntimeError as exc:  # IK / unreachable
            log(f"        [WARN] lamp {idx}: {exc}")
            rob.gripper(pp.G_OPEN, 0.8)
            safe_retreat(rob, tilt, pp.APPROACH_DIST + pp.SAFE_LIFT, pp.G_OPEN, log)
        if lamp_seated(w, idx, slot):
            log(f"        lamp {idx} slipped out but is already seated in its pocket -> OK")
            return True
        if w.data.xmat[w.model.body(f"halogen_{idx}").id][8] < 0.9:
            log(f"        lamp {idx} fell over -> giving up on it")
            return False
        if attempt == 0:
            log(f"        retrying lamp {idx} with a firmer squeeze")
    return False


class World:
    """One built scene: model, data, kinematics, robot + handles of everything that can be dragged."""

    def __init__(self, scene, so101_dir, black_xy, brown_xy, lock, hook):
        pp.PLACE_CENTER_XY = tuple(brown_xy)
        self.black_xy, self.brown_xy = tuple(black_xy), tuple(brown_xy)
        m, self.info = pp.build_model(scene, so101_dir, self.black_xy)
        m.vis.global_.offwidth, m.vis.global_.offheight = MAX_W, MAX_H
        self.model = m
        self.data = d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.kin = pp.Kinematics(m)
        for _ in range(int(1.0 / m.opt.timestep)):  # let the lamps settle
            d.ctrl[:5] = d.qpos[self.kin.qadr]
            mujoco.mj_step(m, d)
        self.rob = UIRobot(m, d, self.kin, lock, hook)

        self.lamp_body, self.lamp_qadr, self.lamp_dadr, self.lamp_quat0 = {}, {}, {}, {}
        for i in range(1, 5):
            b = m.body(f"halogen_{i}").id
            j = int(m.body_jntadr[b])
            if j >= 0 and int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                self.lamp_body[b] = i
                self.lamp_qadr[i] = int(m.jnt_qposadr[j])
                self.lamp_dadr[i] = int(m.jnt_dofadr[j])
                self.lamp_quat0[i] = d.qpos[self.lamp_qadr[i] + 3: self.lamp_qadr[i] + 7].copy()
        self.brown_id = m.body("place_tray").id
        # static, world-attached bodies of the black tray (found by name) -> can be moved live
        self.black_bodies = [b for b in range(1, m.nbody)
                             if "tray" in m.body(b).name.lower() and b != self.brown_id
                             and m.body_parentid[b] == 0 and m.body_jntnum[b] == 0]
        self.black_live = bool(self.black_bodies)
        self.black_half = (self.info["tray"]["half_x"], self.info["tray"]["half_y"])
        self.pan_xy = self.info["pan_xy"]


# =======================================================================================
class App(tk.Tk):
    def __init__(self, args):
        super().__init__()
        self.title("SO-101 pick & place")
        self.geometry("1380x820")
        self.minsize(900, 560)
        self.scene = pp.load_scene_module()
        self.so101_dir = self.scene.locate_so101_dir(HERE, preferred=Path("so101"))
        self.lock = threading.RLock()
        self.q: queue.Queue = queue.Queue()
        self.running = False
        self.drag = None
        self.mode = None
        self.last = (0, 0)
        self.hud_extra = ""
        self.renderer, self.rsize = None, (0, 0)
        self._want, self._want_t = (0, 0), 0.0
        self.photo, self._img_item = None, None
        self._hover_t = 0.0
        self._err_shown = False

        black = (self.scene.TRAY_CENTER_XY[0] if args.tray_x is None else args.tray_x,
                 self.scene.TRAY_CENTER_XY[1] if args.tray_y is None else args.tray_y)
        brown = (args.zone_x if args.zone_x is not None else pp.PLACE_CENTER_XY[0],
                 args.zone_y if args.zone_y is not None else pp.PLACE_CENTER_XY[1])
        self.w = World(self.scene, self.so101_dir, black, brown, self.lock, self.apply_drag)

        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [0.15, 0.0, 0.05]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.0, 150.0, -35.0
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]

        self.build_ui(args)
        self.log(f"[UI] lamps draggable: {sorted(self.w.lamp_qadr)}")
        if self.w.black_live:
            self.log(f"[UI] black tray bodies moved live: {[self.w.model.body(b).name for b in self.w.black_bodies]}")
        else:
            self.log("[UI] black tray is not a separate body -> it is moved on mouse release (scene is rebuilt)")
        self.report_layout()
        self.t_last = time.time()
        self.after(10, self.tick)

    # ------------------------------------------------------------------ UI
    def build_ui(self, args):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self, bg="#202020", highlightthickness=0, cursor="arrow")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self._img_item = self.canvas.create_image(0, 0, anchor="nw")
        self._hud_bg = self.canvas.create_text(11, 11, anchor="nw", fill="black", font=("Consolas", 10), text="")
        self._hud = self.canvas.create_text(10, 10, anchor="nw", fill="#f2f2f2", font=("Consolas", 10), text="")
        c = self.canvas
        c.bind("<ButtonPress-1>", self.on_press)
        c.bind("<B1-Motion>", self.on_move)
        c.bind("<ButtonRelease-1>", self.on_release)
        for b in (2, 3):
            c.bind(f"<ButtonPress-{b}>", self.on_press_pan)
            c.bind(f"<B{b}-Motion>", self.on_move_pan)
            c.bind(f"<ButtonRelease-{b}>", lambda e: setattr(self, "mode", None))
        c.bind("<Motion>", self.on_hover)
        c.bind("<MouseWheel>", lambda e: self.zoom(-1 if e.delta > 0 else 1))
        c.bind("<Button-4>", lambda e: self.zoom(-1))
        c.bind("<Button-5>", lambda e: self.zoom(1))
        self.bind("<space>", lambda e: self.run_task())
        self.bind("<Escape>", lambda e: self.stop_task())
        self.bind("<Key-r>", lambda e: self.reset() if e.widget is self or e.widget is c else None)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        p = ttk.Frame(self, padding=8)
        p.grid(row=0, column=1, sticky="ns")
        p.rowconfigure(99, weight=1)

        r = ttk.LabelFrame(p, text="Task", padding=6)
        r.grid(sticky="ew")
        ttk.Label(r, text="lamps to move").grid(row=0, column=0, sticky="w")
        self.n_var = tk.IntVar(value=args.n)
        ttk.Spinbox(r, from_=1, to=4, width=4, textvariable=self.n_var).grid(row=0, column=1, sticky="e")
        self.btn_run = ttk.Button(r, text="Run  (Space)", command=self.run_task)
        self.btn_stop = ttk.Button(r, text="Stop  (Esc)", command=self.stop_task, state="disabled")
        self.btn_reset = ttk.Button(r, text="Reset  (R)", command=self.reset)
        self.btn_run.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(6, 2))
        self.btn_stop.grid(row=2, column=0, columnspan=2, sticky="ew", pady=2)
        self.btn_reset.grid(row=3, column=0, columnspan=2, sticky="ew", pady=2)
        ttk.Label(r, text="sim speed").grid(row=4, column=0, sticky="w", pady=(6, 0))
        self.speed = tk.DoubleVar(value=1.0)
        ttk.Scale(r, from_=0.25, to=4.0, variable=self.speed, command=self.on_speed).grid(row=4, column=1, sticky="ew", pady=(6, 0))
        r.columnconfigure(1, weight=1)

        v = ttk.LabelFrame(p, text="View", padding=6)
        v.grid(sticky="ew", pady=6)
        self.v_ws = tk.BooleanVar(value=True)
        self.v_col = tk.BooleanVar(value=False)
        self.v_con = tk.BooleanVar(value=False)
        self.v_site = tk.BooleanVar(value=True)
        for t, var in (("working range (floor rings)", self.v_ws), ("collision shapes", self.v_col),
                       ("contact points", self.v_con), ("pinch site", self.v_site)):
            ttk.Checkbutton(v, text=t, variable=var, command=self.apply_view).grid(sticky="w")
        ttk.Button(v, text="Reset camera", command=self.reset_camera).grid(sticky="ew", pady=(4, 0))
        self.apply_view()

        t = ttk.LabelFrame(p, text="Tray centres (m)", padding=6)
        t.grid(sticky="ew")
        self.ent = {k: tk.StringVar() for k in ("bk_x", "bk_y", "br_x", "br_y")}
        for row, (lab, kx, ky) in enumerate((("black (left)", "bk_x", "bk_y"), ("brown (right)", "br_x", "br_y"))):
            ttk.Label(t, text=lab).grid(row=row, column=0, sticky="w")
            ttk.Entry(t, width=7, textvariable=self.ent[kx]).grid(row=row, column=1, padx=2)
            ttk.Entry(t, width=7, textvariable=self.ent[ky]).grid(row=row, column=2, padx=2)
        ttk.Button(t, text="Apply", command=self.apply_entries).grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        self.sync_entries()

        self.status = ttk.Label(p, text="", wraplength=290, justify="left")
        self.status.grid(sticky="ew", pady=6)

        lf = ttk.LabelFrame(p, text="Log", padding=4)
        lf.grid(row=99, sticky="nsew")
        lf.rowconfigure(0, weight=1)
        lf.columnconfigure(0, weight=1)
        self.txt = tk.Text(lf, width=44, height=12, wrap="word", state="disabled", font=("Consolas", 9))
        sb = ttk.Scrollbar(lf, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")

    def sync_entries(self):
        w = self.w
        for k, val in (("bk_x", w.black_xy[0]), ("bk_y", w.black_xy[1]), ("br_x", w.brown_xy[0]), ("br_y", w.brown_xy[1])):
            self.ent[k].set(f"{val:.3f}")

    def apply_view(self):
        self.opt.geomgroup[1] = int(self.v_ws.get())
        self.opt.geomgroup[3] = int(self.v_col.get())
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(self.v_con.get())
        self.opt.sitegroup[:] = int(self.v_site.get())

    def reset_camera(self):
        self.cam.lookat[:] = [0.15, 0.0, 0.05]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.0, 150.0, -35.0

    def on_speed(self, _=None):
        self.w.rob.speed = float(self.speed.get())

    def log(self, *a):  # thread-safe
        self.q.put(("log", " ".join(str(x) for x in a)))

    def set_busy(self, busy):
        self.running = busy
        self.btn_run.config(state="disabled" if busy else "normal")
        self.btn_reset.config(state="disabled" if busy else "normal")
        self.btn_stop.config(state="normal" if busy else "disabled")

    def drain(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "log":
                    self.txt.config(state="normal")
                    self.txt.insert("end", val + "\n")
                    if int(self.txt.index("end-1c").split(".")[0]) > 600:
                        self.txt.delete("1.0", "100.0")
                    self.txt.see("end")
                    self.txt.config(state="disabled")
                elif kind == "done":
                    self.set_busy(False)
                    self.t_last = time.time()
        except queue.Empty:
            pass

    # ------------------------------------------------------------------ camera + picking
    def cam_basis(self):
        az, el = np.radians(self.cam.azimuth), np.radians(self.cam.elevation)
        fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        right = np.array([np.sin(az), -np.cos(az), 0.0])
        up = np.cross(right, fwd)
        pos = np.asarray(self.cam.lookat) - self.cam.distance * fwd
        return pos, fwd, right, up

    def ray(self, x, y):
        pos, fwd, right, up = self.cam_basis()
        rw, rh = self.rsize
        x, y = x * rw / max(self.canvas.winfo_width(), 1), y * rh / max(self.canvas.winfo_height(), 1)
        th = np.tan(np.radians(self.w.model.vis.global_.fovy) / 2.0)
        v = fwd + right * (2 * x / rw - 1) * (rw / rh) * th + up * (1 - 2 * y / rh) * th
        return pos, v / np.linalg.norm(v)

    def plane_point(self, x, y, z):
        pnt, vec = self.ray(x, y)
        if abs(vec[2]) < 1e-6:
            return None
        s = (z - pnt[2]) / vec[2]
        return pnt + s * vec if s > 0 else None

    def pick(self, x, y):
        """-> (kind, key, hit_point) for the object under the cursor, or None."""
        if self.rsize[0] == 0:
            return None
        w, m = self.w, self.w.model
        pnt, vec = self.ray(x, y)
        gid = np.zeros(1, np.int32)
        with self.lock:
            dist = mujoco.mj_ray(m, w.data, pnt, vec, GROUPS_PICK, 1, -1, gid)
        if dist < 0 or gid[0] < 0:
            return None
        hit = pnt + vec * dist
        b = int(m.geom_bodyid[gid[0]])
        if b == 0:
            name = m.geom(int(gid[0])).name.lower()
            return ("black", None, hit) if ("tray" in name and "place" not in name) else None
        while b > 0:
            if b in w.lamp_body:
                return ("lamp", w.lamp_body[b], hit)
            if b == w.brown_id:
                return ("brown", None, hit)
            if b in w.black_bodies:
                return ("black", None, hit)
            b = int(m.body_parentid[b])
        return None

    # ------------------------------------------------------------------ mouse
    def on_hover(self, e):
        if self.mode or time.time() - self._hover_t < 0.04:
            return
        self._hover_t = time.time()
        h = None if self.running else self.pick(e.x, e.y)
        self.canvas.config(cursor="hand2" if h else "arrow")
        self.hud_extra = "" if h is None else (f"lamp {h[1]}" if h[0] == "lamp" else f"{h[0]} tray") + "  (drag to move)"

    def on_press(self, e):
        self.last = (e.x, e.y)
        h = None if self.running else self.pick(e.x, e.y)
        if h is None:
            self.mode = "orbit"
            return
        self.mode = "drag"
        kind, key, hit = h
        w = self.w
        if kind == "lamp":
            a = w.lamp_qadr[key]
            plane_z = hit[2] + LIFT
            p0 = self.plane_point(e.x, e.y, plane_z)
            if p0 is None:
                self.mode = "orbit"
                return
            self.drag = dict(kind="lamp", key=key, plane_z=plane_z, off=w.data.qpos[a:a + 2] - p0[:2],
                             z=float(w.data.qpos[a + 2]) + LIFT, target=None)
        else:
            cur = np.array(w.brown_xy if kind == "brown" else w.black_xy)
            self.drag = dict(kind=kind, plane_z=float(hit[2]), off=cur - hit[:2],
                             carry=self.lamps_on_tray(kind), target=None)
        self.canvas.config(cursor="fleur")

    def on_move(self, e):
        dx, dy = e.x - self.last[0], e.y - self.last[1]
        self.last = (e.x, e.y)
        if self.mode == "orbit":
            h = max(self.canvas.winfo_height(), 1)
            self.cam.azimuth -= dx / h * 180.0
            self.cam.elevation = float(np.clip(self.cam.elevation - dy / h * 180.0, -89.0, 89.0))
        elif self.mode == "drag" and self.drag:
            p = self.plane_point(e.x, e.y, self.drag["plane_z"])
            if p is None:
                return
            t = p[:2] + self.drag["off"]
            self.drag["target"] = t
            if self.drag["kind"] == "lamp":
                r, ang = pp.polar_from_pan(t, self.w.pan_xy)
                ok = pp.point_in_workspace(t, self.w.pan_xy)
                self.hud_extra = (f"lamp {self.drag['key']}  x={t[0]:.3f} y={t[1]:.3f}  r={r * 1000:.0f} mm  "
                                  f"angle={ang:+.0f} deg  -> {'in range' if ok else 'OUT OF RANGE'}")
            else:
                self.hud_extra = f"{self.drag['kind']} tray  x={t[0]:.3f}  y={t[1]:.3f}"

    def on_release(self, e):
        d, self.drag = self.drag, None
        was = self.mode
        self.mode = None
        self.canvas.config(cursor="arrow")
        self.hud_extra = ""
        if was != "drag" or d is None:
            return
        if d["kind"] == "black" and not self.w.black_live and d["target"] is not None:
            self.rebuild(black_xy=tuple(float(v) for v in d["target"]))
        self.sync_entries()
        self.report_layout()

    def on_press_pan(self, e):
        self.last = (e.x, e.y)
        self.mode = "pan"

    def on_move_pan(self, e):
        dx, dy = e.x - self.last[0], e.y - self.last[1]
        self.last = (e.x, e.y)
        _, _, right, up = self.cam_basis()
        s = self.cam.distance * 2.0 * np.tan(np.radians(self.w.model.vis.global_.fovy) / 2.0) / max(self.canvas.winfo_height(), 1)
        self.cam.lookat[:] = np.asarray(self.cam.lookat) - right * dx * s + up * dy * s

    def zoom(self, direction):
        self.cam.distance = float(np.clip(self.cam.distance * (1.1 ** direction), 0.2, 4.0))

    # ------------------------------------------------------------------ moving things (call with self.lock held)
    def lamps_on_tray(self, kind):
        w = self.w
        c = w.brown_xy if kind == "brown" else w.black_xy
        hx, hy = (pp.PLACE["half"],) * 2 if kind == "brown" else w.black_half
        out = []
        for i, a in w.lamp_qadr.items():
            x, y, z = w.data.qpos[a:a + 3]
            if abs(x - c[0]) < hx + 0.005 and abs(y - c[1]) < hy + 0.005 and z < 0.06:
                out.append(i)
        return out

    def move_tray(self, kind, new_xy, carry):
        w = self.w
        cur = np.array(w.brown_xy if kind == "brown" else w.black_xy)
        delta = np.asarray(new_xy, float) - cur
        for b in ([w.brown_id] if kind == "brown" else w.black_bodies):
            w.model.body_pos[b][:2] += delta
        for i in carry:
            a, da = w.lamp_qadr[i], w.lamp_dadr[i]
            w.data.qpos[a:a + 2] += delta
            w.data.qvel[da:da + 6] = 0.0
        new = (float(new_xy[0]), float(new_xy[1]))
        if kind == "brown":
            w.brown_xy = new
            pp.PLACE_CENTER_XY = new
        else:
            w.black_xy = new

    def apply_drag(self):  # runs inside the lock, before every mj_step
        d, w = self.drag, self.w
        if not d:
            return
        if d["kind"] == "lamp":
            i = d["key"]
            a, da = w.lamp_qadr[i], w.lamp_dadr[i]
            if d["target"] is not None:
                w.data.qpos[a:a + 2] = d["target"]
            w.data.qpos[a + 2] = d["z"]
            w.data.qpos[a + 3:a + 7] = w.lamp_quat0[i]
            w.data.qvel[da:da + 6] = 0.0
        elif d["target"] is not None and (d["kind"] == "brown" or w.black_live):
            self.move_tray(d["kind"], d["target"], d["carry"])

    def apply_entries(self):
        if self.running:
            return
        try:
            bx, by, rx, ry = (float(self.ent[k].get()) for k in ("bk_x", "bk_y", "br_x", "br_y"))
        except ValueError:
            self.log("[UI] tray centres must be numbers")
            return
        w = self.w
        with self.lock:
            self.move_tray("brown", (rx, ry), self.lamps_on_tray("brown"))
            if w.black_live:
                self.move_tray("black", (bx, by), self.lamps_on_tray("black"))
        if not w.black_live and np.hypot(bx - w.black_xy[0], by - w.black_xy[1]) > 1e-6:
            self.rebuild(black_xy=(bx, by))
        self.report_layout()

    def rebuild(self, black_xy=None, brown_xy=None):
        if self.running:
            return
        self.canvas.config(cursor="watch")
        self.update_idletasks()
        old = self.w
        try:
            self.w = World(self.scene, self.so101_dir, black_xy or old.black_xy, brown_xy or old.brown_xy,
                           self.lock, self.apply_drag)
        except Exception:
            self.w = old
            self.log(traceback.format_exc())
            return
        self.w.rob.speed = float(self.speed.get())
        self.close_renderer()
        self.sync_entries()
        self.t_last = time.time()
        self.canvas.config(cursor="arrow")

    def reset(self):
        if self.running:
            return
        self.rebuild()  # same tray positions, lamps back in the black tray, arm at home
        self.log("[UI] scene reset")
        self.report_layout()

    # ------------------------------------------------------------------ layout check
    def report_layout(self):
        w = self.w
        lines = []
        lamp_xy = [tuple(pp.lamp_body_pos(w.model, w.data, i)[:2]) for i in sorted(w.lamp_qadr)]
        ok = pp.check_layout(w.pan_xy, lamp_xy, pp.slot_positions(), w.black_xy, w.black_half,
                             w.brown_xy, (pp.PLACE["half"],) * 2,
                             log=lambda *a: lines.append(" ".join(str(x) for x in a)))
        if not ok:
            for ln in lines:
                if any(k in ln for k in ("OUT OF RANGE", "TOO CLOSE", "TOO ", "PROBLEM")):
                    self.log(ln)
        self.status.config(text="Layout: everything inside the working range" if ok else "Layout: PROBLEM - see log (red/yellow rings = limits)",
                           foreground="#1a7f37" if ok else "#c62828")
        return ok

    # ------------------------------------------------------------------ task
    def run_task(self):
        if self.running:
            return
        self.set_busy(True)
        w = self.w
        w.rob.abort = False
        threading.Thread(target=self._worker, args=(w, int(self.n_var.get())), daemon=True).start()

    def stop_task(self):
        if self.running:
            self.w.rob.abort = True

    def _worker(self, w: World, n: int):
        rob = w.rob
        try:
            lamps = {i: pp.lamp_body_pos(w.model, w.data, i) for i in w.lamp_qadr}
            bx, by = w.brown_xy
            h = pp.PLACE["half"]
            todo = [i for i, p in lamps.items() if not (abs(p[0] - bx) < h and abs(p[1] - by) < h)]  # not already in brown tray
            free = [s for s in pp.slot_positions() if not any(np.hypot(*(p[:2] - np.array(s))) < 0.02 for p in lamps.values())]
            order = sorted(todo, key=lambda i: np.hypot(*lamps[i][:2]))[: min(n, len(free))]  # nearest to the robot first
            slots = sorted(free, key=lambda s: -np.hypot(*s))[: len(order)]  # farthest pocket first
            if not order:
                self.log("[RUN] nothing to do (no lamp outside the brown tray / no free pocket)")
                return
            self.log(f"[RUN] lamps {order} -> {len(slots)} free pockets")
            tilt = pp.choose_tilt(w.kin, [lamps[i] for i in order], [(s[0], s[1], pp.PLACE["floor_z"]) for s in slots])
            self.log(f"[RUN] gripper tilt = {np.degrees(tilt):.0f} deg")
            rob.pace, rob.speed = True, float(self.speed.get())
            rob.resync()
            home_q = rob.home_q = rob.q_ref.copy()
            for idx, slot in zip(order, slots):
                run_lamp(rob, w, idx, slot, tilt, self.log)
            rob.move_joints(home_q, pp.G_OPEN)
            rob.hold(1.0)
            ok = pp.report(w.model, w.data, order, slots, log=self.log)
            self.log("[RESULT]", "SUCCESS: all lamps are in the brown tray pockets" if ok else "PROBLEM: see above")
        except Aborted:
            self.log("[RUN] stopped  (press Reset to start over)")
        except Exception as exc:
            self.log(f"[ERROR] {exc}")
            self.log(traceback.format_exc())
        finally:
            rob.pace = False
            self.q.put(("done", None))

    # ------------------------------------------------------------------ main loop + rendering
    def close_renderer(self):
        if self.renderer is not None:
            try:
                self.renderer.close()
            except Exception:
                pass
        self.renderer, self.rsize = None, (0, 0)

    def tick(self):
        t = time.time()
        try:
            self.drain()
            if not self.running:  # idle: advance physics in real time (holds the arm, lets dropped lamps settle)
                for _ in range(min(int((t - self.t_last) / self.w.rob.dt), 40)):
                    self.w.rob.step()
            self.t_last = t
            self.render()
        except Exception:
            if not self._err_shown:
                self._err_shown = True
                self.log(traceback.format_exc())
        self.after(8, self.tick)

    def render(self):
        now = time.time()
        want = (int(np.clip(self.canvas.winfo_width(), 200, MAX_W)), int(np.clip(self.canvas.winfo_height(), 200, MAX_H)))
        if want != self._want:
            self._want, self._want_t = want, now
        if self.renderer is None or (want != self.rsize and now - self._want_t > 0.25):
            self.close_renderer()
            self.renderer = mujoco.Renderer(self.w.model, height=self._want[1], width=self._want[0])
            self.rsize = self._want
            self.photo = None
        with self.lock:
            self.renderer.update_scene(self.w.data, camera=self.cam, scene_option=self.opt)
        px = self.renderer.render()
        wd, ht = self.rsize
        if HAVE_PIL:
            im = Image.fromarray(px)
            if self.photo is None:
                self.photo = ImageTk.PhotoImage(im)
            else:
                self.photo.paste(im)
        else:
            self.photo = tk.PhotoImage(data=f"P6 {wd} {ht} 255\n".encode() + px.tobytes(), format="PPM")
        self.canvas.itemconfig(self._img_item, image=self.photo)
        state = "RUNNING" if self.running else "idle"
        txt = f"[{state}]  LMB drag: lamp / tray / orbit   RMB drag: pan   wheel: zoom"
        if self.hud_extra:
            txt += "\n" + self.hud_extra
        self.canvas.itemconfig(self._hud, text=txt)
        self.canvas.itemconfig(self._hud_bg, text=txt)

    def on_close(self):
        self.w.rob.abort = True
        self.close_renderer()
        self.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4, help="how many lamps to move (1-4)")
    ap.add_argument("--zone-x", type=float, default=None, help="brown tray centre x (m)")
    ap.add_argument("--zone-y", type=float, default=None, help="brown tray centre y (m), negative = right")
    ap.add_argument("--tray-x", type=float, default=None, help="black tray centre x (m)")
    ap.add_argument("--tray-y", type=float, default=None, help="black tray centre y (m), positive = left")
    App(ap.parse_args()).mainloop()


if __name__ == "__main__":
    main()
