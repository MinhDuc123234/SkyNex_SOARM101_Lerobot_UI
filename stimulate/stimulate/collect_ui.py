"""
collect_ui.py  -  record LeRobot datasets in your MuJoCo pick & place sim, driven by a REAL SO-101 leader arm.

Put it in the SAME folder as  pick_place.py / pick_place_ui.py / test.py / so101/  and run:

    python collect_ui.py                       # then: Leader tab -> pick the COM port -> Connect (-> Calibrate)
    python collect_ui.py --port COM5 --leader-id my_leader --repo-id me/so101_lamps_sim --episodes 30
    python collect_ui.py --fake-leader         # no hardware: a scripted "leader" so you can try the whole UI

What it does (same loop as lerobot-record, but the "follower" is the simulated SO-101):
    leader (USB, Feetech)  ->  joint targets  ->  MuJoCo arm (PD + gravity compensation)  ->  cameras
    every 1/fps s:   observation.state (6) + action (6) + sim camera images (+ task text)  ->  LeRobotDataset

Dataset units are the same as a real SO-101 follower recorded with  use_degrees=True :
    shoulder_pan / shoulder_lift / elbow_flex / wrist_flex / wrist_roll  in degrees,   gripper in 0..100
    keys  "<joint>.pos",   action = leader reading,   observation.state = simulated follower, converted back.

Mouse (3D view):  left-drag lamp / tray = move it (not while recording),  left-drag empty = orbit,  right/middle = pan,
                  wheel = zoom.
Keys:  Space = start session / save & next / skip reset      Right = save & next      Left = re-record
       P = pause / resume      Esc = stop session            (ignored while a text box has the focus)

Install (once):   pip install "lerobot[dataset,feetech]"        (+ `pip install pillow` is optional, faster preview)
Nothing in pick_place.py / pick_place_ui.py has to change: this file imports pick_place_ui.World.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import queue
import shutil
import sys
import threading
import time
import traceback
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import mujoco
import numpy as np

try:
    from PIL import Image, ImageTk  # optional

    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False

import pick_place_ui as ui  # re-use World (scene + lamps + trays) and the pick_place module

pp = ui.pp
HERE = ui.HERE
SETTINGS_FILE = HERE / "collect_ui_settings.json"

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
FEATURE_NAMES = [f"{j}.pos" for j in JOINTS]
STALE_S = 0.5  # leader sample older than this = signal lost
DEFAULT_TASK = "Pick up the halogen lamps from the black tray and place them in the brown tray"
OVERLAY_OFF_GROUPS = [1, 0, 1, 0, 0, 0]  # geom groups shown in the RECORDED cameras (no floor rings / collision shapes)
WRIST_OFFSET_LOCAL = (0.0, 0.0, 0.0)  # wrist camera position, in the frame of the "gripper" body (m)  <- tune if needed


# =======================================================================================
#  small helpers
# =======================================================================================
def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_settings(d: dict) -> None:
    try:
        SETTINGS_FILE.write_text(json.dumps(d, indent=2), encoding="utf-8")
    except Exception:
        pass


def num(var, cast=float, default=0.0, lo=None):
    try:
        v = cast(var.get())
    except (ValueError, tk.TclError):
        v = default
    return v if lo is None else max(lo, v)


def to_photo(px: np.ndarray, photo=None, size=None):
    """uint8 HxWx3 -> Tk image (re-uses `photo` when the size is unchanged)."""
    h, w = px.shape[:2]
    if HAVE_PIL:
        im = Image.fromarray(px)
        if size and tuple(size) != (w, h):
            im = im.resize(tuple(size), Image.BILINEAR)
        if photo is not None and photo.width() == im.width and photo.height() == im.height:
            photo.paste(im)
            return photo
        return ImageTk.PhotoImage(im)
    if size and tuple(size) != (w, h):
        step = max(1, int(round(w / size[0])))
        px = px[::step, ::step]
        h, w = px.shape[:2]
    return tk.PhotoImage(data=f"P6 {w} {h} 255\n".encode() + np.ascontiguousarray(px).tobytes(), format="PPM")


def hf_home() -> Path:
    try:
        from lerobot.utils.constants import HF_LEROBOT_HOME

        return Path(HF_LEROBOT_HOME)
    except Exception:
        return Path(os.environ.get("HF_LEROBOT_HOME", Path.home() / ".cache" / "huggingface" / "lerobot"))


# =======================================================================================
#  leader units  <->  simulated joints
# =======================================================================================
class JointMap:
    """Leader reading (deg, gripper 0..100)  <->  sim joint (rad).
    q_deg = sign * leader + offset  for the 5 arm joints;  gripper: 0..100 -> [range_lo, range_hi] of the sim gripper joint.
    Identity (sign +1, offset 0) is right for the so101_new_calib URDF + LeRobot degrees mode; use the Mapping tab otherwise."""

    def __init__(self, model, sign=None, offset=None):
        self.m = model
        self.jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
        if min(self.jid) < 0:
            missing = [n for n, j in zip(JOINTS, self.jid) if j < 0]
            raise RuntimeError(f"joints not found in the model: {missing}")
        self.qadr = model.jnt_qposadr[self.jid].astype(int)
        self.dadr = model.jnt_dofadr[self.jid].astype(int)
        lim = model.jnt_limited[self.jid].astype(bool)
        rng = model.jnt_range[self.jid]
        self.lo = np.where(lim, rng[:, 0], -np.inf)
        self.hi = np.where(lim, rng[:, 1], np.inf)
        if not np.isfinite(self.lo[5]) or not np.isfinite(self.hi[5]) or self.hi[5] <= self.lo[5]:
            raise RuntimeError("the gripper joint has no range in the model")
        self.act = []
        for n, j in zip(JOINTS, self.jid):
            a = [i for i in range(model.nu) if int(model.actuator_trntype[i]) == int(mujoco.mjtTrn.mjTRN_JOINT)
                 and int(model.actuator_trnid[i, 0]) == j]
            if not a:
                raise RuntimeError(f"no actuator drives joint '{n}'")
            self.act.append(a[0])
        self.kp = model.actuator_gainprm[self.act, 0].astype(float)
        self.sign = np.ones(6) if sign is None else np.array(sign, float)
        self.offset = np.zeros(6) if offset is None else np.array(offset, float)

    def to_sim(self, a) -> np.ndarray:
        a = np.asarray(a, float)
        q = np.empty(6)
        q[:5] = np.radians(self.sign[:5] * a[:5] + self.offset[:5])
        g = 100.0 - a[5] if self.sign[5] < 0 else a[5]
        g = float(np.clip(g + self.offset[5], 0.0, 100.0))
        q[5] = self.lo[5] + (self.hi[5] - self.lo[5]) * g / 100.0
        return np.clip(q, self.lo, self.hi)

    def to_leader(self, q) -> np.ndarray:
        q = np.asarray(q, float)
        out = np.empty(6)
        out[:5] = self.sign[:5] * (np.degrees(q[:5]) - self.offset[:5])
        g = (q[5] - self.lo[5]) / (self.hi[5] - self.lo[5]) * 100.0 - self.offset[5]
        out[5] = 100.0 - g if self.sign[5] < 0 else g
        return out

    def state(self, data) -> np.ndarray:
        return self.to_leader(data.qpos[self.qadr]).astype(np.float32)

    def apply(self, data, q_tgt) -> None:
        """position targets + gravity compensation on the 5 arm joints (same as pick_place_ui.UIRobot.step)"""
        data.ctrl[self.act[:5]] = q_tgt[:5] + data.qfrc_bias[self.dadr[:5]] / self.kp[:5]
        data.ctrl[self.act[5]] = q_tgt[5]

    def snap(self, data, q) -> None:
        data.qpos[self.qadr] = q
        data.qvel[self.dadr] = 0.0
        mujoco.mj_forward(self.m, data)


# =======================================================================================
#  leaders
# =======================================================================================
class Cancelled(Exception):
    pass


class FakeLeader:
    """No hardware: slow sinusoidal motion, only to try the UI / pipeline."""

    name = "fake leader"
    calibrated = True

    def __init__(self):
        self.t0 = time.perf_counter()
        self.bus_lock = threading.Lock()

    def connect(self):
        pass

    def disconnect(self):
        pass

    def read(self) -> np.ndarray:
        t = time.perf_counter() - self.t0
        return np.array([25 * np.sin(0.6 * t), -20 + 15 * np.sin(0.4 * t), 25 + 15 * np.sin(0.5 * t),
                         10 * np.sin(0.7 * t), 20 * np.sin(0.3 * t), 50 + 45 * np.sin(1.1 * t)])


class HWLeader:
    """LeRobot SO-101 leader arm (Feetech STS3215 bus).  lerobot is imported lazily (it pulls in torch)."""

    def __init__(self, port: str, leader_id: str):
        self.port, self.id = port, leader_id
        self.name = f"SO-101 leader '{leader_id}' @ {port}"
        self.dev = None
        self.calibrated = False
        self.bus_lock = threading.Lock()

    def connect(self):
        try:
            from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig  # lerobot >= 0.5
        except ImportError:
            from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig  # older
        cfg = SO101LeaderConfig(port=self.port, id=self.id, use_degrees=True)
        dev = SO101Leader(cfg)
        dev.connect(calibrate=False)  # never opens a console prompt
        if not dev.is_calibrated and dev.calibration:  # a calibration file exists but the motors hold something else
            dev.bus.disable_torque()
            dev.bus.write_calibration(dev.calibration)
        self.dev = dev
        self.calibrated = bool(dev.is_calibrated)

    def disconnect(self):
        if self.dev is not None:
            try:
                with self.bus_lock:
                    self.dev.disconnect()
            except Exception:
                pass
            self.dev = None

    def read(self) -> np.ndarray:
        act = self.dev.get_action()
        return np.array([act[f"{j}.pos"] for j in JOINTS], float)

    # ---- the same procedure as SOLeader.calibrate() / bus.record_calibration(), but driven by GUI buttons
    def _position_mode(self):
        bus = self.dev.bus
        if hasattr(bus, "set_operating_mode"):
            bus.set_operating_mode("position")
        else:  # older lerobot
            from lerobot.motors.feetech import OperatingMode

            for m in bus.motors:
                bus.write("Operating_Mode", m, OperatingMode.POSITION.value)

    def calibrate(self, gui):
        from lerobot.motors.motors_bus import MotorCalibration

        dev = self.dev
        bus = dev.bus
        with self.bus_lock:  # the reader thread pauses while we own the bus
            old = dict(dev.calibration)
            try:
                bus.disable_torque()
                self._position_mode()
                gui.phase("mid")
                if not gui.wait_mid():
                    raise Cancelled()
                homing = bus.set_half_turn_homings()
                gui.phase("range")
                rec = [n for n in bus.motors if n != "wrist_roll"]  # wrist_roll = full turn, not recorded
                pos = bus.sync_read("Present_Position", rec, normalize=False, num_retry=5)
                mins, maxs = dict(pos), dict(pos)
                while not gui.range_done():
                    pos = bus.sync_read("Present_Position", rec, normalize=False, num_retry=5)
                    for n in rec:
                        mins[n], maxs[n] = min(mins[n], pos[n]), max(maxs[n], pos[n])
                    gui.table({n: (mins[n], pos[n], maxs[n]) for n in rec})
                    time.sleep(0.02)
                if gui.cancelled():
                    raise Cancelled()
                same = [n for n in rec if mins[n] == maxs[n]]
                if same:
                    raise ValueError(f"these joints did not move: {same}")
                cal = {}
                for n, m in bus.motors.items():
                    lo, hi = (0, 4095) if n == "wrist_roll" else (mins[n], maxs[n])
                    cal[n] = MotorCalibration(id=m.id, drive_mode=0, homing_offset=int(homing[n]),
                                              range_min=int(lo), range_max=int(hi))
                bus.write_calibration(cal)
                dev.calibration = cal
                dev._save_calibration()
                dev.configure()
                self.calibrated = bool(dev.is_calibrated)
            except BaseException:
                try:  # put the previous calibration back
                    if old:
                        bus.write_calibration(old)
                        dev.calibration = old
                except Exception:
                    pass
                raise


class LeaderReader(threading.Thread):
    """Reads the leader as fast as it can; the UI thread only picks up the latest sample (never blocks on serial)."""

    def __init__(self, leader, hz=200.0):
        super().__init__(daemon=True)
        self.leader, self.hz = leader, hz
        self.stop_ev = threading.Event()
        self._lock = threading.Lock()
        self._a, self._t = None, 0.0
        self.err, self.rate, self.glitches = None, 0.0, 0

    def get(self):
        with self._lock:
            return (None if self._a is None else self._a.copy()), self._t

    def run(self):
        prev, bad, n, t_rate = None, 0, 0, time.perf_counter()
        while not self.stop_ev.is_set():
            t0 = time.perf_counter()
            if not self.leader.bus_lock.acquire(timeout=0.1):
                continue  # calibration owns the bus
            try:
                a = self.leader.read()
                if prev is not None and np.max(np.abs(a - prev)) > 60.0 and bad < 3:  # corrupted packet, not a real move
                    bad += 1
                    self.glitches += 1
                    continue
                bad, prev = 0, a
                with self._lock:
                    self._a, self._t = a, time.perf_counter()
                self.err = None
                n += 1
            except Exception as exc:
                self.err = f"{type(exc).__name__}: {exc}"
                time.sleep(0.05)
            finally:
                self.leader.bus_lock.release()
            now = time.perf_counter()
            if now - t_rate > 1.0:
                self.rate, n, t_rate = n / (now - t_rate), 0, now
            rest = 1.0 / self.hz - (now - t0)
            if rest > 0:
                time.sleep(rest)

    def stop(self):
        self.stop_ev.set()
        self.join(timeout=1.0)


# =======================================================================================
#  cameras (rendered offscreen from the sim; these are the images that go into the dataset)
# =======================================================================================
class GLView:
    """ONE mujoco.Renderer (= one OpenGL context) used at several image sizes: the 3D window and every recorded camera
    share it.  (Several contexts + re-creating one on every window resize gave black camera images on some Windows GPUs.)"""

    def __init__(self, model, max_w, max_h):
        self.r = mujoco.Renderer(model, height=max_h, width=max_w)
        self.max_w, self.max_h = max_w, max_h

    def render(self, data, camera, option, w, h, scene_hook=None):
        r = self.r
        w, h = min(int(w), self.max_w), min(int(h), self.max_h)
        r._width, r._height = w, h  # the framebuffer is max_w x max_h; render / read back only the w x h corner
        r._rect = mujoco.MjrRect(0, 0, w, h)
        r.update_scene(data, camera=camera, scene_option=option)
        if scene_hook is not None:
            scene_hook(r.scene)
        return r.render()

    def close(self):
        try:
            self.r.close()
        except Exception:
            pass


class CamRig:
    def __init__(self, model, w, names, width, height, black_xy, brown_xy, wrist_roll_deg=0.0, log=print):
        self.m, self.world, self.names = model, w, list(names)
        self.width, self.height, self.log = width, height, log
        self.dark = 0
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = OVERLAY_OFF_GROUPS
        self.opt.sitegroup[:] = 0
        cx, cy = 0.5 * (black_xy[0] + brown_xy[0]), 0.5 * (black_xy[1] + brown_xy[1])
        span = max(0.3, abs(black_xy[1] - brown_xy[1]), abs(black_xy[0] - brown_xy[0]))
        d_side = 0.4 + 0.8 * span
        self.free = {  # name: (lookat, distance, azimuth, elevation)   camera position = lookat - distance * (view direction)
            "top": ([cx, cy, 0.0], max(0.65, 0.5 + 0.8 * span), 180.0, -89.0),  # straight down
            "side": ([cx, cy, 0.04], d_side, -90.0, -30.0),  # from the +y side (black-tray side), looking toward -y
            "opposite": ([cx, cy, 0.04], d_side, 90.0, -30.0),  # from the -y side (brown-tray side), looking toward +y
            "front": ([cx, cy, 0.03], 0.55 + 0.9 * span, 180.0, -38.0),  # from +x, looking at the robot
        }
        self.cams = {}
        for n in self.names:
            if n in self.free:
                c = mujoco.MjvCamera()
                look, dist, az, el = self.free[n]
                c.lookat[:] = look
                c.distance, c.azimuth, c.elevation = dist, az, el
                self.cams[n] = c
            elif n == "wrist":
                self._init_wrist(wrist_roll_deg)
            else:
                raise ValueError(f"unknown camera '{n}' (use: top, side, opposite, front, wrist)")
        self.names = [n for n in self.names if n in self.cams or n == "wrist"]

    def _init_wrist(self, roll_deg):
        m = self.m
        cand = [b for b in range(1, m.nbody) if "gripper" in m.body(b).name.lower() and "jaw" not in m.body(b).name.lower()
                and "moving" not in m.body(b).name.lower()]
        exact = [b for b in cand if m.body(b).name.lower() == "gripper"]
        self.wrist_body = (exact or cand or [None])[0]
        if self.wrist_body is None:
            self.log("[CAM] no 'gripper' body found -> wrist camera disabled")
            self.names = [n for n in self.names if n != "wrist"]
            return
        self.wrist_roll = np.radians(roll_deg)
        self.wrist_axis = None
        self.cams["wrist"] = mujoco.MjvCamera()  # placeholder; the pose is written into the scene after update_scene

    def _wrist_pose(self, data):
        b = self.wrist_body
        R = data.xmat[b].reshape(3, 3)
        pos = data.xpos[b] + R @ np.array(WRIST_OFFSET_LOCAL)
        try:
            tip = np.asarray(self.world.rob.pinch()[0], float)
        except Exception:
            tip = data.xpos[b] + R[:, 2] * 0.1
        fwd = tip - pos
        fwd = fwd / max(np.linalg.norm(fwd), 1e-9)
        if self.wrist_axis is None:  # body axis most perpendicular to the viewing direction -> "up"
            self.wrist_axis = int(np.argmin(np.abs(R.T @ fwd)))
        up = R[:, self.wrist_axis]
        up = up - fwd * (up @ fwd)
        up = up / max(np.linalg.norm(up), 1e-9)
        c, s = np.cos(self.wrist_roll), np.sin(self.wrist_roll)  # roll about the viewing axis
        up = up * c + np.cross(fwd, up) * s + fwd * (fwd @ up) * (1 - c)
        return pos, fwd, up

    def render(self, data, gl) -> dict:
        out = {}
        for n in self.names:
            hook = None
            if n == "wrist":
                pos, fwd, up = self._wrist_pose(data)

                def hook(scn, pos=pos, fwd=fwd, up=up):
                    for k in range(2):  # both "eyes" of the scene
                        scn.camera[k].pos[:] = pos
                        scn.camera[k].forward[:] = fwd
                        scn.camera[k].up[:] = up
            out[n] = gl.render(data, self.cams[n], self.opt, self.width, self.height, hook)
        if out and max(int(im.max()) for im in out.values()) == 0:
            self.dark += 1
            if self.dark == 30:
                self.log("[CAM] the recorded cameras have been completely black for 30 frames - tell me your GPU / OS")
        else:
            self.dark = 0
        return out


# =======================================================================================
#  dataset + episode state machine  (UI independent)
# =======================================================================================
@dataclass
class SessionCfg:
    repo_id: str
    root: str | None
    task: str
    fps: int
    n_episodes: int
    episode_time: float
    reset_time: float
    cams: dict = field(default_factory=dict)  # name -> (height, width)
    use_videos: bool = True
    auto_reset: bool = True
    push: bool = False
    robot_type: str = "so101_follower"
    streaming: bool = False


def open_dataset(cfg: SessionCfg, log=print):
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:  # old layout
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = Path(cfg.root).expanduser() if cfg.root else hf_home() / cfg.repo_id
    cam_dtype = "video" if cfg.use_videos else "image"
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": FEATURE_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": FEATURE_NAMES},
    }
    for n, (h, w) in cfg.cams.items():
        features[f"observation.images.{n}"] = {"dtype": cam_dtype, "shape": (h, w, 3), "names": ["height", "width", "channels"]}

    def only(fn, kw):  # keep the kwargs this lerobot version knows
        ok = set(inspect.signature(fn).parameters)
        return {k: v for k, v in kw.items() if k in ok}

    threads = 0 if cfg.streaming else 4 * max(1, len(cfg.cams))
    if (root / "meta" / "info.json").exists():
        if hasattr(LeRobotDataset, "resume"):
            ds = LeRobotDataset.resume(cfg.repo_id, root=root, **only(LeRobotDataset.resume, dict(
                image_writer_threads=threads, streaming_encoding=cfg.streaming)))
        else:  # lerobot <= 0.3
            ds = LeRobotDataset(cfg.repo_id, root=root)
            if threads:
                ds.start_image_writer(num_processes=0, num_threads=threads)
        old = ds.meta.features
        if int(ds.meta.fps) != int(cfg.fps):
            raise RuntimeError(f"dataset at {root} was recorded at {ds.meta.fps} fps (this session: {cfg.fps})")
        for k, v in features.items():
            if k not in old or tuple(old[k]["shape"]) != tuple(v["shape"]):
                raise RuntimeError(f"dataset at {root} has no matching feature '{k}' (cameras / image size changed?)")
        log(f"[DATA] resuming {cfg.repo_id}: {ds.meta.total_episodes} episodes already in {root}")
        return ds
    if root.exists():
        if any(root.iterdir()):
            raise RuntimeError(f"{root} exists, is not empty and is not a LeRobot dataset")
        root.rmdir()  # LeRobotDataset.create() wants to make the folder itself
    ds = LeRobotDataset.create(cfg.repo_id, cfg.fps, root=root, robot_type=cfg.robot_type, features=features,
                               use_videos=cfg.use_videos, **only(LeRobotDataset.create, dict(
                                   image_writer_threads=threads, streaming_encoding=cfg.streaming)))
    log(f"[DATA] new dataset {cfg.repo_id} -> {root}")
    return ds


class Session:
    """Episode loop of lerobot-record:   RECORDING -> RESET -> (save) -> RECORDING ... -> DONE
    with pause, re-record (also during the reset period, before the episode is written), skip and stop."""

    IDLE, REC, PAUSED, RESET, SAVING, DONE = "idle", "recording", "paused", "reset", "saving", "done"

    def __init__(self, log, reset_scene):
        self.log, self.reset_scene = log, reset_scene
        self.state = self.IDLE
        self.cfg = None
        self.ds = None
        self.n_done = self.frames = 0
        self.pending = self.closing = False
        self.worker = None
        self.then = None
        self.t_reset0 = 0.0
        self.reset_applied = False
        self.rec_wall = 0.0
        self._last = 0.0
        self.max_frames = 1
        self.ep_index = 0
        self.summary = ""
        self.err = None

    # ---- queries
    @property
    def active(self):
        return self.state in (self.REC, self.PAUSED, self.RESET, self.SAVING)

    @property
    def recording(self):
        return self.state == self.REC

    def reset_left(self):
        return max(0.0, self.cfg.reset_time - (time.perf_counter() - self.t_reset0)) if self.cfg else 0.0

    # ---- control
    def start(self, cfg: SessionCfg) -> bool:
        if self.active:
            return False
        try:
            self.ds = open_dataset(cfg, self.log)
        except Exception as exc:
            self.log(f"[DATA] cannot open dataset: {exc}")
            self.log(traceback.format_exc())
            self.ds = None
            return False
        self.cfg = cfg
        self.max_frames = max(1, int(round(cfg.episode_time * cfg.fps)))
        self.n_done, self.pending, self.closing = 0, False, False
        self.ep_index = int(self.ds.meta.total_episodes)
        self.summary = ""
        if cfg.auto_reset:
            self.reset_scene()
        self._begin()
        return True

    def _begin(self):
        self.state = self.REC
        self.frames, self.rec_wall = 0, 0.0
        self._last = time.perf_counter()
        self.log(f"[REC] episode {self.ep_index}  ({self.n_done + 1}/{self.cfg.n_episodes})  -  Space/Right = save & next,  Left = re-record,  P = pause")

    def add_frame(self, state, action, images):
        f = {"observation.state": np.asarray(state, np.float32), "action": np.asarray(action, np.float32), "task": self.cfg.task}
        for n, im in images.items():
            f[f"observation.images.{n}"] = im
        self.ds.add_frame(f)
        self.frames += 1

    def pause(self):
        if self.state == self.REC:
            self.state = self.PAUSED
            self.log("[REC] paused (frames are not recorded; the follower keeps following the leader)")
        elif self.state == self.PAUSED:
            self.state = self.REC
            self._last = time.perf_counter()
            self.log("[REC] resumed")

    def next(self):
        """Space / Right arrow"""
        if self.state in (self.REC, self.PAUSED):
            self._end_episode(early=True)
        elif self.state == self.RESET:
            self._leave_reset()

    def rerecord(self):
        if self.state in (self.REC, self.PAUSED):
            self._discard()
            self.log(f"[REC] episode {self.ep_index} discarded -> reset, then record it again")
        elif self.state == self.RESET and self.pending:
            self._discard()
            self.log(f"[REC] episode {self.ep_index} (just recorded) discarded -> reset, then record it again")
        else:
            return
        self.state = self.RESET
        self.pending = False
        self.t_reset0, self.reset_applied = time.perf_counter(), False

    def stop(self, save_partial=False):
        if not self.active:
            return
        self.closing = True
        if self.state in (self.REC, self.PAUSED):
            if save_partial and self.frames > 0:
                self.pending = True
                self._save("finalize")
            else:
                self._discard()
                self._finalize()
        elif self.state == self.RESET:
            if self.pending:
                self._save("finalize")
            else:
                self._finalize()
        # SAVING: the running worker is followed by finalize (self.closing)

    # ---- internals
    def _discard(self):
        if self.frames > 0:
            try:
                self.ds.clear_episode_buffer()
            except Exception as exc:
                self.log(f"[DATA] clear_episode_buffer: {exc}")
        self.frames = 0

    def _end_episode(self, early=False):
        if self.frames == 0:
            self.log("[REC] empty episode ignored")
            self.state = self.RESET
            self.t_reset0, self.reset_applied, self.pending = time.perf_counter(), False, False
            return
        fps_real = self.frames / max(self.rec_wall, 1e-6)
        msg = f"[REC] episode {self.ep_index}: {self.frames} frames = {self.frames / self.cfg.fps:.1f} s, recorded at {fps_real:.1f} fps"
        if fps_real < 0.93 * self.cfg.fps:
            msg += f"   <-- below {self.cfg.fps} fps: lower --fps / --cam-size or close other programs (timestamps assume {self.cfg.fps} fps)"
        self.log(msg)
        self.pending = True
        if self.n_done + 1 >= self.cfg.n_episodes:  # last one: no reset period
            self.closing = True
            self._save("finalize")
        else:
            self.state = self.RESET
            self.t_reset0, self.reset_applied = time.perf_counter(), False
            self.log(f"[RESET] {self.cfg.reset_time:.0f} s to reset the scene  (Space = skip,  Left = discard the episode just recorded)")

    def _leave_reset(self):
        if self.cfg.auto_reset and not self.reset_applied:
            self.reset_scene()
            self.reset_applied = True
        if self.pending:
            self._save("next")
        else:
            self._begin()

    def _save(self, then):
        self.state, self.then = self.SAVING, then
        self.log(f"[DATA] saving episode {self.ep_index} ...")

        def work():
            try:
                self.ds.save_episode()
                self.err = None
            except Exception:
                self.err = traceback.format_exc()

        self.err = None
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _finalize(self):
        self.state, self.then = self.SAVING, "done"
        self.log("[DATA] finalizing dataset ...")

        def work():
            try:
                self.ds.finalize()
                if self.cfg.push and self.ds.meta.total_episodes > 0:
                    self.log("[DATA] pushing to the Hugging Face hub ...")
                    self.ds.push_to_hub()
                self.err = None
            except Exception:
                self.err = traceback.format_exc()

        self.err = None
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def tick(self, now):
        s = self.state
        if s == self.REC:
            self.rec_wall += now - self._last
            self._last = now
            if self.frames >= self.max_frames:
                self._end_episode()
        elif s == self.RESET:
            el = now - self.t_reset0
            if self.cfg.auto_reset and not self.reset_applied and el >= self.cfg.reset_time - min(1.0, 0.5 * self.cfg.reset_time):
                self.reset_scene()  # lamps jump back into the black tray 1 s before the next episode starts
                self.reset_applied = True
            if el >= self.cfg.reset_time:
                self._leave_reset()
        elif s == self.SAVING and self.worker is not None and not self.worker.is_alive():
            self.worker = None
            if self.err:
                self.log("[DATA] ERROR:\n" + self.err)
            if self.then == "next":
                if not self.err:
                    self.n_done += 1
                    self.ep_index = int(self.ds.meta.total_episodes)
                self.pending = False
                if self.closing:
                    self._finalize()
                else:
                    self._begin()
            elif self.then == "finalize":
                if not self.err:
                    self.n_done += 1
                    self.ep_index = int(self.ds.meta.total_episodes)
                self.pending = False
                self._finalize()
            else:  # "done"
                total = int(self.ds.meta.total_episodes) if self.ds is not None else 0
                self.summary = f"{self.n_done} episode(s) saved this session, {total} in the dataset"
                self.log(f"[DONE] {self.summary}   ->  {self.ds.root if self.ds is not None else ''}")
                self.state = self.DONE
                self.ds = None

    def wait_idle(self, timeout=120.0):
        t0 = time.time()
        while self.state == self.SAVING and time.time() - t0 < timeout:
            self.tick(time.perf_counter())
            time.sleep(0.05)


# =======================================================================================
#  calibration dialog (GUI version of `lerobot-calibrate --teleop.type=so101_leader`)
# =======================================================================================
class CalibDialog(tk.Toplevel):
    TEXT = {
        "mid": "Step 1 / 2\n\nMove every joint of the LEADER to the middle of its range of motion (arm bent in an 'L', "
               "gripper half open, wrist straight), hold it there, then click the button.",
        "range": "Step 2 / 2\n\nMove every joint (except wrist roll) slowly through its ENTIRE range of motion, one after the "
                 "other, up to both ends.  The table shows the recorded minimum / maximum.  Click 'Finish' when all joints "
                 "have been moved.",
        "done": "Calibration saved.  You can close this window.",
    }

    def __init__(self, app, leader, on_done):
        super().__init__(app)
        self.title("Calibrate leader arm")
        self.transient(app)
        self.resizable(False, False)
        self.leader, self.on_done = leader, on_done
        self.q = queue.Queue()
        self.ev_mid, self.ev_fin, self.ev_cancel = threading.Event(), threading.Event(), threading.Event()
        self.lbl = ttk.Label(self, text="Preparing ...", wraplength=470, justify="left", padding=10)
        self.lbl.pack(fill="x")
        self.tree = ttk.Treeview(self, columns=("min", "pos", "max"), height=5)
        for c, t in (("#0", "joint"), ("min", "min"), ("pos", "position"), ("max", "max")):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=130 if c == "#0" else 100, anchor="w" if c == "#0" else "e")
        self.tree.pack(padx=10, pady=4)
        for j in JOINTS[:4] + ["gripper"]:
            self.tree.insert("", "end", iid=j, text=j, values=("", "", ""))
        bar = ttk.Frame(self, padding=10)
        bar.pack(fill="x")
        self.btn = ttk.Button(bar, text="Set middle position", command=self.on_btn, state="disabled", takefocus=False)
        self.btn.pack(side="left")
        ttk.Button(bar, text="Cancel", command=self.on_cancel, takefocus=False).pack(side="right")
        self.protocol("WM_DELETE_WINDOW", self.on_cancel)
        self.phase_now = None
        threading.Thread(target=self.work, daemon=True).start()
        self.after(50, self.poll)

    # ---- object handed to HWLeader.calibrate (runs in the worker thread)
    def phase(self, p):
        self.q.put(("phase", p))

    def wait_mid(self):
        while not self.ev_mid.is_set():
            if self.ev_cancel.is_set():
                return False
            time.sleep(0.05)
        return True

    def range_done(self):
        return self.ev_fin.is_set() or self.ev_cancel.is_set()

    def cancelled(self):
        return self.ev_cancel.is_set()

    def table(self, d):
        self.q.put(("table", d))

    def work(self):
        try:
            self.leader.calibrate(self)
            self.q.put(("phase", "done"))
        except Cancelled:
            self.q.put(("closed", None))
        except BaseException as exc:
            self.q.put(("error", f"{type(exc).__name__}: {exc}"))

    def on_btn(self):
        if self.phase_now == "mid":
            self.ev_mid.set()
            self.btn.config(state="disabled")
        elif self.phase_now == "range":
            self.ev_fin.set()
            self.btn.config(state="disabled")
        elif self.phase_now == "done":
            self.destroy()

    def on_cancel(self):
        self.ev_cancel.set()
        if self.phase_now in ("done", "error"):
            self.destroy()

    def poll(self):
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "phase":
                    self.phase_now = val
                    self.lbl.config(text=self.TEXT[val])
                    self.btn.config(state="normal", text={"mid": "Set middle position", "range": "Finish",
                                                          "done": "Close"}[val])
                    if val == "done":
                        self.on_done(True)
                elif kind == "table":
                    for j, (lo, pos, hi) in val.items():
                        if self.tree.exists(j):
                            self.tree.item(j, values=(lo, pos, hi))
                elif kind == "error":
                    self.phase_now = "error"
                    self.lbl.config(text=f"Calibration failed:\n{val}\n\nThe previous calibration was restored.")
                    self.btn.config(state="disabled")
                    self.on_done(False)
                elif kind == "closed":
                    self.on_done(False)
                    self.destroy()
                    return
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(50, self.poll)


# =======================================================================================
#  main window
# =======================================================================================
class App(tk.Tk):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.S = load_settings()
        self.title("SO-101 sim  -  teleoperation data collection")
        self.geometry("1540x900")
        self.minsize(1100, 640)
        self.fps = int(args.fps)
        self.period = 1.0 / self.fps
        self.scene = pp.load_scene_module()
        self.so101_dir = self.scene.locate_so101_dir(HERE, preferred=Path("so101"))
        self.lock = threading.RLock()
        self.msgq: queue.Queue = queue.Queue()
        self.drag, self.mode, self.last = None, None, (0, 0)
        self.hud_extra = ""
        self.gl, self.rsize = None, (0, 0)
        self._want, self._want_t = (0, 0), 0.0
        self.photo, self._img_item = None, None
        self.ms = dict(phys=0.0, cam=0.0, disp=0.0)
        self._hover_t = 0.0
        self._err_shown = False
        self.leader, self.reader, self.connecting = None, None, False
        self.last_imgs, self.tile_photo = {}, {}
        self.tick_n, self.fps_meas, self._t_prev = 0, float(self.fps), time.perf_counter()
        self._sig = None
        self.cam_w, self.cam_h = args.cam_size
        if self.cam_w > ui.MAX_W or self.cam_h > ui.MAX_H:
            raise SystemExit(f"--cam-size must be <= {ui.MAX_W}x{ui.MAX_H}")
        self.cam_names = [c.strip() for c in args.cams.split(",") if c.strip()]

        black = (self.scene.TRAY_CENTER_XY[0] if args.tray_x is None else args.tray_x,
                 self.scene.TRAY_CENTER_XY[1] if args.tray_y is None else args.tray_y)
        brown = (args.zone_x if args.zone_x is not None else pp.PLACE_CENTER_XY[0],
                 args.zone_y if args.zone_y is not None else pp.PLACE_CENTER_XY[1])
        pp.LAMP_LOOK = args.lamp_look  # read by pick_place.build_model() -> lamp_glass.apply()
        self.w = ui.World(self.scene, self.so101_dir, black, brown, self.lock, self.apply_drag)
        self.jmap = None
        self.camrig = None
        self.setup_world(first=True)

        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.reset_camera()
        self.session = Session(self.log, self.reset_lamps)

        self.build_ui()
        self.apply_view()
        self.log(f"[UI] cameras: {', '.join(self.camrig.names)}  {self.cam_w}x{self.cam_h}   fps {self.fps}   physics {self.n_sub} x {self.w.model.opt.timestep * 1000:.3f} ms per frame")
        threading.Thread(target=self.warm_imports, daemon=True).start()
        if args.fake_leader:
            self.v_port.set("fake")
            self.after(300, self.on_connect)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.next_t = time.perf_counter()
        self.after(30, self.loop)

    # ------------------------------------------------------------------ world
    def setup_world(self, first=False):
        w, m = self.w, self.w.model
        self.n_sub = max(1, int(round(1.0 / (self.fps * m.opt.timestep))))
        m.opt.timestep = 1.0 / (self.fps * self.n_sub)  # exactly 1/fps of sim time per recorded frame
        old = self.jmap
        sign = old.sign if old else self.S.get("sign")
        off = old.offset if old else self.S.get("offset")
        self.jmap = JointMap(m, sign, off)
        self.rest_q = w.data.qpos[self.jmap.qadr].copy()
        self.q_tgt = self.rest_q.copy()
        self.lamp_home = {i: w.data.qpos[a:a + 7].copy() for i, a in w.lamp_qadr.items()}
        self.lamp_home_black = np.array(w.black_xy)
        self.camrig = CamRig(m, w, self.cam_names, self.cam_w, self.cam_h, w.black_xy, w.brown_xy,
                             self.args.wrist_roll, self.log)
        self.close_renderer()
        self.check_lamp_look()

    def check_lamp_look(self):
        """Is the glass look really inside the model that is being simulated / recorded?"""
        m = self.w.model
        n = sum(1 for g in range(m.ngeom) if "_glass" in (m.geom(g).name or ""))
        look = getattr(pp, "LAMP_LOOK", "solid")
        if look == "solid":
            self.log("[LAMP] look = solid (original lamps)")
        elif n:
            self.log(f"[LAMP] look '{look}' active: {n} glass geoms in the model (the recorded cameras see them too)")
        else:
            self.log(f"[LAMP] WARNING: look '{look}' requested but the model has no glass geoms. Is lamp_glass.py in this folder, "
                     "and does pick_place_ui.World build its model with pick_place.build_model()? (see the [WARN] lines above)")

    def reset_camera(self):
        self.cam.lookat[:] = [0.15, 0.0, 0.05]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 1.0, 150.0, -35.0

    def reset_lamps(self):
        """soft reset: every lamp back to its pocket in the black tray (relative to where the tray is now)"""
        w = self.w
        with self.lock:
            for i, a in w.lamp_qadr.items():
                h = self.lamp_home[i]
                w.data.qpos[a:a + 2] = h[:2] - self.lamp_home_black + np.array(w.black_xy)
                w.data.qpos[a + 2] = h[2] + 0.002
                w.data.qpos[a + 3:a + 7] = h[3:7]
                w.data.qvel[w.lamp_dadr[i]:w.lamp_dadr[i] + 6] = 0.0
            mujoco.mj_forward(w.model, w.data)
        self.log("[SCENE] lamps reset to the black tray")

    def btn_reset_lamps(self):
        if self.can_edit():
            self.reset_lamps()

    def hard_reset(self, black_xy=None, brown_xy=None):
        if self.session.state in (Session.REC, Session.PAUSED):
            return
        self.canvas.config(cursor="watch")
        self.update_idletasks()
        old = self.w
        try:
            self.w = ui.World(self.scene, self.so101_dir, black_xy or old.black_xy, brown_xy or old.brown_xy,
                              self.lock, self.apply_drag)
        except Exception:
            self.w = old
            self.log(traceback.format_exc())
            self.canvas.config(cursor="arrow")
            return
        self.setup_world()
        self.snap_to_leader()
        self.sync_entries()
        self.canvas.config(cursor="arrow")

    def snap_to_leader(self):
        if self.reader is None:
            return
        a, _ = self.reader.get()
        if a is not None:
            self.q_tgt = self.jmap.to_sim(a)
            with self.lock:
                self.jmap.snap(self.w.data, self.q_tgt)

    def warm_imports(self):
        try:
            import lerobot  # noqa: F401
            from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: F401

            self.log(f"[LEROBOT] ready (version {getattr(lerobot, '__version__', '?')})")
        except Exception as exc:
            self.log(f"[LEROBOT] import failed: {exc}\n          pip install \"lerobot[dataset,feetech]\"")

    # ------------------------------------------------------------------ UI
    def build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        left = ttk.Frame(self)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(left, bg="#202020", highlightthickness=0, cursor="arrow")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        c = self.canvas
        self._img_item = c.create_image(0, 0, anchor="nw")
        self._banner_bg = c.create_text(13, 13, anchor="nw", fill="black", font=("Segoe UI", 15, "bold"), text="")
        self._banner = c.create_text(12, 12, anchor="nw", fill="#c7c7cc", font=("Segoe UI", 15, "bold"), text="")
        self._hud_bg = c.create_text(13, 45, anchor="nw", fill="black", font=("Consolas", 10), text="")
        self._hud = c.create_text(12, 44, anchor="nw", fill="#f2f2f2", font=("Consolas", 10), text="")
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
        for key, fn in (("<space>", self.k_space), ("<Right>", self.k_next), ("<Left>", self.k_rerecord),
                        ("<Key-p>", self.k_pause), ("<Escape>", self.k_stop)):
            self.bind(key, fn)

        # Preview overlays are display-only; last_imgs stays raw.
        strip = ttk.Frame(left)
        strip.grid(row=1, column=0, sticky="ew")
        self.camera_strip = strip
        th = 168
        tw = int(round(th * self.cam_w / self.cam_h))
        self.tile_size = (tw, th)
        self.camera_windows = {}
        self.rotated_views = set()
        self.tiles = {}
        for n in self.camrig.names:
            f = ttk.Frame(strip, padding=2)
            f.pack(side="left")
            cv = tk.Canvas(f, width=tw, height=th, bg="#101010", highlightthickness=3, highlightbackground="#303030")
            cv.pack()
            item = cv.create_image(0, 0, anchor="nw")
            cv.create_text(6, 4, anchor="nw", text=f"observation.images.{n}", fill="#dddddd", font=("Consolas", 9))
            self.tiles[n] = (cv, item)
            cv.configure(cursor="hand2")
            cv.bind("<Enter>", lambda e: e.widget.configure(highlightbackground="#35d5bd"))
            cv.bind("<Leave>", lambda e: e.widget.configure(highlightbackground="#303030"))
            cv.bind("<Button-1>", lambda e, camera=n: self.open_camera(camera))

        right = ttk.Frame(self, padding=6)
        right.grid(row=0, column=1, sticky="ns")
        right.rowconfigure(1, weight=1)
        nb = ttk.Notebook(right)
        nb.grid(row=0, column=0, sticky="ew")
        self.build_leader_tab(nb)
        self.build_record_tab(nb)
        self.build_mapping_tab(nb)
        self.build_scene_tab(nb)
        lf = ttk.LabelFrame(right, text="Log", padding=4)
        self.log_panel = lf
        lf.grid(row=1, column=0, sticky="nsew", pady=(6, 0))
        lf.rowconfigure(0, weight=1)
        lf.columnconfigure(0, weight=1)
        self.txt = tk.Text(lf, width=52, height=12, wrap="word", state="disabled", font=("Consolas", 9))
        sb = ttk.Scrollbar(lf, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        self.txt.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")

    def build_leader_tab(self, nb):
        t = ttk.Frame(nb, padding=8)
        nb.add(t, text="1  Leader")
        ttk.Label(t, text="Serial port").grid(row=0, column=0, sticky="w")
        self.v_port = tk.StringVar(value=self.args.port or self.S.get("port", ""))
        self.cb_port = ttk.Combobox(t, textvariable=self.v_port, width=22)
        self.cb_port.grid(row=0, column=1, sticky="ew", padx=3)
        ttk.Button(t, text="Refresh", width=8, command=self.refresh_ports, takefocus=False).grid(row=0, column=2)
        ttk.Label(t, text="Leader id").grid(row=1, column=0, sticky="w", pady=3)
        self.v_lid = tk.StringVar(value=self.args.leader_id or self.S.get("leader_id", "my_leader"))
        ttk.Entry(t, textvariable=self.v_lid, width=24).grid(row=1, column=1, sticky="ew", padx=3)
        bar = ttk.Frame(t)
        bar.grid(row=2, column=0, columnspan=3, sticky="ew", pady=4)
        self.btn_conn = ttk.Button(bar, text="Connect", command=self.on_connect, takefocus=False)
        self.btn_disc = ttk.Button(bar, text="Disconnect", command=self.on_disconnect, takefocus=False)
        self.btn_cal = ttk.Button(bar, text="Calibrate ...", command=self.on_calibrate, takefocus=False)
        for b in (self.btn_conn, self.btn_disc, self.btn_cal):
            b.pack(side="left", padx=2)
        self.lbl_leader = ttk.Label(t, text="not connected", wraplength=340, justify="left")
        self.lbl_leader.grid(row=3, column=0, columnspan=3, sticky="w")
        ttk.Label(t, text="type  fake  as port for a scripted demo leader (no hardware)", foreground="#777").grid(
            row=4, column=0, columnspan=3, sticky="w")
        cols = ("leader", "target", "sim")
        self.tree = ttk.Treeview(t, columns=cols, height=6)
        for c_, tx in (("#0", "joint"), ("leader", "leader"), ("target", "sim target"), ("sim", "sim now")):
            self.tree.heading(c_, text=tx)
            self.tree.column(c_, width=105 if c_ == "#0" else 78, anchor="w" if c_ == "#0" else "e")
        for j in JOINTS:
            self.tree.insert("", "end", iid=j, text=j, values=("", "", ""))
        self.tree.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Label(t, text="deg (gripper: 0..100 leader, deg of the sim jaw)", foreground="#777").grid(
            row=6, column=0, columnspan=3, sticky="w")
        t.columnconfigure(1, weight=1)
        self.refresh_ports()

    def build_record_tab(self, nb):
        t = ttk.Frame(nb, padding=8)
        nb.add(t, text="2  Record")
        t.columnconfigure(1, weight=1)
        S = self.S
        self.v_repo = tk.StringVar(value=self.args.repo_id or S.get("repo_id", "local/so101_lamps_sim"))
        self.v_root = tk.StringVar(value=self.args.root or S.get("root", ""))
        self.v_task = tk.StringVar(value=self.args.task or S.get("task", DEFAULT_TASK))
        self.v_eps = tk.IntVar(value=self.args.episodes)
        self.v_ept = tk.DoubleVar(value=self.args.episode_time)
        self.v_rst = tk.DoubleVar(value=self.args.reset_time)
        self.v_auto = tk.BooleanVar(value=S.get("auto_reset", True))
        self.v_push = tk.BooleanVar(value=False)
        rows = (("Dataset repo id", self.v_repo), ("Local folder", self.v_root), ("Task", self.v_task))
        for r, (lab, var) in enumerate(rows):
            ttk.Label(t, text=lab).grid(row=r, column=0, sticky="w", pady=1)
            ttk.Entry(t, textvariable=var, width=34).grid(row=r, column=1, sticky="ew", padx=3)
        ttk.Button(t, text="...", width=3, command=self.browse_root, takefocus=False).grid(row=1, column=2)
        sp = ttk.Frame(t)
        sp.grid(row=3, column=0, columnspan=3, sticky="ew", pady=4)
        for lab, var, lo, hi, inc in (("episodes", self.v_eps, 1, 9999, 1), ("episode s", self.v_ept, 2, 3600, 5),
                                      ("reset s", self.v_rst, 0, 600, 1)):
            ttk.Label(sp, text=lab).pack(side="left")
            ttk.Spinbox(sp, from_=lo, to=hi, increment=inc, width=6, textvariable=var).pack(side="left", padx=(2, 8))
        ttk.Checkbutton(t, text="put the lamps back into the black tray during the reset period", variable=self.v_auto,
                        takefocus=False).grid(row=4, column=0, columnspan=3, sticky="w")
        ttk.Checkbutton(t, text="push to the Hugging Face hub when the session ends", variable=self.v_push,
                        takefocus=False).grid(row=5, column=0, columnspan=3, sticky="w")
        ttk.Label(t, foreground="#777", text=f"{self.fps} fps  -  cameras: {', '.join(self.camrig.names)} "
                                             f"({self.cam_w}x{self.cam_h})  -  {'mp4 video' if not self.args.no_video else 'png images'}"
                  ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(2, 6))
        g = ttk.Frame(t)
        g.grid(row=7, column=0, columnspan=3, sticky="ew")
        g.columnconfigure((0, 1), weight=1)
        self.b_start = ttk.Button(g, text="Start session  (Space)", command=self.k_space, takefocus=False)
        self.b_next = ttk.Button(g, text="Save && next  (Right)", command=self.k_next, takefocus=False)
        self.b_redo = ttk.Button(g, text="Re-record  (Left)", command=self.k_rerecord, takefocus=False)
        self.b_pause = ttk.Button(g, text="Pause  (P)", command=self.k_pause, takefocus=False)
        self.b_stop = ttk.Button(g, text="Stop session  (Esc)", command=self.k_stop, takefocus=False)
        self.b_start.grid(row=0, column=0, columnspan=2, sticky="ew", pady=2)
        self.b_next.grid(row=1, column=0, sticky="ew", padx=(0, 2), pady=2)
        self.b_redo.grid(row=1, column=1, sticky="ew", padx=(2, 0), pady=2)
        self.b_pause.grid(row=2, column=0, sticky="ew", padx=(0, 2), pady=2)
        self.b_stop.grid(row=2, column=1, sticky="ew", padx=(2, 0), pady=2)
        self.pbar = ttk.Progressbar(t, maximum=100)
        self.pbar.grid(row=8, column=0, columnspan=3, sticky="ew", pady=(8, 2))
        self.lbl_rec = ttk.Label(t, text="", wraplength=360, justify="left")
        self.lbl_rec.grid(row=9, column=0, columnspan=3, sticky="w")

    def build_mapping_tab(self, nb):
        t = ttk.Frame(nb, padding=8)
        nb.add(t, text="3  Mapping")
        ttk.Label(t, wraplength=360, justify="left", foreground="#555", text=(
            "sim joint = sign x leader + offset.  Identity is right for the so101_new_calib URDF with a LeRobot-calibrated "
            "leader.  If the sim arm moves the wrong way or is shifted, fix it here (gripper offset is in %).")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        self.v_inv = [tk.BooleanVar(value=bool(s < 0)) for s in self.jmap.sign]
        self.v_off = [tk.StringVar(value=f"{o:g}") for o in self.jmap.offset]
        for i, j in enumerate(JOINTS):
            ttk.Label(t, text=j).grid(row=i + 1, column=0, sticky="w")
            ttk.Checkbutton(t, text="invert", variable=self.v_inv[i], takefocus=False).grid(row=i + 1, column=1)
            ttk.Entry(t, textvariable=self.v_off[i], width=8).grid(row=i + 1, column=2, padx=4)
        bar = ttk.Frame(t)
        bar.grid(row=8, column=0, columnspan=3, sticky="ew", pady=8)
        ttk.Button(bar, text="Apply + save", command=self.apply_mapping, takefocus=False).pack(side="left", padx=2)
        ttk.Button(bar, text="Match rest poses", command=self.match_rest, takefocus=False).pack(side="left", padx=2)
        ttk.Button(bar, text="Identity", command=lambda: self.set_mapping(np.ones(6), np.zeros(6)), takefocus=False).pack(
            side="left", padx=2)
        ttk.Label(t, wraplength=360, justify="left", foreground="#555", text=(
            "'Match rest poses': put the LEADER in the pose the sim arm has at start (rest / folded) and click it - the "
            "arm joint offsets are set so both agree.")).grid(row=9, column=0, columnspan=3, sticky="w")

    def build_scene_tab(self, nb):
        t = ttk.Frame(nb, padding=8)
        nb.add(t, text="4  Scene")
        v = ttk.LabelFrame(t, text="View", padding=6)
        v.pack(fill="x")
        self.v_ws = tk.BooleanVar(value=True)
        self.v_col = tk.BooleanVar(value=False)
        self.v_con = tk.BooleanVar(value=False)
        self.v_site = tk.BooleanVar(value=True)
        for tx, var in (("working range (floor rings)", self.v_ws), ("collision shapes", self.v_col),
                        ("contact points", self.v_con), ("pinch site", self.v_site)):
            ttk.Checkbutton(v, text=tx, variable=var, command=self.apply_view, takefocus=False).grid(sticky="w")
        ttk.Button(v, text="Reset camera", command=self.reset_camera, takefocus=False).grid(sticky="ew", pady=(4, 0))
        ttk.Label(v, foreground="#777", text="(these only change the 3D window, not the recorded cameras)").grid(sticky="w")
        tr = ttk.LabelFrame(t, text="Tray centres (m)", padding=6)
        tr.pack(fill="x", pady=6)
        self.ent = {k: tk.StringVar() for k in ("bk_x", "bk_y", "br_x", "br_y")}
        for row, (lab, kx, ky) in enumerate((("black (left)", "bk_x", "bk_y"), ("brown (right)", "br_x", "br_y"))):
            ttk.Label(tr, text=lab).grid(row=row, column=0, sticky="w")
            ttk.Entry(tr, width=7, textvariable=self.ent[kx]).grid(row=row, column=1, padx=2)
            ttk.Entry(tr, width=7, textvariable=self.ent[ky]).grid(row=row, column=2, padx=2)
        ttk.Button(tr, text="Apply", command=self.apply_entries, takefocus=False).grid(
            row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        self.sync_entries()
        ttk.Button(t, text="Put lamps back in the black tray", command=self.btn_reset_lamps, takefocus=False).pack(fill="x", pady=2)
        ttk.Button(t, text="Rebuild scene (hard reset)", command=self.hard_reset, takefocus=False).pack(fill="x", pady=2)
        ttk.Label(t, wraplength=360, justify="left", foreground="#555", text=(
            "Tip: drag lamps / trays with the mouse between episodes (not while recording) to get varied demos.  "
            "The recorded cameras stay where they were created - rebuild the scene after moving the trays a lot.")).pack(
            anchor="w", pady=6)

    # ------------------------------------------------------------------ small UI actions
    def log(self, *a):  # thread-safe
        self.msgq.put(("log", " ".join(str(x) for x in a)))

    def drain(self):
        try:
            while True:
                kind, val = self.msgq.get_nowait()
                if kind == "log":
                    self.txt.config(state="normal")
                    self.txt.insert("end", val + "\n")
                    if int(self.txt.index("end-1c").split(".")[0]) > 800:
                        self.txt.delete("1.0", "200.0")
                    self.txt.see("end")
                    self.txt.config(state="disabled")
                elif kind == "leader":
                    self.leader_ready(*val)
        except queue.Empty:
            pass

    def refresh_ports(self):
        ports = []
        try:
            from serial.tools import list_ports

            ports = [p.device for p in list_ports.comports()]
        except Exception:
            pass
        self.cb_port["values"] = ports + ["fake"]
        if not self.v_port.get() and ports:
            self.v_port.set(ports[0])

    def browse_root(self):
        d = filedialog.askdirectory(title="Dataset folder (a new sub-folder is NOT created)")
        if d:
            self.v_root.set(d)

    def apply_view(self):
        self.opt.geomgroup[1] = int(self.v_ws.get())
        self.opt.geomgroup[3] = int(self.v_col.get())
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(self.v_con.get())
        self.opt.sitegroup[:] = int(self.v_site.get())

    def sync_entries(self):
        w = self.w
        for k, val in (("bk_x", w.black_xy[0]), ("bk_y", w.black_xy[1]), ("br_x", w.brown_xy[0]), ("br_y", w.brown_xy[1])):
            self.ent[k].set(f"{val:.3f}")

    def apply_entries(self):
        if self.session.state in (Session.REC, Session.PAUSED):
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
            self.hard_reset(black_xy=(bx, by))

    def mapping_from_ui(self):
        sign = np.array([-1.0 if v.get() else 1.0 for v in self.v_inv])
        off = []
        for v in self.v_off:
            try:
                off.append(float(v.get()))
            except ValueError:
                off.append(0.0)
        return sign, np.array(off)

    def set_mapping(self, sign, off):
        self.jmap.sign, self.jmap.offset = np.array(sign, float), np.array(off, float)
        for i in range(6):
            self.v_inv[i].set(bool(self.jmap.sign[i] < 0))
            self.v_off[i].set(f"{self.jmap.offset[i]:.2f}".rstrip("0").rstrip("."))
        self.S["sign"], self.S["offset"] = self.jmap.sign.tolist(), self.jmap.offset.tolist()
        save_settings(self.S)
        self.log(f"[MAP] sign={self.jmap.sign.astype(int).tolist()}  offset={np.round(self.jmap.offset, 2).tolist()}")

    def apply_mapping(self):
        self.set_mapping(*self.mapping_from_ui())

    def match_rest(self):
        if self.reader is None or self.reader.get()[0] is None:
            self.log("[MAP] connect the leader first")
            return
        a, _ = self.reader.get()
        sign, off = self.mapping_from_ui()
        off[:5] = np.degrees(self.rest_q[:5]) - sign[:5] * a[:5]
        self.set_mapping(sign, off)

    # ------------------------------------------------------------------ leader connection
    def on_connect(self):
        if self.leader is not None or self.connecting:
            return
        port, lid = self.v_port.get().strip(), self.v_lid.get().strip() or "my_leader"
        if not port:
            self.log("[LEADER] choose a serial port first")
            return
        self.connecting = True
        self.lbl_leader.config(text="connecting ...", foreground="#555")

        def work():
            try:
                if port.lower() == "fake":
                    ld = FakeLeader()
                else:
                    ld = HWLeader(port, lid)
                ld.connect()
                self.msgq.put(("leader", (ld, None)))
            except Exception as exc:
                self.log(traceback.format_exc())
                self.msgq.put(("leader", (None, f"{type(exc).__name__}: {exc}")))

        threading.Thread(target=work, daemon=True).start()

    def leader_ready(self, ld, err):
        self.connecting = False
        if err:
            self.lbl_leader.config(text=f"connect failed: {err}", foreground="#c62828")
            return
        self.leader = ld
        self.S.update(port=self.v_port.get().strip(), leader_id=self.v_lid.get().strip())
        save_settings(self.S)
        self.log(f"[LEADER] connected: {ld.name}   calibrated={ld.calibrated}")
        if ld.calibrated:
            self.start_reader()
        else:
            self.log("[LEADER] this leader has no valid calibration -> click 'Calibrate ...'")

    def start_reader(self):
        self.reader = LeaderReader(self.leader)
        self.reader.start()
        t0 = time.time()
        while self.reader.get()[0] is None and time.time() - t0 < 2.0 and self.reader.is_alive():
            time.sleep(0.01)
        self.snap_to_leader()  # no jump: the sim arm starts exactly where the leader is

    def on_disconnect(self):
        if self.session.active:
            self.log("[LEADER] stop the session first")
            return
        if self.reader is not None:
            self.reader.stop()
            self.reader = None
        if self.leader is not None:
            self.leader.disconnect()
            self.leader = None
        self.log("[LEADER] disconnected")

    def on_calibrate(self):
        if not isinstance(self.leader, HWLeader) or self.session.active:
            return

        def done(ok):
            if ok:
                self.log("[LEADER] calibration saved -> " + str(self.leader.dev.calibration_fpath))
                if self.reader is None:
                    self.start_reader()
            else:
                self.log("[LEADER] calibration not changed")

        CalibDialog(self, self.leader, done)

    # ------------------------------------------------------------------ session keys
    def typing(self, e):
        return isinstance(e.widget, (tk.Entry, ttk.Entry, tk.Text, tk.Spinbox, ttk.Combobox))

    def leader_fresh(self):
        if self.reader is None:
            return False
        a, t = self.reader.get()
        return a is not None and time.perf_counter() - t < STALE_S

    def make_cfg(self):
        repo = self.v_repo.get().strip()
        if repo.count("/") != 1 or not all(repo.split("/")):
            self.log("[DATA] repo id must look like  user/name  (use 'local/name' for a local-only dataset)")
            return None
        task = self.v_task.get().strip()
        if not task:
            self.log("[DATA] type a task description")
            return None
        self.S.update(repo_id=repo, root=self.v_root.get().strip(), task=task, auto_reset=bool(self.v_auto.get()))
        save_settings(self.S)
        return SessionCfg(repo_id=repo, root=self.v_root.get().strip() or None, task=task, fps=self.fps,
                          n_episodes=num(self.v_eps, int, 10, 1), episode_time=num(self.v_ept, float, 30.0, 1.0),
                          reset_time=num(self.v_rst, float, 5.0, 0.0),
                          cams={n: (self.cam_h, self.cam_w) for n in self.camrig.names},
                          use_videos=not self.args.no_video, auto_reset=bool(self.v_auto.get()),
                          push=bool(self.v_push.get()), robot_type=self.args.robot_type,
                          streaming=bool(self.args.streaming_encoding))

    def k_space(self, e=None):
        if e is not None and self.typing(e):
            return
        s = self.session
        if s.state in (Session.IDLE, Session.DONE):
            if not self.leader_fresh():
                self.log("[LEADER] connect (and calibrate) the leader first")
                return
            cfg = self.make_cfg()
            if cfg:
                s.start(cfg)
        else:
            s.next()

    def k_next(self, e=None):
        if e is not None and self.typing(e):
            return
        if self.session.state in (Session.REC, Session.PAUSED, Session.RESET):
            self.session.next()

    def k_rerecord(self, e=None):
        if e is not None and self.typing(e):
            return
        self.session.rerecord()

    def k_pause(self, e=None):
        if e is not None and self.typing(e):
            return
        self.session.pause()

    def k_stop(self, e=None):
        if e is not None and self.typing(e):
            return
        s = self.session
        if not s.active or s.state == Session.SAVING:
            return
        save = False
        if s.state in (Session.REC, Session.PAUSED) and s.frames > 0:
            r = messagebox.askyesnocancel("Stop session", f"Save the unfinished episode ({s.frames / self.fps:.1f} s) before stopping?\n\n"
                                          "Yes = save it     No = discard it     Cancel = keep recording", parent=self)
            if r is None:
                return
            save = bool(r)
        s.stop(save_partial=save)

    def update_buttons(self):
        s = self.session.state
        sig = (s, self.leader is not None, self.leader is not None and self.reader is not None, self.connecting,
               isinstance(self.leader, HWLeader), self.session.pending)
        if sig == self._sig:
            return
        self._sig = sig
        idle = s in (Session.IDLE, Session.DONE)
        st = lambda ok: "normal" if ok else "disabled"
        self.b_start.config(state=st(idle and self.reader is not None))
        self.b_next.config(state=st(s in (Session.REC, Session.PAUSED, Session.RESET)))
        self.b_redo.config(state=st(s in (Session.REC, Session.PAUSED) or (s == Session.RESET and self.session.pending)))
        self.b_pause.config(state=st(s in (Session.REC, Session.PAUSED)), text="Resume  (P)" if s == Session.PAUSED else "Pause  (P)")
        self.b_stop.config(state=st(s in (Session.REC, Session.PAUSED, Session.RESET)))
        self.btn_conn.config(state=st(self.leader is None and not self.connecting))
        self.btn_disc.config(state=st(self.leader is not None and not self.session.active))
        self.btn_cal.config(state=st(isinstance(self.leader, HWLeader) and not self.session.active))

    # ------------------------------------------------------------------ camera + picking (same as pick_place_ui)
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

    def can_edit(self):
        return self.session.state not in (Session.REC, Session.PAUSED)

    def pick(self, x, y):
        if self.rsize[0] == 0:
            return None
        w, m = self.w, self.w.model
        pnt, vec = self.ray(x, y)
        gid = np.zeros(1, np.int32)
        dist = mujoco.mj_ray(m, w.data, pnt, vec, ui.GROUPS_PICK, 1, -1, gid)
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
        if self.mode or time.time() - self._hover_t < 0.05:
            return
        self._hover_t = time.time()
        h = self.pick(e.x, e.y) if self.can_edit() else None
        self.canvas.config(cursor="hand2" if h else "arrow")
        self.hud_extra = "" if h is None else (f"lamp {h[1]}" if h[0] == "lamp" else f"{h[0]} tray") + "  (drag to move)"

    def on_press(self, e):
        self.canvas.focus_set()
        self.last = (e.x, e.y)
        h = self.pick(e.x, e.y) if self.can_edit() else None
        if h is None:
            self.mode = "orbit"
            return
        self.mode = "drag"
        kind, key, hit = h
        w = self.w
        if kind == "lamp":
            a = w.lamp_qadr[key]
            plane_z = hit[2] + ui.LIFT
            p0 = self.plane_point(e.x, e.y, plane_z)
            if p0 is None:
                self.mode = "orbit"
                return
            self.drag = dict(kind="lamp", key=key, plane_z=plane_z, off=w.data.qpos[a:a + 2] - p0[:2],
                             z=float(w.data.qpos[a + 2]) + ui.LIFT, target=None)
        else:
            cur = np.array(w.brown_xy if kind == "brown" else w.black_xy)
            self.drag = dict(kind=kind, plane_z=float(hit[2]), off=cur - hit[:2], carry=self.lamps_on_tray(kind), target=None)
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
        was, self.mode = self.mode, None
        self.canvas.config(cursor="arrow")
        self.hud_extra = ""
        if was != "drag" or d is None:
            return
        if d["kind"] == "black" and not self.w.black_live and d["target"] is not None:
            self.hard_reset(black_xy=tuple(float(v) for v in d["target"]))
        self.sync_entries()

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

    # ------------------------------------------------------------------ moving things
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

    def apply_drag(self):  # before every mj_step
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

    # ------------------------------------------------------------------ main loop
    def loop(self):
        t0 = time.perf_counter()
        try:
            self.drain()
            self.control_tick(t0)
            t1 = time.perf_counter()
            self.render_display()
            self.ms['disp'] += (1e3 * (time.perf_counter() - t1) - self.ms['disp']) * 0.1
            self.update_panels()
        except Exception:
            if not self._err_shown:
                self._err_shown = True
                self.log(traceback.format_exc())
        now = time.perf_counter()
        self.fps_meas += (1.0 / max(now - self._t_prev, 1e-4) - self.fps_meas) * 0.08
        self._t_prev = now
        self.next_t += self.period
        if self.next_t < now - 2 * self.period:  # fell behind: do not try to catch up
            self.next_t = now
        self.after(max(1, int((self.next_t - now) * 1000)), self.loop)

    def control_tick(self, now):
        w, s = self.w, self.session
        self.tick_n += 1
        a, ta = (None, 0.0) if self.reader is None else self.reader.get()
        fresh = a is not None and now - ta < STALE_S
        if s.recording and not fresh:
            s.pause()
            self.log("[LEADER] signal lost -> recording paused (check the USB cable), resume with P")
        # 1) observation = sim state + camera images, taken BEFORE this tick's action (like lerobot-record)
        imgs = None
        if s.recording or self.tick_n % 3 == 0:
            t1 = time.perf_counter()
            imgs = self.camrig.render(w.data, self.get_gl())
            self.ms['cam'] += (1e3 * (time.perf_counter() - t1) - self.ms['cam']) * 0.1
            self.last_imgs = imgs
        if s.recording and fresh:
            s.add_frame(self.jmap.state(w.data), a, imgs)
        s.tick(now)
        # 2) action -> targets, then physics for exactly 1/fps of simulated time
        if fresh:
            self.q_tgt = self.jmap.to_sim(a)
        t1 = time.perf_counter()
        self.jmap.apply(w.data, self.q_tgt)
        with self.lock:
            for _ in range(self.n_sub):
                self.apply_drag()
                mujoco.mj_step(w.model, w.data)
        self.ms['phys'] += (1e3 * (time.perf_counter() - t1) - self.ms['phys']) * 0.1

    # ------------------------------------------------------------------ rendering
    def close_renderer(self):
        if self.gl is not None:
            self.gl.close()
        self.gl, self.rsize = None, (0, 0)

    def get_gl(self):
        if self.gl is None:
            self.gl = GLView(self.w.model, ui.MAX_W, ui.MAX_H)
        return self.gl

    def camera_preview(self, camera, raw):
        if camera == "top":
            view = getattr(self, "_vision_window", None)
            if view is not None and view.overlay is not None and time.monotonic() - view.updated < 1.5:
                return view.overlay
        return raw[::-1, ::-1].copy() if camera in self.rotated_views else raw

    def open_camera(self, camera):
        existing = self.camera_windows.get(camera)
        if existing is not None and existing.winfo_exists():
            existing.deiconify()
            existing.lift()
            return
        win = self.camera_windows[camera] = tk.Toplevel(self)
        win.title("SkyNex | " + camera.title())
        win.configure(bg="#101820")
        win.geometry("640x518")
        win.minsize(280, 220)
        row = tk.Frame(win, bg="#101820")
        row.pack(fill="x")
        tk.Label(row, text=camera.title(), bg="#101820", fg="white", padx=12).pack(side="left")
        def rotate():
            self.rotated_views.symmetric_difference_update({camera})
            view = getattr(self, "_vision_window", None)
            if camera == "top" and view is not None:
                view.overlay = None
        tk.Button(row, text="Rotate 180\u00b0", command=rotate, bg="#115e59", fg="white",
                  relief="flat", padx=10).pack(side="right", padx=6, pady=4)
        canvas = tk.Canvas(win, bg="black", highlightthickness=0)
        canvas.pack(fill="both", expand=True)
        image = canvas.create_image(0, 0, anchor="center")
        def leave(event=None):
            self.camera_windows.pop(camera, None)
            win.destroy()
            return "break"
        win.bind("<Escape>", leave)
        win.protocol("WM_DELETE_WINDOW", leave)
        def refresh():
            raw = self.last_imgs.get(camera)
            w, h = canvas.winfo_width(), canvas.winfo_height()
            if raw is not None and min(w, h) > 1:
                frame = self.camera_preview(camera, raw)
                fh, fw = frame.shape[:2]
                scale = min(w / fw, h / fh)
                size = (max(1, round(fw * scale)), max(1, round(fh * scale)))
                canvas.photo = to_photo(frame, getattr(canvas, "photo", None), size)
                canvas.coords(image, w // 2, h // 2)
                canvas.itemconfig(image, image=canvas.photo)
            win.after(80, refresh)
        refresh()

    def render_display(self):
        if self.session.recording and self.tick_n % 2:  # keep the recording cadence: 3D window at half rate while recording
            return
        publish = getattr(self, '_publish_ui_frame', None)
        web_minimized = publish is not None and self.state() in ('iconic', 'withdrawn')
        if web_minimized and getattr(self, '_web_render_size', None):
            render_size = self._web_render_size
        else:
            now = time.time()
            want = (int(np.clip(self.canvas.winfo_width(), 200, ui.MAX_W)), int(np.clip(self.canvas.winfo_height(), 200, ui.MAX_H)))
            if want != self._want:
                self._want, self._want_t = want, now
            if self.rsize == (0, 0) or (want != self.rsize and now - self._want_t > 0.25):  # window resized (debounced)
                self.rsize = want
                self.photo = None
            render_size = self.rsize
        px = self.get_gl().render(self.w.data, self.cam, self.opt, *render_size)
        if publish is not None:
            publish(px)
        if web_minimized:
            return
        self.photo = to_photo(px, self.photo)
        self.canvas.itemconfig(self._img_item, image=self.photo)
        for n, im in self.last_imgs.items():
            if n in self.tiles and self.tick_n % 3 == 0:
                cv, item = self.tiles[n]
                self.tile_photo[n] = to_photo(self.camera_preview(n, im), self.tile_photo.get(n), self.tile_size)
                cv.itemconfig(item, image=self.tile_photo[n])

    BANNER = {Session.IDLE: "#c7c7cc", Session.REC: "#ff3b30", Session.PAUSED: "#ff9f0a", Session.RESET: "#64a8ff",
              Session.SAVING: "#bf5af2", Session.DONE: "#30d158"}

    def update_panels(self):
        s = self.session
        st = s.state
        if st == Session.REC:
            txt = f"REC  episode {s.ep_index}  ({s.n_done + 1}/{s.cfg.n_episodes})    {s.frames / self.fps:5.1f} / {s.cfg.episode_time:.0f} s"
        elif st == Session.PAUSED:
            txt = f"PAUSED  episode {s.ep_index}   {s.frames / self.fps:5.1f} s recorded   (P = resume)"
        elif st == Session.RESET:
            txt = f"RESET - reposition the scene   {s.reset_left():4.1f} s   (Space = skip, Left = discard last episode)"
        elif st == Session.SAVING:
            txt = "saving ..."
        elif st == Session.DONE:
            txt = "session finished: " + s.summary
        else:
            txt = "teleoperation (not recording)   -   Space = start session" if self.reader else "no leader connected  -  Leader tab"
        col = self.BANNER[st]
        for it in (self._banner, self._banner_bg):
            self.canvas.itemconfig(it, text=txt)
        self.canvas.itemconfig(self._banner, fill=col)
        hud = f"loop {self.fps_meas:4.1f}/{self.fps} Hz  (physics {self.ms['phys']:.0f} ms, cams {self.ms['cam']:.0f} ms, 3D view {self.ms['disp']:.0f} ms)"
        if self.reader:
            hud += f"   leader {self.reader.rate:3.0f} Hz"
            if self.reader.err:
                hud += f"   [{self.reader.err}]"
        if self.hud_extra:
            hud += "\n" + self.hud_extra
        for it in (self._hud, self._hud_bg):
            self.canvas.itemconfig(it, text=hud)
        for n, (cv, _) in self.tiles.items():
            cv.config(highlightbackground="#ff3b30" if st == Session.REC else ("#ff9f0a" if st == Session.PAUSED else "#303030"))
        self.update_buttons()
        if self.tick_n % 6:
            return
        # slower widgets
        if st == Session.REC:
            self.pbar.config(value=100.0 * s.frames / s.max_frames)
        elif st == Session.RESET:
            self.pbar.config(value=100.0 * (1 - s.reset_left() / max(s.cfg.reset_time, 1e-6)))
        else:
            self.pbar.config(value=0)
        if s.cfg is not None and st not in (Session.IDLE,):
            self.lbl_rec.config(text=f"saved this session: {s.n_done} / {s.cfg.n_episodes}      next episode index: {s.ep_index}")
        if self.leader is None:
            self.lbl_leader.config(text="connecting ..." if self.connecting else "not connected", foreground="#555")
        else:
            ok = self.leader_fresh()
            msg = f"{self.leader.name}\n" + ("calibrated, streaming" if ok else (
                "NOT calibrated - click Calibrate ..." if not self.leader.calibrated else "no data (check cable)"))
            self.lbl_leader.config(text=msg, foreground="#1a7f37" if ok else "#c62828")
        a = None if self.reader is None else self.reader.get()[0]
        if a is not None:
            tgt = self.jmap.to_sim(a)
            sim = self.w.data.qpos[self.jmap.qadr]
            for i, j in enumerate(JOINTS):
                self.tree.item(j, values=(f"{a[i]:7.1f}", f"{np.degrees(tgt[i]):7.1f}", f"{np.degrees(sim[i]):7.1f}"))

    # ------------------------------------------------------------------ shutdown
    def on_close(self):
        s = self.session
        if s.active:
            r = messagebox.askyesnocancel("Quit", "A recording session is running.\n\nSave the unfinished episode and quit?\n\n"
                                          "Yes = save   No = discard it   Cancel = stay", parent=self)
            if r is None:
                return
            s.stop(save_partial=bool(r) and s.state in (Session.REC, Session.PAUSED))
            s.wait_idle()
        if self.reader is not None:
            self.reader.stop()
        if self.leader is not None:
            self.leader.disconnect()
        self.close_renderer()
        self.destroy()


def parse_size(s):
    w, h = s.lower().split("x")
    return int(w), int(h)


def main():
    ap = argparse.ArgumentParser(description="Record LeRobot datasets in the SO-101 sim with a real leader arm")
    ap.add_argument("--port", default=None, help="leader serial port (COM5, /dev/ttyACM0); 'fake' = scripted demo leader")
    ap.add_argument("--leader-id", default=None, help="id of the leader (= name of its calibration file)")
    ap.add_argument("--fake-leader", action="store_true", help="connect a scripted demo leader at start (no hardware)")
    ap.add_argument("--repo-id", default=None, help="dataset repo id, e.g. me/so101_lamps_sim")
    ap.add_argument("--root", default=None, help="dataset folder (default: ~/.cache/huggingface/lerobot/<repo-id>)")
    ap.add_argument("--task", default=None, help="task description stored with every frame")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--episode-time", type=float, default=30.0, help="max seconds per episode (Space/Right ends it earlier)")
    ap.add_argument("--reset-time", type=float, default=5.0, help="seconds between episodes to reset the scene")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--cams", default="top,side,opposite", help="comma separated: top, side, opposite, front, wrist")
    ap.add_argument("--cam-size", type=parse_size, default=(640, 480), help="WIDTHxHEIGHT of the recorded cameras")
    ap.add_argument("--wrist-roll", type=float, default=0.0, help="rotate the wrist camera image about its axis (deg)")
    ap.add_argument("--no-video", action="store_true", help="store camera frames as png images instead of mp4")
    ap.add_argument("--streaming-encoding", action="store_true", help="encode mp4 while recording (lerobot >= 0.4; faster saves)")
    ap.add_argument("--robot-type", default="so101_follower", help="robot_type written to meta/info.json")
    ap.add_argument("--zone-x", type=float, default=None, help="brown tray centre x (m)")
    ap.add_argument("--zone-y", type=float, default=None, help="brown tray centre y (m), negative = right")
    ap.add_argument("--tray-x", type=float, default=None, help="black tray centre x (m)")
    ap.add_argument("--tray-y", type=float, default=None, help="black tray centre y (m), positive = left")
    ap.add_argument("--lamp-look", default=pp.LAMP_LOOK, choices=list(pp.lamp_glass.LOOKS) if pp.lamp_glass else ["solid"],
                    help="halogen lamp appearance (glass | amber | frost | solid); needs lamp_glass.py next to pick_place.py")
    App(ap.parse_args()).mainloop()


if __name__ == "__main__":
    main()
