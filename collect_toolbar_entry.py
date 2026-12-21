"""Start the existing simulator with a compact always-on-top recording toolbar."""
import os
import ctypes
import functools
import sys
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import messagebox

sim_dir = Path(__file__).resolve().parent / 'stimulate' / 'stimulate'
sys.path.insert(0, str(sim_dir))
import collect_ui as sim
from sim_grasp_assist import GraspAssist, add_grasp_welds, tune_contacts
from sim_place_guide import PlaceGuide
import sim_scene_layout as layouts


SKYNEX_URL = 'http://127.0.0.1:' + os.environ.get('SKYNEX_PORT', '8766')
_status_written = {'sig': None, 't': 0.0}
# Scene setup (launched from Collect Data -> "Bố trí cảnh"): the 3D window opens only to arrange the lamps and trays;
# nothing is recorded and the toolbar saves the arrangement to SKYNEX_SCENE_FILE for the next collections.
SCENE_MODE = os.environ.get('SKYNEX_SCENE_MODE', '')
SCENE_NAME = os.environ.get('SKYNEX_SCENE_NAME', '')
SCENE_FILE = os.environ.get('SKYNEX_SCENE_FILE', '')
SCENE_LAYOUT = os.environ.get('SKYNEX_SCENE_LAYOUT', '')  # layout to start from (collection and setup)
# Policy mode (a "model chạy mô phỏng" run from SkyNex): no leader, the model drives the arm through sim_policy_bridge.
POLICY_PORT = os.environ.get('SKYNEX_POLICY_PORT', '')
POLICY_TOKEN = os.environ.get('SKYNEX_POLICY_TOKEN', '')


def gl_renderer(app):
    """Name of the graphics card that renders the simulator (read once its OpenGL context exists)."""
    name = getattr(app, 'skynex_renderer', None)
    if name is None and getattr(app, 'gl', None) is not None:
        tries = getattr(app, 'skynex_renderer_tries', 0)
        app.skynex_renderer_tries = tries + 1
        try:
            from OpenGL import GL
            raw = GL.glGetString(GL.GL_RENDERER)
            name = raw.decode(errors='replace') if raw else None
        except Exception:
            name = None
        if name or tries >= 20:
            app.skynex_renderer = name or ''
            if name:
                app.log(f'[GPU] rendering on {name}')
    return name or ''


def write_status(app, force=False):
    """Share the session state with the SkyNex server (read by the Collect Data dialog)."""
    folder = os.environ.get('SKYNEX_DATA_DIR')
    if not folder:
        return
    s = app.session
    info = {
        'state': 'setup' if SCENE_MODE == 'setup' else s.state,
        'waiting': s.state == sim.Session.RESET and s.continue_at is None,
        'pending': bool(s.pending),
        'episodes_done': int(s.n_done),
        'episodes_total': int(s.cfg.n_episodes) if s.cfg else None,
        'frames': int(s.frames),
        'error': bool(s.err),
        'leader': bool(app.reader is not None and app.leader_fresh()),
    }
    if s.ds is not None and s.cfg is not None:
        # Remember where the dataset lives (ds is dropped after finalize) so SkyNex can find it
        # even when this simulator was not launched by the running server.
        repo = str(s.cfg.repo_id)
        app.skynex_dataset = {'name': repo.split('/', 1)[1] if repo.startswith('local/') else repo,
                              'repo': repo, 'root': str(s.ds.root), 'task': str(s.cfg.task),
                              'episodes': int(s.cfg.n_episodes), 'fps': int(s.cfg.fps)}
    dataset = getattr(app, 'skynex_dataset', None)
    info['renderer'] = gl_renderer(app)
    info['request'] = getattr(app, 'skynex_request', None)
    link = getattr(app, '_policy_link', None)
    if SCENE_MODE == 'policy' and link is not None:
        info.update(state='policy', policy_running=link.active, policy_model=link.run_info.get('model', ''))
    if SCENE_MODE == 'setup':
        info.update(scene=SCENE_NAME, scene_saved=getattr(app, 'scene_saved_at', ''),
                    scene_dirty=bool(getattr(app, 'scene_dirty', False)))
    elif getattr(app, 'scene_layout', None):
        info['scene'] = app.scene_layout.get('name', '')
    sig = tuple(info.values())
    now = sim.time.time()
    if not force and sig == _status_written['sig'] and now - _status_written['t'] < 5:
        return
    if not force and now - _status_written['t'] < 0.5:
        return
    info['updated'] = now
    if dataset:
        info['dataset'] = dataset
    try:
        path = Path(folder) / 'collect_status.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(sim.json.dumps(info), encoding='utf-8')
        os.replace(tmp, path)
        _status_written.update(sig=sig, t=now)
    except OSError:
        pass


def browser_window_with_skynex():
    """Top-level browser window whose active tab is the SkyNex page (window title starts with the page title)."""
    if os.name != 'nt':
        return None
    from ctypes import wintypes
    user32 = ctypes.WinDLL('user32', use_last_error=True)
    own, found = os.getpid(), []
    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def visit(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return True
        title = ctypes.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, title, n + 1)
        if not title.value.startswith('SkyNex'):
            return True
        cls = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(hwnd, cls, 128)
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if cls.value in ('Chrome_WidgetWin_1', 'MozillaWindowClass') and pid.value != own:
            found.append(hwnd)
            return False
        return True
    try:
        user32.EnumWindows(visit, 0)
    except OSError:
        return None
    return found[0] if found else None


def open_skynex(app, action, path=''):
    """Go back to SkyNex in the tab that is already open instead of opening a new one: the request is published in
    collect_status.json (the page polls it and opens the right panel) and that browser window is brought to the
    front. Only when no window shows the SkyNex tab is a new tab opened."""
    app.skynex_request = {'id': os.urandom(6).hex(), 'action': action, 't': sim.time.time()}
    write_status(app, force=True)
    hwnd = browser_window_with_skynex()
    if hwnd:
        user32 = ctypes.WinDLL('user32')
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        app.log('[SKYNEX] switched to the open SkyNex tab')
        return
    webbrowser.open(SKYNEX_URL + path)


def tick_waiting_for_continue(original_tick):
    """After each episode the session waits in RESET until 'Tiếp tục ghi' (or Space) is pressed;
    the button then resets the scene and starts a countdown of the preparation time."""
    def tick(self, now):
        if self.state != self.RESET:
            self.continue_at = None
            return original_tick(self, now)
        if self.continue_at is not None and now >= self.continue_at:
            self.continue_at = None
            self._leave_reset()
    return tick


def rerecord_cancels_countdown(original_rerecord):
    """'Ghi lại' during the countdown goes back to waiting for 'Tiếp tục ghi'."""
    def rerecord(self):
        self.continue_at = None
        return original_rerecord(self)
    return rerecord


ENCODER_QUEUE = 90  # frames per camera buffered for the video encoder (3 s at 30 fps)


def streaming_writer(LeRobotDataset):
    """Make LeRobotDataset.create/resume encode the videos while recording, without ever dropping a frame.

    LeRobot's default saves every episode by spawning one process per camera to encode its PNG frames: on Windows
    each process imports torch again, so saving 6 s of 3 cameras took ~11 s, and that came on top of the
    preparation time. Encoding during the episode makes the save ~0.5 s, so the wait between episodes is the time
    set in SkyNex. Same codec (AV1) as before, so existing datasets can still be resumed. drop_on_full=False:
    a busy encoder slows the loop (frames are then repeated to keep real speed) instead of losing frames.
    """
    if getattr(LeRobotDataset, '_skynex_streaming', False):
        return

    def wrap(name):
        original = getattr(LeRobotDataset, name).__func__
        names = set(sim.inspect.signature(original).parameters)

        @functools.wraps(original)
        def method(cls, *args, **kwargs):
            if kwargs.get('streaming_encoding'):
                for key, value in (('encoder_drop_on_full', False), ('encoder_queue_maxsize', ENCODER_QUEUE)):
                    if key in names:
                        kwargs.setdefault(key, value)
            return original(cls, *args, **kwargs)
        setattr(LeRobotDataset, name, classmethod(method))

    for name in ('create', 'resume'):
        if hasattr(LeRobotDataset, name):
            wrap(name)
    LeRobotDataset._skynex_streaming = True


def open_dataset_streaming(original_open):
    def open_dataset(cfg, log=print):
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
        except ImportError:
            return original_open(cfg, log)
        streaming = 'streaming_encoding' in sim.inspect.signature(LeRobotDataset.create).parameters
        if cfg.use_videos and streaming:
            streaming_writer(LeRobotDataset)
            cfg.streaming = True
        ds = original_open(cfg, log)
        writer = getattr(ds, 'writer', None)
        if cfg.use_videos and getattr(writer, '_streaming_encoder', None) is None:
            # no streaming in this LeRobot: encode in this process (one process per camera is slower on Windows)
            ds.save_episode = functools.partial(ds.save_episode, parallel_encoding=False)
        else:
            log('[DATA] videos are encoded while recording: saving an episode takes ~1 s')
        return ds
    return open_dataset


def preload_dataset_code():
    """Import LeRobot's dataset code in the background, so the first 'Bắt đầu ghi' does not wait ~5 s for it."""
    import threading

    def load():
        try:
            import lerobot.datasets.lerobot_dataset  # noqa: F401
        except Exception:
            pass
    threading.Thread(target=load, daemon=True).start()


def watch_skynex(app):
    """Close the simulator when its SkyNex server process exits on Windows."""
    try:
        pid = int(os.environ.get('SKYNEX_PARENT_PID', '0'))
        if os.name != 'nt' or pid <= 0:
            return
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return
        def check():
            result = kernel.WaitForSingleObject(handle, 0)
            if result == 0:  # server exited
                kernel.CloseHandle(handle)
                app.on_close()  # asks whether to save an in-progress episode
            elif result == 0x102:  # WAIT_TIMEOUT
                app.after(1000, check)
            else:
                kernel.CloseHandle(handle)
        app.after(1000, check)
    except (OSError, ValueError):
        return


def add_gripper_preview(app):
    """Display a small virtual view near the pinch point; never add it to the dataset."""
    app._grip_preview_size = (288, 216)
    app._grip_preview_bg = app.canvas.create_rectangle(0, 0, 1, 1, fill='#101820', outline='#42c9b0', width=2)
    app._grip_preview_image = app.canvas.create_image(0, 0, anchor='nw')
    app._grip_preview_label = app.canvas.create_text(0, 0, anchor='nw', text='Camera ngàm · chỉ xem',
                                                       fill='#76f5d9', font=('Consolas', 9, 'bold'))
    app._grip_preview_cross_h = app.canvas.create_line(0, 0, 0, 0, fill='#76f5d9', width=2)
    app._grip_preview_cross_v = app.canvas.create_line(0, 0, 0, 0, fill='#76f5d9', width=2)
    app._grip_guide_bg = app.canvas.create_rectangle(0, 0, 1, 1, fill='#101820', outline='')
    app._grip_guide_text = app.canvas.create_text(0, 0, anchor='nw', fill='#ffe4a3',
                                                   font=('Segoe UI', 9, 'bold'), justify='left')
    app._grip_preview_photo = None
    app._grip_preview_camera = sim.mujoco.MjvCamera()
    app._grip_preview_failed = False


def gripper_guidance(app, tip, rotation):
    """Heuristic alignment from simulated geometry; not a guarantee of grasp success."""
    data, model = app.w.data, app.w.model
    fwd, up = -rotation[:, 2], rotation[:, 1]
    right = sim.np.cross(fwd, up)
    options = []
    for index in app.w.lamp_qadr:
        body = model.body(f'halogen_{index}').id
        lamp_rotation = data.xmat[body].reshape(3, 3)
        neck = data.xpos[body] + lamp_rotation @ sim.np.array([0.0, 0.0, sim.pp.NECK_Z])
        delta = neck - tip
        options.append((float(sim.np.linalg.norm(delta)), index, delta))
    if not options:
        return 'Không tìm thấy đèn', False
    distance, index, delta = min(options, key=lambda value: value[0])
    if distance > 0.15:
        return f'Đèn {index}: đưa ngàm gần đèn hơn', False
    horizontal = float(sim.np.dot(delta, right)) * 1000
    vertical = float(sim.np.dot(delta, up)) * 1000
    depth = float(sim.np.dot(delta, fwd)) * 1000
    try:
        fixed, moving = model.geom('pad_fixed').id, model.geom('pad_moving').id
        fixed_R = data.geom_xmat[fixed].reshape(3, 3)
        moving_R = data.geom_xmat[moving].reshape(3, 3)
        axis = fixed_R[:, 0]
        gap = abs(float(sim.np.dot(data.geom_xpos[moving] - data.geom_xpos[fixed], axis)))
        gap -= float(model.geom_size[fixed][0])
        gap -= float(sim.np.dot(sim.np.abs(moving_R.T @ axis), model.geom_size[moving]))
    except (KeyError, ValueError, AttributeError):
        return f'Đèn {index}: không đo được độ mở ngàm', False
    if gap < 0.020:
        return f'Đèn {index}: mở ngàm rộng hơn', False
    directions = []
    if abs(horizontal) > 6:
        directions.append(('Phải' if horizontal > 0 else 'Trái') + f' {abs(horizontal):.0f}mm')
    if abs(vertical) > 6:
        directions.append(('Lên' if vertical > 0 else 'Xuống') + f' {abs(vertical):.0f}mm')
    if abs(depth) > 8:
        directions.append(('Tiến' if depth > 0 else 'Lùi') + f' {abs(depth):.0f}mm')
    if directions:
        return f'Đèn {index}: ' + ' · '.join(directions[:2]) + ('\n' + directions[2] if len(directions) > 2 else ''), False
    return f'Đèn {index}: gần tâm, thử kẹp nhẹ', True


ARM_KP = 200.0        # N.m/rad: stiff servos, the arm tracks the leader within about a degree
ARM_KV = 4.0          # N.m.s/rad: about critical damping with the armature below
ARM_ARMATURE = 0.02   # kg.m^2: reflected rotor inertia, keeps the stiff servos stable
ARM_TORQUE_NM = 5.0   # servo torque limit: the table and trays stop the arm instead of being crossed


def stiffen_arm(app):
    """Stiff, torque-limited arm servos that follow any angle the leader reports (no URDF limit clipping)."""
    model, jmap = app.w.model, app.jmap
    for joint in jmap.jid[:5]:
        model.jnt_limited[joint] = 0
    jmap.lo[:5], jmap.hi[:5] = -sim.np.inf, sim.np.inf
    for actuator, dof in zip(jmap.act[:5], jmap.dadr[:5]):
        model.actuator_gainprm[actuator, 0] = ARM_KP
        model.actuator_biasprm[actuator, 1] = -ARM_KP
        model.actuator_biasprm[actuator, 2] = -ARM_KV
        model.actuator_forcelimited[actuator] = 1
        model.actuator_forcerange[actuator] = (-ARM_TORQUE_NM, ARM_TORQUE_NM)
        model.dof_armature[dof] = ARM_ARMATURE
    jmap.kp[:5] = ARM_KP  # used by the gravity feed-forward in JointMap.apply


MAX_CATCHUP_FRAMES = 8  # longer hitches are dropped (the sim pauses) instead of being replayed


def frames_due(app, now):
    """How many 1/fps periods of real time passed since the last tick (0 if the tick came early).

    Physics and recording follow the wall clock: when the loop runs slower than fps, each tick simulates
    and records several periods, so the video plays at the speed the leader really moved."""
    last = getattr(app, '_rt_last', None)
    app._rt_last = now
    if last is None:
        app._rt_acc = 0.0
        return 1
    app._rt_acc = getattr(app, '_rt_acc', 0.0) + (now - last) * app.fps
    due = int(app._rt_acc)
    app._rt_acc -= due
    if due > MAX_CATCHUP_FRAMES:
        due, app._rt_acc = MAX_CATCHUP_FRAMES, 0.0
    return due


def calibration_offsets(leader):
    """Per-joint offsets (deg) that turn LeRobot degrees (0 = middle of the recorded range) into URDF angles
    (0 = the 'middle' pose of calibration step 1, where the motor reads half a turn)."""
    cal = getattr(getattr(leader, 'dev', None), 'calibration', None) or {}
    offsets = []
    for name in sim.JOINTS[:5]:
        c = cal.get(name)
        if c is None or getattr(c, 'drive_mode', 0):
            return None
        offsets.append(((c.range_min + c.range_max) / 2.0 - 2047) * 360.0 / 4095.0)
    return offsets


def sync_calibration_offsets(app):
    """Apply calibration_offsets to the joint mapping unless the user set their own offsets in the Mapping tab."""
    leader = getattr(app, 'leader', None)
    cal = getattr(getattr(leader, 'dev', None), 'calibration', None)
    if not cal or getattr(app, '_cal_seen', None) is cal:
        return
    app._cal_seen = cal
    auto = calibration_offsets(leader)
    if auto is None:
        return
    current = [float(x) for x in app.jmap.offset[:5]]
    previous = app.S.get('auto_offset')
    if any(abs(x) > 1e-6 for x in current) and not (previous and sim.np.allclose(current, previous, atol=1e-3)):
        app.log(f'[MAP] keeping the offsets set in the Mapping tab {sim.np.round(current, 1).tolist()} '
                f'(calibration suggests {sim.np.round(auto, 1).tolist()})')
        return
    offset = app.jmap.offset.copy()
    offset[:5] = auto
    app.S['auto_offset'] = [float(x) for x in auto]
    app.set_mapping(app.jmap.sign, offset)
    app.log(f'[MAP] offsets from the leader calibration (step-1 pose = 0 deg): {sim.np.round(auto, 1).tolist()}')
    if app.reader is not None:
        action = app.reader.get()[0]
        if action is not None:
            app.q_tgt = app.jmap.to_sim(action)


def control_tick_with_grasp_assist(app, now):
    """Original control tick plus the grasp assist; the leader action is recorded unchanged.

    The arm servos are stiff (see stiffen_arm), so the 3D arm follows the leader closely but is
    stopped by the table, the trays and the lamps. The simulated gripper is a torque-limited
    actuator (see sim_grasp_assist), so a fully closed leader simply squeezes the lamp, like a
    real follower whose servo stalls on it.
    """
    world, session = app.w, app.session
    app.tick_n += 1
    action, stamp = (None, 0.0) if app.reader is None else app.reader.get()
    fresh = action is not None and now - stamp < sim.STALE_S
    if session.recording and not fresh:
        session.pause()
        app.log('[LEADER] signal lost -> recording paused (check the USB cable), resume with P')
    if session.recording and getattr(app, '_moved_lamps', None):
        app._moved_lamps = set()  # the episode started from the dragged poses; later resets use the reset poses
    due = frames_due(app, now)
    images = None
    if session.recording and due == 0:
        return  # early tick: nothing to record or simulate yet
    if session.recording or app.tick_n % 3 == 0:
        start = sim.time.perf_counter()
        images = app.camrig.render(world.data, app.get_gl())
        app.ms['cam'] += (1e3 * (sim.time.perf_counter() - start) - app.ms['cam']) * 0.1
        app.last_imgs = images
    link = getattr(app, '_policy_link', None)
    if link is not None:
        serve_policy(app, link)
    if session.recording and fresh:
        state = app.jmap.state(world.data)
        copies = max(1, min(due, session.max_frames - session.frames))
        for _ in range(copies):
            session.add_frame(state, action, images)
        if copies > 1:
            app._dup_frames = getattr(app, '_dup_frames', 0) + copies - 1
            if now - getattr(app, '_dup_logged', 0.0) > 10.0:
                app._dup_logged = now
                app.log(f'[REC] loop slower than {app.fps} fps: {app._dup_frames} frame(s) repeated so far '
                        'to keep the video at real speed (choose the NVIDIA GPU / close other programs)')
    session.tick(now)
    if fresh:
        app.q_tgt = app.jmap.to_sim(action)
    start = sim.time.perf_counter()
    app.jmap.apply(world.data, app.q_tgt)
    assist, events = app._grasp, []
    data = world.data
    with app.lock:
        drag = app.drag
        if assist.held is not None and drag and drag.get('kind') == 'lamp' and drag.get('key') == assist.held:
            assist.release(data)
            events.append('release')
        for _ in range(app.n_sub * due):  # 1/fps of simulated time per elapsed real period
            app.jmap.apply(data, app.q_tgt)  # refresh the gravity feed-forward every step
            app.apply_drag()
            sim.mujoco.mj_step(world.model, data)
            event = assist.update(data, app.q_tgt[5])
            if event:
                events.append((event, assist.held))
    for event in events:
        if isinstance(event, tuple) and event[0] == 'grasp':
            app.log(f'[GRIP] lamp {event[1]} held by the gripper (grasp assist)')
        else:
            app.log('[GRIP] lamp released')
    app.ms['phys'] += (1e3 * (sim.time.perf_counter() - start) - app.ms['phys']) * 0.1


def serve_policy(app, link):
    """Policy mode, every control tick: reset the scene when a run asks for it, then render the cameras the model
    needs and hand them (with the joint state, in dataset units) to the waiting inference worker."""
    if link.reset_request:
        link.reset_request = False
        reset_all(app)
    if not link.wants_frame():
        return
    rig, names = app.camrig, app.camrig.names
    wanted = [n for n in link.cams if n in rig.cams]
    if not wanted:
        return
    start = sim.time.perf_counter()
    try:
        rig.names = wanted
        images = rig.render(app.w.data, app.get_gl())
    finally:
        rig.names = names
    app.ms['cam'] += (1e3 * (sim.time.perf_counter() - start) - app.ms['cam']) * 0.1
    link.publish(app.jmap.state(app.w.data), {k: v.copy() for k, v in images.items()})


def render_gripper_preview(app):
    if app.tick_n % 3 != 0 or app._grip_preview_failed:
        return
    try:
        tip, rotation = app.w.rob.pinch()
        # The pinch site uses the gripper frame; -Z points toward the fingertips.
        forward = -rotation[:, 2]
        up = rotation[:, 1]
        position = tip - forward * 0.06
        def set_view(scene):
            for camera in (scene.camera[0], scene.camera[1]):
                camera.pos[:] = position
                camera.forward[:] = forward
                camera.up[:] = up
                camera.frustum_top *= 1.35
                camera.frustum_bottom *= 1.35
                camera.frustum_width *= 1.35
        width, height = app._grip_preview_size
        pixels = app.get_gl().render(app.w.data, app._grip_preview_camera, app.camrig.opt,
                                     width, height, set_view)
        app._grip_preview_photo = sim.to_photo(pixels, app._grip_preview_photo, app._grip_preview_size)
        x = max(8, app.canvas.winfo_width() - width - 14)
        y = 12
        app.canvas.coords(app._grip_preview_bg, x - 2, y - 2, x + width + 2, y + height + 2)
        app.canvas.coords(app._grip_preview_image, x, y)
        app.canvas.coords(app._grip_preview_label, x + 6, y + 4)
        cx, cy = x + width / 2, y + height / 2
        app.canvas.coords(app._grip_preview_cross_h, cx - 8, cy, cx + 8, cy)
        app.canvas.coords(app._grip_preview_cross_v, cx, cy - 8, cx, cy + 8)
        app.canvas.coords(app._grip_guide_bg, x, y + height - 45, x + width, y + height)
        app.canvas.coords(app._grip_guide_text, x + 5, y + height - 41)
        message, aligned = gripper_guidance(app, tip, rotation)
        app.canvas.itemconfig(app._grip_guide_text, text=message, fill='#8af5b2' if aligned else '#ffe4a3')
        app.canvas.itemconfig(app._grip_preview_image, image=app._grip_preview_photo)
    except Exception as exc:
        app._grip_preview_failed = True
        app.log(f'[CAM] Gripper preview unavailable: {exc}')


def scene_signature(app):
    """Tray centres and lamp poses as one vector (compared with scene_changed)."""
    data = layouts.capture(app)
    return sim.np.array(data['black_xy'] + data['brown_xy'] + [v for _, pose in sorted(data['lamps'].items()) for v in pose])


def scene_changed(app):
    """Moved more than 3 mm (or tilted a few degrees) since the last save? New layouts always count as changed."""
    saved = getattr(app, 'scene_saved_sig', None)
    now = scene_signature(app)
    if saved is None or saved.shape != now.shape:
        return True
    diff = sim.np.abs(now - saved)
    lamp = diff[4:].reshape(-1, 7)
    return bool(diff[:4].max(initial=0) > 0.003 or lamp[:, :2].max(initial=0) > 0.003 or lamp[:, 3:].max(initial=0) > 0.05)


def add_setup_toolbar(app):
    """Toolbar of the scene setup mode: drag lamps and trays in the 3D view, then save the arrangement."""
    win = tk.Toplevel(app)
    win.title('SkyNex · Bố trí cảnh')
    win.attributes('-topmost', True)
    win.resizable(False, False)
    win.configure(bg='#111c2d')
    win.geometry('+60+60')
    win.protocol('WM_DELETE_WINDOW', win.iconify)
    tk.Label(win, text=f'Bố trí cảnh: {SCENE_NAME}', bg='#111c2d', fg='#7fe0c4', anchor='w', padx=10,
             font=('Segoe UI', 10, 'bold')).pack(fill='x', pady=(6, 0))
    tk.Label(win, text='Giữ chuột trái trên đèn hoặc khay rồi kéo để di chuyển · chuột phải xoay góc nhìn\n'
                       'Nên đặt khay trước rồi mới đặt đèn (dời khay đen sẽ dựng lại khay). Không ghi dữ liệu ở chế độ này.',
             bg='#111c2d', fg='#9fb3c8', anchor='w', justify='left', padx=10).pack(fill='x')
    status = tk.StringVar(value='')
    tk.Label(win, textvariable=status, bg='#111c2d', fg='#dce9f4', anchor='w', padx=10, pady=4).pack(fill='x')
    row = tk.Frame(win, bg='#111c2d', padx=5, pady=4)
    row.pack()
    buttons = {}
    def button(key, text, command, accent=False):
        widget = tk.Button(row, text=text, command=command, padx=8, pady=5, relief='flat',
                           bg='#1f7a5c' if accent else '#24364b', fg='white', activebackground='#38566a',
                           activeforeground='white')
        widget.pack(side='left', padx=3)
        buttons[key] = widget
    app.scene_dirty = False
    app.scene_saved_sig = None
    if SCENE_FILE and SCENE_LAYOUT == SCENE_FILE and getattr(app, 'scene_layout', None) is not None:
        # editing a saved layout: unchanged until something is moved (compare with the file, not the settled physics)
        saved = app.scene_layout
        app.scene_saved_sig = sim.np.array(list(saved['black_xy']) + list(saved['brown_xy']) +
                                           [v for _, pose in sorted(saved['lamps'].items()) for v in pose])
    note = {'text': '', 'until': 0.0}
    def tell(text, seconds=6.0):
        note.update(text=text, until=sim.time.time() + seconds)

    def save_scene():
        if app.drag:
            return False
        try:
            with app.lock:
                path, data = layouts.save(app, SCENE_NAME, SCENE_FILE or None)
        except (ValueError, OSError, RuntimeError) as exc:
            messagebox.showerror('SkyNex', f'Không lưu được bố trí: {exc}', parent=win)
            return False
        app.scene_saved_sig = scene_signature(app)
        app.scene_saved_at = data['saved_at']
        app.log(f'[SCENE] layout "{SCENE_NAME}" saved to {path}')
        tell(f'Đã lưu "{SCENE_NAME}" lúc {data["saved_at"][-8:]} · chọn bố trí này trong SkyNex khi thu dữ liệu')
        write_status(app, force=True)
        return True
    button('save', '💾 Lưu bố trí', save_scene, accent=True)

    def lamps_to_black_tray():
        app.scene_layout = None
        reset_all(app)
        tell('4 đèn đã về lưới trong khay đen')
    button('default', 'Đèn về khay đen', lamps_to_black_tray)

    def back_to_opened():
        app.scene_layout = app.start_layout
        reset_all(app)
        tell('Đèn đã về vị trí lúc mở (khay giữ nguyên chỗ hiện tại)')
    button('opened', 'Đèn về lúc mở', back_to_opened)
    returning = False

    def return_to_skynex():
        nonlocal returning
        if app.scene_dirty:
            win.attributes('-topmost', False)
            try:
                answer = messagebox.askyesnocancel('SkyNex', f'Bố trí "{SCENE_NAME}" chưa được lưu.\n\n'
                                                   'Có = lưu rồi về SkyNex · Không = bỏ thay đổi · Huỷ = ở lại', parent=win)
            finally:
                win.attributes('-topmost', True)
            if answer is None or (answer and not save_scene()):
                return
        returning = True
        open_skynex(app, 'collect', '/?collect=collect')
        app.on_close()
    button('return', '← Về SkyNex', return_to_skynex)

    def refresh():
        if returning or not win.winfo_exists():
            return
        if not app.drag:
            app.scene_dirty = scene_changed(app)
        buttons['save'].configure(state='disabled' if app.drag else 'normal')
        if note['text'] and sim.time.time() < note['until'] and not app.scene_dirty:
            status.set(note['text'])
        elif note['text'] and sim.time.time() < note['until']:
            status.set(note['text'] + ' · chưa lưu')
        elif app.scene_dirty:
            status.set('Có thay đổi chưa lưu · bấm "Lưu bố trí"')
        else:
            saved = getattr(app, 'scene_saved_at', '')
            status.set(f'Đã lưu {saved}' if saved else 'Chưa có thay đổi')
        write_status(app)
        sync_calibration_offsets(app)
        win.after(300, refresh)
    refresh()


def apply_scene_layout(app):
    """setup_world() takes the lamp homes from the freshly built world (2 x 2 grid in the black tray); with a saved
    layout every reset returns the lamps to the saved poses instead. Runs again after a rebuild (black tray moved)."""
    if not hasattr(app, 'scene_layout'):
        app.scene_layout = app.start_layout = None
        if SCENE_LAYOUT:
            try:
                app.scene_layout = app.start_layout = layouts.load(SCENE_LAYOUT)
                app.scene_saved_at = app.scene_layout.get('saved_at', '')
                app.log(f'[SCENE] layout "{app.scene_layout.get("name", "")}" loaded from {SCENE_LAYOUT}')
            except (OSError, ValueError, KeyError, TypeError) as exc:
                app.log(f'[SCENE] layout {SCENE_LAYOUT} not used: {exc}')
        app.start_trays = (tuple(app.w.black_xy), tuple(app.w.brown_xy))  # built from the layout / default
    if app.scene_layout is not None:
        app.reset_lamps()


def lamps_not_ready(app):
    """Lamps that cannot be pinned yet: in the gripper, lifted or still settling after a drag."""
    grasp = getattr(app, '_grasp', None)
    held = {grasp.held} if grasp is not None and grasp.held is not None else set()
    return sorted(held | set(layouts.lamps_in_air(app)))


def pin_when_still(app, tell, allowed, on_pinned, tries=0):
    """📌: the lamps as they are now become the reset pose. A lamp just dropped needs a few tenths of a second
    to come to rest, so wait for it (up to 2 s) instead of refusing the click."""
    if not allowed():
        return
    busy = lamps_not_ready(app)
    if busy and tries < 8:
        tell(f'Đợi đèn {", ".join(map(str, busy))} nằm yên rồi ghim…', 1.0)
        app.after(250, lambda: pin_when_still(app, tell, allowed, on_pinned, tries + 1))
        return
    if busy:
        tell(f'Đèn {", ".join(map(str, busy))} đang bị gắp hoặc chưa nằm yên · thả xuống rồi bấm lại')
        return
    try:
        with app.lock:
            app.scene_layout = layouts.pin_current(app, 'đã ghim (chưa lưu)')
    except ValueError as exc:
        tell(f'Không giữ được vị trí: {exc}')
        return
    app._moved_lamps = set()
    app.log('[SCENE] current lamp positions kept for the next episodes')
    on_pinned()


def reset_all(app):
    """An explicit reset (button): every lamp goes to its reset pose, including the ones the user just dragged."""
    app._moved_lamps = set()
    app.reset_lamps()


def keep_dragged_lamps(original_reset_lamps):
    """Automatic resets (start of a session, 'Tiếp tục ghi', Space) leave the lamps the user dragged since the last
    episode where they were put: what is seen in 3D is what the next episode starts from. Pin (📌) to keep a
    position for all the following episodes; reset_all() for a reset that moves every lamp."""
    def reset_lamps(self):
        w = self.w
        moved = getattr(self, '_moved_lamps', set())
        keep = {i: w.data.qpos[w.lamp_qadr[i]:w.lamp_qadr[i] + 7].copy() for i in moved if i in w.lamp_qadr}
        original_reset_lamps(self)
        if keep:
            with self.lock:
                for i, pose in keep.items():
                    a, da = w.lamp_qadr[i], w.lamp_dadr[i]
                    w.data.qpos[a:a + 7] = pose
                    w.data.qvel[da:da + 6] = 0.0
                sim.mujoco.mj_forward(w.model, w.data)
            self.log(f'[SCENE] lamp(s) {sorted(keep)} kept where they were dragged')
    return reset_lamps


def track_dragged_lamps(original_on_press):
    def on_press(self, e):
        original_on_press(self, e)
        drag = self.drag
        if drag and drag.get('kind') == 'lamp':
            if not hasattr(self, '_moved_lamps'):
                self._moved_lamps = set()
            self._moved_lamps.add(drag['key'])
    return on_press


def keep_lamps_on_rebuild(original_hard_reset):
    """Moving the (static) black tray rebuilds the world, which would throw away the lamps the user already placed.
    Put them back: lamps standing in the black tray move with it (a pinned pose in the tray too), the others stay
    where they were."""
    def hard_reset(self, black_xy=None, brown_xy=None):
        w = self.w
        poses = {i: w.data.qpos[a:a + 7].copy() for i, a in w.lamp_qadr.items()}
        in_tray = set(self.lamps_on_tray('black'))
        old_black = sim.np.array(w.black_xy)
        original_hard_reset(self, black_xy, brown_xy)
        w = self.w
        if w is None or not hasattr(w, 'lamp_qadr'):
            return
        delta = sim.np.array(w.black_xy) - old_black
        layout = getattr(self, 'scene_layout', None)
        if layout is not None and sim.np.hypot(*delta) > 1e-6:
            lamps = {}
            for i, target in layout['lamps'].items():
                target = sim.np.array(target, dtype=float)
                if i in in_tray and i in poses and sim.np.hypot(*(target[:2] - poses[i][:2])) < 0.01:
                    target[:2] += delta  # pinned in the tray: the pin moves with the tray
                lamps[i] = target
            self.scene_layout = {**layout, 'lamps': lamps}  # a copy: the opening layout stays as it was
        with self.lock:
            for i, a in w.lamp_qadr.items():
                if i not in poses:
                    continue
                pose = poses[i].copy()
                if i in in_tray:
                    pose[:2] += delta
                w.data.qpos[a:a + 7] = pose
                w.data.qpos[a + 2] += 0.002
                w.data.qvel[w.lamp_dadr[i]:w.lamp_dadr[i] + 6] = 0.0
            sim.mujoco.mj_forward(w.model, w.data)
    return hard_reset


def no_recording_in_setup(original):
    def blocked(self, e=None):
        if e is not None and self.typing(e):
            return
        self.log('[SCENE] recording is not available in this mode (scene setup / model run)')
    return blocked


def add_policy_toolbar(app):
    """Toolbar while a SkyNex model drives the simulator: arrange / reset the scene between runs, go back."""
    link = app._policy_link
    win = tk.Toplevel(app)
    win.title('SkyNex · Model mô phỏng')
    win.attributes('-topmost', True)
    win.resizable(False, False)
    win.configure(bg='#111c2d')
    win.geometry('+60+60')
    win.protocol('WM_DELETE_WINDOW', win.iconify)
    tk.Label(win, text='Chạy model trong mô phỏng', bg='#111c2d', fg='#7fe0c4', anchor='w', padx=10,
             font=('Segoe UI', 10, 'bold')).pack(fill='x', pady=(6, 0))
    status = tk.StringVar(value='')
    tk.Label(win, textvariable=status, bg='#111c2d', fg='#dce9f4', anchor='w', padx=10, pady=4).pack(fill='x')
    row = tk.Frame(win, bg='#111c2d', padx=5, pady=4)
    row.pack()
    buttons = {}
    note = {'text': '', 'until': 0.0}
    def tell(text, seconds=6.0):
        note.update(text=text, until=sim.time.time() + seconds)
    def button(key, text, command):
        widget = tk.Button(row, text=text, command=command, padx=8, pady=5, relief='flat',
                           bg='#24364b', fg='white', activebackground='#38566a', activeforeground='white')
        widget.pack(side='left', padx=3)
        buttons[key] = widget
    def idle():
        return not link.active and not app.drag

    def reset_scene():
        if idle():
            app.scene_layout = None
            reset_all(app)
            tell('Đèn đã về khay đen')
    button('reset', 'Reset cảnh', reset_scene)

    def pin():
        pin_when_still(app, tell, idle, lambda: tell('📌 Đã ghim · "Đặt lại cảnh trước khi chạy" sẽ đưa đèn về đây'))
    button('pin', '📌 Giữ vị trí này', pin)

    def back_to_start():
        if not idle():
            return
        black, brown = app.start_trays
        w = app.w
        with app.lock:
            if sim.np.hypot(brown[0] - w.brown_xy[0], brown[1] - w.brown_xy[1]) > 1e-6:
                app.move_tray('brown', brown, [])
            if w.black_live and sim.np.hypot(black[0] - w.black_xy[0], black[1] - w.black_xy[1]) > 1e-6:
                app.move_tray('black', black, [])
        if not w.black_live and sim.np.hypot(black[0] - w.black_xy[0], black[1] - w.black_xy[1]) > 1e-6:
            app.hard_reset(black_xy=black)
        app.scene_layout = app.start_layout
        reset_all(app)
        app.sync_entries()
        tell('Khay và đèn đã về như lúc mở simulator')
    button('start_layout', '↺ Bố trí lúc mở', back_to_start)
    returning = False

    def return_to_skynex():
        nonlocal returning
        if link.active and not messagebox.askyesno(
                'SkyNex', 'Model đang điều khiển tay robot. Đóng simulator sẽ dừng phiên chạy.\n\nVẫn đóng?', parent=win):
            return
        returning = True
        open_skynex(app, 'models')
        app.on_close()
    button('return', '← Về SkyNex', return_to_skynex)
    tk.Label(win, text='Bấm "Chạy" trong SkyNex để model điều khiển tay; giữa các lần chạy có thể kéo đèn/khay bằng chuột trái.',
             bg='#111c2d', fg='#7f93a8', anchor='w', padx=10).pack(fill='x', pady=(0, 4))

    def refresh():
        if returning or not win.winfo_exists():
            return
        for key, widget in buttons.items():
            widget.configure(state='normal' if key == 'return' or idle() else 'disabled')
        if note['text'] and sim.time.time() < note['until']:
            text = note['text']
        elif link.active:
            model = link.run_info.get('model', '')
            text = f'● Model {model} đang điều khiển · {link.command_fps():.0f} lệnh/giây'
        elif link.clients:
            text = 'Đã kết nối SkyNex · đang nạp model / chờ hình camera…'
        else:
            text = 'Chờ SkyNex chạy model (bấm "Chạy" trong trang Chạy model)'
        status.set(text)
        write_status(app)
        win.after(300, refresh)
    refresh()


def add_toolbar(app):
    if SCENE_MODE == 'policy':
        return add_policy_toolbar(app)
    if SCENE_MODE == 'setup':
        return add_setup_toolbar(app)
    win = tk.Toplevel(app)
    win.title('SkyNex · Collect')
    win.attributes('-topmost', True)
    win.resizable(False, False)
    win.configure(bg='#111c2d')
    win.geometry('+60+60')
    win.protocol('WM_DELETE_WINDOW', win.iconify)
    status = tk.StringVar(value='Chưa kết nối Leader')
    label = tk.Label(win, textvariable=status, bg='#111c2d', fg='#dce9f4', anchor='w', padx=10, pady=6)
    label.pack(fill='x')
    row = tk.Frame(win, bg='#111c2d', padx=5, pady=4)
    row.pack()
    buttons = {}
    def button(key, text, command):
        widget = tk.Button(row, text=text, command=command, padx=8, pady=5, relief='flat',
                           bg='#24364b', fg='white', activebackground='#38566a', activeforeground='white')
        widget.pack(side='left', padx=3)
        buttons[key] = widget
    button('start', '● Bắt đầu ghi', app.k_space)
    button('save', 'Lưu episode', app.k_next)

    def continue_recording():
        session = app.session
        if session.state != sim.Session.RESET or session.continue_at is not None:
            return
        if session.cfg.auto_reset and not session.reset_applied:
            app.reset_lamps()
            session.reset_applied = True
        session.continue_at = sim.time.perf_counter() + session.cfg.reset_time
    button('continue', '▶ Tiếp tục ghi', continue_recording)
    button('redo', 'Ghi lại', app.k_rerecord)
    def reset_scene():
        """Every lamp, wherever it is, back into the black tray (the tray stays where it was moved to)."""
        if app.session.state in (sim.Session.IDLE, sim.Session.RESET, sim.Session.DONE) and not app.drag:
            app.scene_layout = None  # also drops a pinned position: the next resets use the black tray too
            reset_all(app)
            tell('Đèn đã về khay đen · các lần reset sau cũng về khay đen')
            if app.session.state == sim.Session.RESET:
                app.session.reset_applied = True
    button('reset', 'Reset cảnh', reset_scene)
    button('pause', 'Tạm dừng', app.k_pause)
    button('stop', 'Kết thúc', app.k_stop)
    returning = False

    def return_to_skynex():
        nonlocal returning
        if app.session.active and app.session.state != sim.Session.SAVING:
            win.attributes('-topmost', False)
            try:
                app.k_stop()
            finally:
                win.attributes('-topmost', True)
            if app.session.state in (sim.Session.REC, sim.Session.PAUSED, sim.Session.RESET):
                return
        returning = True
        def finish_when_saved():
            if app.session.active:
                app.after(250, finish_when_saved)
                return
            if app.session.err:
                messagebox.showerror('SkyNex', 'Lưu dataset gặp lỗi. Xem log trong simulator trước khi thoát.', parent=win)
                nonlocal returning
                returning = False
                return
            open_skynex(app, 'collect')
            app.on_close()
        finish_when_saved()

    button('return', '← Về SkyNex', return_to_skynex)

    def upload():
        """Uploading happens in SkyNex: it shows the dataset, the account and asks for confirmation."""
        open_skynex(app, 'upload', '/?dataset=upload')  # preview, then upload in the dataset manager
        status.set('Đã mở SkyNex · xác nhận upload trên trình duyệt')

    button('upload', 'Upload HF', upload)

    # ---- object positions between episodes (drag in 3D, then pin / back to the start / save)
    row2 = tk.Frame(win, bg='#111c2d', padx=5, pady=2)
    row2.pack(fill='x')
    tk.Label(row2, text='Vị trí vật:', bg='#111c2d', fg='#9fb3c8').pack(side='left', padx=(5, 2))
    def button2(key, text, command, tip):
        widget = tk.Button(row2, text=text, command=command, padx=7, pady=3, relief='flat',
                           bg='#1b2a3d', fg='white', activebackground='#38566a', activeforeground='white')
        widget.pack(side='left', padx=3)
        buttons[key] = widget
        widget.bind('<Enter>', lambda e: hint.set(tip))
        widget.bind('<Leave>', lambda e: hint.set(''))
    hint = tk.StringVar(value='')
    note = {'text': '', 'until': 0.0}
    def tell(text, seconds=6.0):
        note.update(text=text, until=sim.time.time() + seconds)

    def layout_editable():
        return app.can_edit() and not app.drag and app.session.state != sim.Session.SAVING

    def after_new_home():
        """The scene now matches the reset pose: 'Tiếp tục ghi' must not reset it again."""
        if app.session.state == sim.Session.RESET:
            app.session.reset_applied = True

    def pinned():
        after_new_home()
        tell('📌 Đã ghim · mọi episode sau bắt đầu với đèn ở đúng chỗ này ("Reset cảnh" để bỏ ghim)')

    def pin():
        pin_when_still(app, tell, layout_editable, pinned)
    button2('pin', '📌 Giữ vị trí này', pin,
            'Ghim vị trí đèn đang thấy: các lần reset sau đưa đèn về đúng chỗ này (kể cả khi dời khay). "Reset cảnh" bỏ ghim')

    def back_to_start():
        """Trays back to where they were when the simulator opened, lamps to their first poses; drops the pin."""
        if not layout_editable():
            return
        black, brown = app.start_trays
        w = app.w
        with app.lock:
            if sim.np.hypot(brown[0] - w.brown_xy[0], brown[1] - w.brown_xy[1]) > 1e-6:
                app.move_tray('brown', brown, [])
            if w.black_live and sim.np.hypot(black[0] - w.black_xy[0], black[1] - w.black_xy[1]) > 1e-6:
                app.move_tray('black', black, [])
        if not w.black_live and sim.np.hypot(black[0] - w.black_xy[0], black[1] - w.black_xy[1]) > 1e-6:
            app.hard_reset(black_xy=black)  # static black tray: rebuilt at its first place
        app.scene_layout = app.start_layout
        reset_all(app)
        app.sync_entries()
        after_new_home()
        tell('Khay và đèn đã về như lúc mở simulator')
    button2('start_layout', '↺ Bố trí lúc mở', back_to_start, 'Khay đen, khay nâu và đèn về đúng như lúc mở simulator')

    def save_layout():
        if not layout_editable() or os.environ.get('SKYNEX_DATA_DIR') is None:
            return
        held = lamps_not_ready(app)
        if held:
            tell(f'Đèn {", ".join(map(str, held))} đang bị gắp hoặc chưa nằm yên · thả xuống rồi bấm lại')
            return
        from tkinter import simpledialog
        win.attributes('-topmost', False)
        try:
            name = simpledialog.askstring('SkyNex', 'Tên bố trí (dùng lại khi thu dữ liệu lần sau):', parent=win)
        finally:
            win.attributes('-topmost', True)
        name = (name or '').strip()[:60]
        if not name:
            return
        try:
            with app.lock:
                app.scene_layout = layouts.pin_current(app, name)
                path, data = layouts.save(app, name)
        except (ValueError, OSError, RuntimeError) as exc:
            tell(f'Không lưu được bố trí: {exc}')
            return
        app._moved_lamps = set()
        after_new_home()
        app.log(f'[SCENE] layout "{name}" saved to {path}')
        tell(f'Đã lưu bố trí "{name}" · các episode sau reset về đây; chọn lại được trong SkyNex')
    button2('save_layout', '💾 Lưu bố trí…', save_layout, 'Giữ vị trí này và lưu thành bố trí có tên để dùng cho lần thu sau')
    pin_state = tk.StringVar(value='')
    tk.Label(row2, textvariable=pin_state, bg='#111c2d', fg='#f2c46d', anchor='e').pack(side='right', padx=6)
    tk.Label(win, textvariable=hint, bg='#111c2d', fg='#7f93a8', anchor='w', padx=10).pack(fill='x', pady=(0, 4))

    def where_reset():
        """Shown all the time: where the next reset puts the lamps."""
        layout = app.scene_layout
        moved = sorted(i for i in getattr(app, '_moved_lamps', set()) if i in app.w.lamp_qadr)
        text = ('Reset về: 📌 ' + str(layout.get('name') or 'chỗ đã ghim')) if layout is not None else 'Reset về: khay đen'
        if moved and app.session.state in (sim.Session.IDLE, sim.Session.RESET):
            text += f' · giữ đèn vừa kéo ({", ".join(map(str, moved))})'
        return text

    def refresh():
        if not win.winfo_exists():
            return
        s = app.session
        st = s.state
        idle = st in (sim.Session.IDLE, sim.Session.DONE)
        waiting = st == sim.Session.RESET and s.continue_at is None
        enabled = {
            'start': idle and app.reader is not None and app.leader_fresh(),
            'save': st in (sim.Session.REC, sim.Session.PAUSED),
            'continue': waiting,
            'redo': st in (sim.Session.REC, sim.Session.PAUSED) or (st == sim.Session.RESET and s.pending),
            'reset': st in (sim.Session.IDLE, sim.Session.RESET, sim.Session.DONE),
            'pause': st in (sim.Session.REC, sim.Session.PAUSED),
            'stop': st in (sim.Session.REC, sim.Session.PAUSED, sim.Session.RESET),
            'upload': st == sim.Session.DONE and not s.err and s.n_done > 0,
            'return': not returning,
            'pin': layout_editable(), 'start_layout': layout_editable(),
            'save_layout': layout_editable() and bool(os.environ.get('SKYNEX_DATA_DIR')),
        }
        if returning:
            for key in enabled:
                enabled[key] = False
        for name, widget in buttons.items():
            widget.configure(state='normal' if enabled[name] else 'disabled')
        buttons['pause'].configure(text='Tiếp tục' if st == sim.Session.PAUSED else 'Tạm dừng')
        buttons['continue'].configure(bg='#1f7a5c' if waiting else '#24364b')
        if st == sim.Session.REC:
            text = f'● Đang ghi episode {s.n_done + 1}/{s.cfg.n_episodes} · {s.frames} frame'
        elif st == sim.Session.PAUSED:
            text = f'Đang tạm dừng · episode {s.n_done + 1}/{s.cfg.n_episodes}'
        elif st == sim.Session.RESET and s.continue_at is not None:
            left = max(0.0, s.continue_at - sim.time.perf_counter())
            text = f'Chuẩn bị · episode {s.n_done + 2 if s.pending else s.n_done + 1} bắt đầu sau {left:.0f} s'
        elif st == sim.Session.RESET:
            text = (f'Xong episode {s.n_done + 1}/{s.cfg.n_episodes} · bấm "Tiếp tục ghi" hoặc "Ghi lại"'
                    if s.pending else 'Bấm "Tiếp tục ghi" để ghi lại episode')
            if not app.drag and getattr(app, '_moved_lamps', None):
                text = ('Đèn vừa kéo giữ nguyên cho episode tới · bấm "📌 Giữ vị trí này" để giữ cho mọi episode sau, '
                        '"Reset cảnh" để đưa hết về khay đen')
        elif st == sim.Session.SAVING:
            text = 'Đang lưu dataset…'
        elif st == sim.Session.DONE:
            text = 'Lỗi hoàn tất dataset · xem log trong simulator' if s.err else f'Đã kết thúc · lưu {s.n_done} episode · có thể Upload HF'
        else:
            text = 'Sẵn sàng ghi' if app.reader and app.leader_fresh() else 'Chưa kết nối Leader'
            if st == sim.Session.IDLE and not app.drag and getattr(app, '_moved_lamps', None):
                text = ('Đèn vừa kéo giữ nguyên cho episode đầu · bấm "📌 Giữ vị trí này" để giữ cho mọi episode sau')
        if note['text'] and sim.time.time() < note['until']:
            text = note['text']
        pin_state.set(where_reset())
        if not status.get().startswith('Đã mở SkyNex') or st != sim.Session.DONE:
            status.set(text)
        write_status(app)
        sync_calibration_offsets(app)  # also after a recalibration while connected
        win.after(250, refresh)
    refresh()


if __name__ == '__main__':
    original_build = sim.App.build_ui
    original_render = sim.App.render_display
    original_setup_world = sim.App.setup_world
    original_reset_lamps = sim.App.reset_lamps
    original_add_pads = sim.pp.add_fingertip_pads
    def add_pads_and_grasp_welds(spec):
        original_add_pads(spec)
        add_grasp_welds(spec)
    def setup_world_with_grasp_assist(self, *args, **kwargs):
        original_setup_world(self, *args, **kwargs)
        tune_contacts(self.w.model)
        stiffen_arm(self)
        self._grasp = GraspAssist(self.w.model)
        if not self._grasp.available:
            self.log('[GRIP] grasp welds missing from the model -> grasp assist disabled')
        try:
            self._place_guide = PlaceGuide.from_sim(self.w.model, sim.pp)
        except Exception as exc:
            self._place_guide = None
            self.log(f'[GUIDE] placement guide disabled: {exc}')
        layouts.remember_defaults(self)
        apply_scene_layout(self)
    def reset_lamps_releasing_grasp(self):
        with self.lock:
            self._grasp.release(self.w.data)
        if hasattr(self, 'default_lamp_home'):
            layouts.set_reset_homes(self)  # pinned poses (absolute) or the black tray where it is now
        original_reset_lamps(self)
    sim.pp.add_fingertip_pads = add_pads_and_grasp_welds
    sim.Session.continue_at = None
    sim.open_dataset = open_dataset_streaming(sim.open_dataset)
    preload_dataset_code()
    sim.Session.tick = tick_waiting_for_continue(sim.Session.tick)
    sim.Session.rerecord = rerecord_cancels_countdown(sim.Session.rerecord)
    sim.App.reset_lamps = keep_dragged_lamps(reset_lamps_releasing_grasp)
    sim.App.on_press = track_dragged_lamps(sim.App.on_press)
    sim.App.hard_reset = keep_lamps_on_rebuild(sim.App.hard_reset)  # moving the black tray keeps the lamps placed
    def build_with_toolbar(self):
        original_build(self)
        add_gripper_preview(self)
        add_toolbar(self)
        watch_skynex(self)
    original_gl_render = sim.GLView.render
    guide_target = {}
    def gl_render_with_place_guide(gl, data, camera, option, w, h, scene_hook=None):
        app = guide_target.get('app')
        if app is not None and scene_hook is None and camera is app.cam:  # the 3D window only, not the recorded cameras
            guide = getattr(app, '_place_guide', None)
            grasp = getattr(app, '_grasp', None)
            if guide is not None:
                scene_hook = lambda scn: guide.draw(scn, data, grasp.held if grasp is not None else None)
        return original_gl_render(gl, data, camera, option, w, h, scene_hook)
    def render_with_gripper_preview(self):
        guide_target['app'] = self
        try:
            original_render(self)
        finally:
            guide_target.pop('app', None)
        render_gripper_preview(self)
    original_panels = sim.App.update_panels
    def update_panels_with_guide(self):
        guide = getattr(self, '_place_guide', None)
        grasp = getattr(self, '_grasp', None)
        text = guide.text if guide is not None and grasp is not None and grasp.held is not None else ''
        if not text:
            return original_panels(self)
        extra = self.hud_extra
        self.hud_extra = (extra + '\n' if extra else '') + text
        try:
            original_panels(self)
        finally:
            self.hud_extra = extra
    sim.GLView.render = gl_render_with_place_guide
    sim.App.update_panels = update_panels_with_guide
    original_start_reader = sim.App.start_reader
    def start_reader_with_calibration_offsets(self):
        sync_calibration_offsets(self)
        original_start_reader(self)
    sim.App.start_reader = start_reader_with_calibration_offsets
    sim.App.build_ui = build_with_toolbar
    sim.App.render_display = render_with_gripper_preview
    sim.App.setup_world = setup_world_with_grasp_assist
    sim.App.control_tick = control_tick_with_grasp_assist
    if SCENE_MODE == 'policy':
        from sim_policy_bridge import PolicyLink
        link = PolicyLink(POLICY_PORT, POLICY_TOKEN)
        def no_leader(self, *args, **kwargs):
            self.reader = self._policy_link  # the model is the "leader"
        sim.App.start_reader = no_leader
        sim.App.on_connect = no_leader
        for key in ('k_space', 'k_next', 'k_rerecord'):
            setattr(sim.App, key, no_recording_in_setup(getattr(sim.App, key)))
        policy_build = sim.App.build_ui
        def build_with_policy_link(self):
            self._policy_link = link
            link.log = self.log
            self.reader = link
            policy_build(self)
            link.start()
        sim.App.build_ui = build_with_policy_link
    if SCENE_MODE == 'setup':
        for key in ('k_space', 'k_next', 'k_rerecord'):
            setattr(sim.App, key, no_recording_in_setup(getattr(sim.App, key)))
    sim.main()
