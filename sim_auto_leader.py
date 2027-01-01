"""Synthetic leader for recording scripted pick-and-place demonstrations in MuJoCo."""
import os
import threading
import time

import sim_act_style


MAX_ATTEMPTS = 3        # tries for a lamp at one place before it is left there
MAX_PICKS = 16          # tries in one run
SAME_SPOT_M = 0.015     # a lamp this close to an earlier position was not moved
EMPTY_GRIP_RAD = 0.02   # jaw angle on a lamp neck: about 0.04; a gripper that closes further holds nothing
HELD_SHIFT_M = 0.0038   # a held lamp stands this far from the pinch point, along the closing direction
FLOOR_Z = 0.001
LAMP_TOP_Z = 0.065      # below this pinch height the jaws are around a lamp and could knock it over
LOAD_S = 11.0           # the load phase of a run, with the first look of the camera, takes at least this long
REST_LOOK_S = (3.0, 3.6)  # time in the rest pose between two lamps
SCOUT_REACH_M, SCOUT_Z, SCOUT_TILT = 0.33, 0.14, 0.8   # the stretched arm: above the lamps, not beyond their tray
SCOUT_MARGIN_DEG = 15.0   # it stops this far before the direction of the lamp
SCOUT_SPEED, SWAY_SPEED = 0.9, 0.6   # rad/s, before speed_factor
APPROACH_S = 1.35       # from the stretched arm to above the lamp; with the way down 3-4 s until the jaws close
APPROACH_RUSH = 2.0     # pace of the way down
PLACE_RUSH, PLACE_WAIT = 1.3, 0.75   # above the hole: faster lines, shorter waits
OVER_TRAY = 0.2         # strength of the shaking while a held lamp is above a tray
CARRY_FACTOR = 1.47     # times pp.CARRY_SPEED with a lamp in the gripper (interactive demo)
RETURN_FACTOR = 1.5     # the way back to rest is faster
SAFE_PINCH_Z = 0.13     # a held lamp passes above the other lamps from this pinch height on


def scene_shown(app):
    """True once the web page has received the MuJoCo scene (or when no web page is used)."""
    return getattr(app, '_web_scene_sent', True)


class GraspMissed(RuntimeError):
    """The gripper closed on nothing."""


class VisionError(RuntimeError):
    """The top camera cannot tell where the lamps or holes are."""


class AutoLeader:
    """Publish the existing simulator planner's joint targets as leader actions."""

    name = 'Virtual leader · scene coordinates'
    calibrated = True

    def __init__(self, app, sim, interactive=False):
        self.app, self.sim = app, sim
        self._lock = threading.Lock()
        self._action = app.jmap.state(app.w.data)
        self._worker = None
        self._mode = None
        self._generation = 0
        self._stop = False
        self._result = None
        self._failed = False
        self.interactive = interactive
        if interactive:
            self.name = 'Virtual leader · top camera'
        self.control_state = 'running'
        self._rest_move = None
        self._clearing = None   # thread that frees the gripper before the arm folds
        self._seen = []         # lamps in the last top image
        self._holes = None      # sim_top_vision.HoleMap, kept between runs
        self.run_seconds = float(os.environ.get('SKYNEX_RUN_SECONDS') or 0)  # 0 = no limit
        self.run_left = self.run_seconds
        self._clock = None
        self.load_began = None  # the models load once the MuJoCo scene is on the screen
        self.started_at = None  # the robot starts to work: the run time counts from here, without pauses
        self.message = ''       # how the last run ended
        self.loading = False    # waiting for the YOLO models
        self.telemetry = None   # newest joint sample for the charts of the web page
        self._chart = {'time': 0.0, 'before': None, 'sent': -1.0, 'since': None, 'ticks': 0, 'images': 0, 'image': None}
        self.command_fps = self.camera_fps = None
        self.note = ''          # why the last run stopped
        # Match the LeaderReader interface used by the simulator status panel.
        self.rate = float(app.fps)
        self.err = None

    def get(self):
        with self._lock:
            action = self._action.copy()
        return action, time.perf_counter()

    def stop(self):
        self._stop = True

    def disconnect(self):
        self.stop()

    def pause_motion(self):
        if self.interactive and self.control_state == 'running':
            self.control_state = 'paused'

    def resume_motion(self):
        if self.interactive and self.control_state in ('paused', 'stopped', 'error'):
            self._failed = False
            if self.control_state != 'paused':  # a new run
                self.run_left, self.started_at, self.load_began = self.run_seconds, None, time.time()
                self.message = ''
                self.telemetry = None
                view = getattr(self.app, '_vision_window', None)
                if view is not None:  # every run starts with the YOLO boxes on the picture
                    view.enabled.set(True)
                self._chart.update(time=0.0, sent=-1.0)
            self.control_state = 'running'

    def run_info(self):
        """State of the run in the terms of a model session, for the web page."""
        state = self.control_state
        if state == 'running' and self.started_at is None:
            state = 'opening' if self.load_began is None else 'loading'
        return {'state': state, 'load_started_at': self.load_began, 'started_at': self.started_at,
                'elapsed': round(max(0.0, self.run_seconds - self.run_left), 1), 'duration': self.run_seconds,
                'updated_at': time.time(), 'message': self.note if state == 'error' else self.message,
                'telemetry': self.telemetry, 'command_fps': self.command_fps, 'camera_fps': self.camera_fps}

    def _sample_chart(self, now):
        """Commanded and simulated joint angles about 5 times per second, on a clock that stops during pauses."""
        chart = self._chart
        before, chart['before'] = chart['before'], now
        if self.started_at is None or self.control_state not in ('running', 'returning') or before is None:
            chart['since'] = None
            return
        chart['time'] += now - before
        image = self.app.last_imgs.get('top')
        if chart['since'] is None:
            chart.update(since=now, ticks=0, images=0, image=image)
        chart['ticks'] += 1
        if image is not chart['image']:
            chart['image'], chart['images'] = image, chart['images'] + 1
        span = now - chart['since']
        if span >= 1.0:
            self.command_fps, self.camera_fps = round(chart['ticks'] / span, 1), round(chart['images'] / span, 1)
            chart.update(since=now, ticks=0, images=0)
        if chart['time'] - chart['sent'] >= 0.18:
            chart['sent'] = chart['time']
            self.telemetry = {'time': round(chart['time'], 3),
                              'measured': [round(float(v), 3) for v in self.app.jmap.state(self.app.w.data)],
                              'target': [round(float(v), 3) for v in self.get()[0]]}

    def return_to_rest(self):
        if not self.interactive:
            return
        self._generation += 1
        self.control_state = 'returning'
        self._rest_move = None
        if self._needs_clearing():  # a lamp in the gripper, or the jaws down between the lamps
            self._clearing = threading.Thread(target=self._clear_before_rest, args=(self._generation, self._worker),
                                              daemon=True)
            self._clearing.start()

    def _update_rest(self):
        now = time.perf_counter()
        if self._rest_move is None:
            start = self.app.w.data.qpos[self.app.jmap.qadr].copy()
            end = self.app.rest_q.copy()
            duration = max(2.0, float(self.sim.np.max(self.sim.np.abs(end - start))) / 0.8)
            self._rest_move = (now, start, end, duration)
        began, start, end, duration = self._rest_move
        fraction = min(1.0, (now - began) / duration)
        smooth = fraction * fraction * (3 - 2 * fraction)
        with self._lock:
            self._action = self.app.jmap.to_leader(start + (end - start) * smooth).astype(self.sim.np.float32)
        if fraction >= 1:
            remaining = float(self.sim.np.max(self.sim.np.abs(self.app.w.data.qpos[self.app.jmap.qadr] - end)))
            if remaining < 0.06:
                self._rest_move = None
                self.control_state = 'stopped'
            elif now - began > duration + 5:
                self._rest_move = None
                self.control_state = 'error'
                self.app.log('[AUTO] Could not reach rest pose; check the scene and gripper.')

    def update(self):
        session = self.app.session
        now, before = time.monotonic(), self._clock
        self._clock = now
        if self.control_state == 'running' and self.started_at is not None and before is not None:
            self.run_left -= now - before
        if self.load_began is None and scene_shown(self.app):
            self.load_began = time.time()
        if self.interactive:
            self._sample_chart(now)
        if self.interactive and self.control_state == 'returning':
            if self._clearing is None or not self._clearing.is_alive():
                self._update_rest()
            return
        if self.interactive and self.control_state != 'running':
            return
        mode = ('record' if session.state in (session.REC, session.PAUSED)
                else 'demo' if session.state in (session.IDLE, session.DONE) else None)
        if mode != self._mode:
            self._generation += 1
            self._mode, self._failed = mode, False
            with self._lock:
                self._action = self.app.jmap.state(self.app.w.data)
                self._result = None

        with self._lock:
            result, self._result = self._result, None
        if result and result[0] == self._generation:
            if mode == 'record' and session.state == session.PAUSED:
                with self._lock:
                    self._result = result
                return
            if not result[1]:
                self._failed = True
                if self.interactive:
                    self.control_state = 'error'
                if mode == 'record' and session.recording:
                    session.pause()
            elif mode == 'record' and session.recording:
                self.app.log('[AUTO] Pick and place finished; save the episode and continue.')
                session.next()
                return
            elif self.interactive:  # every lamp is placed and the arm is in the rest pose
                self.app.log('[AUTO] Every lamp is in its hole; the run is complete.')
                self.message = 'All lamps are in the holes'
                self.control_state = 'stopped'
                return
            elif mode == 'demo':
                self.app.log('[AUTO] Pick and place finished; resetting the scene.')
                self.app.reset_lamps()

        if self.interactive and self.started_at is not None and self.run_seconds and self.run_left <= 0:
            self.run_left = 0.0
            self.message = 'Run time is over'
            self.app.log('[AUTO] The run time is over')
            self.return_to_rest()
            return

        if session.state == session.RESET and session.continue_at is None:
            if self._worker and self._worker.is_alive():
                return
            if session.cfg.auto_reset and not session.reset_applied:
                self.app.reset_lamps()
                session.reset_applied = True
            session.continue_at = time.perf_counter() + session.cfg.reset_time
            self.app.log('[AUTO] Continuing after preparation.')
            return

        if (mode and not self._failed and session.state != session.PAUSED
                and not getattr(self.app, 'drag', None)
                and (self._worker is None or not self._worker.is_alive())):
            self._generation += 1
            self._worker = threading.Thread(target=self._run, args=(self._generation, mode), daemon=True)
            self._worker.start()

    def _detector(self, robot):
        """The YOLO window with both models loaded (they load in the background after the simulator opens)."""
        for _ in range(1800):
            view = getattr(self.app, '_vision_window', None)
            if view is not None and {'lamp', 'hole'} <= view.ready:
                return view
            if view is None or not (view.restore or 'Loading...' in [view.labels[r].get() for r in ('lamp', 'hole')
                                                                     if r not in view.ready]):
                break
            robot.hold(0.1)
        raise VisionError('Load the Halogen and Hole YOLO models (YOLO · Top) first')

    def _look(self, robot, world, view):
        """One new top image -> lamps with their coordinates and the hole each one covers."""
        import sim_top_vision as vision
        app, pp = self.app, self.sim.pp
        old = app.last_imgs.get('top')
        for _ in range(100):  # an image rendered after the arm came to rest
            robot.hold(0.05)
            image = app.last_imgs.get('top')
            if image is not None and image is not old:
                break
        else:
            raise VisionError('No image from the top camera')
        reply = view.scan(image.copy())
        for _ in range(400):
            if not reply.empty():
                break
            robot.hold(0.05)
        else:
            raise VisionError('YOLO did not answer')
        found = reply.get()
        if isinstance(found, Exception):
            raise VisionError(f'YOLO: {found}')
        boxes, masks = found
        if self._holes is None:
            self._holes = vision.HoleMap(pp.PLACE['pockets'], pp.PLACE['radius'], pp.PLACE['floor_z'])
        height, width = image.shape[:2]
        camera = vision.TopCamera(app.camrig.cams['top'], float(world.model.vis.global_.fovy), width, height)

        def base_height(xy):  # one camera cannot measure height: use the known heights of the trays
            holes = self._holes
            if holes.tray is not None and max(abs(xy - holes.tray)) < pp.PLACE['half']:
                return pp.PLACE['height']
            if all(abs(xy[k] - world.black_xy[k]) < world.black_half[k] for k in (0, 1)):
                return float(world.info['tray']['floor'])
            return FLOOR_Z
        lamps = self._seen = vision.locate(camera, boxes, masks, self._holes, base_height)
        view.hole_memory = self._holes.all_masks()
        return lamps

    def _rest_and_look(self, robot, world, view):
        """Fold the arm out of the camera's view, then look until two images in a row agree."""
        np, rest = self.sim.np, self.app.rest_q
        if float(np.max(np.abs(robot.q_ref - rest[:5]))) > 0.02 or abs(robot.g_ref - rest[5]) > 0.02:
            robot.leaving, robot.placing = True, False
            robot.move_joints(rest[:5].copy(), float(rest[5]))
        self._rest_since = time.perf_counter()
        robot.hold(0.3)
        lamps = self._look(robot, world, view)
        for _ in range(8):
            if time.perf_counter() - self._rest_since > REST_LOOK_S[0]:
                break
            before, lamps = lamps, self._look(robot, world, view)
            if len(before) == len(lamps) and all(
                    min(np.linalg.norm(lamp.position - other.position) for other in before) < 0.002 for lamp in lamps):
                break
        return lamps

    def _same_place(self, world, lamp):
        """The hole at the same place in the brown tray as the lamp has in the black tray (None outside the tray)."""
        np = self.sim.np
        offset = lamp.position[:2] - np.asarray(world.black_xy)
        if np.any(np.abs(offset) > np.asarray(world.black_half)):
            return None
        return int(np.argmin(np.hypot(*(self._holes.pockets - offset).T)))

    def _reachable(self, world, tilt, lamp, hole, tries=8):
        """Same points as pick_place.choose_tilt()."""
        np, pp = self.sim.np, self.sim.pp
        for base, z in ((lamp, pp.NECK_Z), (hole, pp.NECK_Z + pp.PLACE_CLEAR)):
            target = np.array([base[0], base[1], base[2] + z])
            _, a, _ = pp.gripper_frame(target, tilt)
            for back in (0.0, pp.APPROACH_DIST, pp.APPROACH_DIST + pp.SAFE_LIFT):
                point = target - a * back
                if world.kin.ik_multistart(point, pp.gripper_frame(point, tilt)[0], tries=tries) is None:
                    return False
        return True

    def _holding(self, robot, world):
        """Jaws told to close but kept open by something (joint angle only)."""
        angle = float(world.data.qpos[self.app.jmap.qadr[5]])
        return robot.g_ref < EMPTY_GRIP_RAD < angle

    def _needs_clearing(self):
        world, app = self.app.w, self.app
        if getattr(world, 'kin', None) is None:
            return False
        if float(self.sim.np.max(self.sim.np.abs(world.data.qpos[app.jmap.qadr[:5]] - app.rest_q[:5]))) < 0.1:
            return False
        angle = float(world.data.qpos[app.jmap.qadr[5]])
        return EMPTY_GRIP_RAD < angle < 0.10 or float(world.data.site_xpos[world.kin.site][2]) < SAFE_PINCH_Z

    def _clear_before_rest(self, generation, worker):
        app, sim, pp, world, leader = self.app, self.sim, self.sim.pp, self.app.w, self

        class ReturnRobot(pp.Robot):
            def step(self):
                if leader._stop or leader._generation != generation or app.w is not world:
                    raise InterruptedError('Return cancelled')
                with leader._lock:
                    leader._action = app.jmap.to_leader(sim.np.r_[self.q_ref, self.g_ref]).astype(sim.np.float32)
                time.sleep(self.dt / 1.25)

        try:
            if worker is not None:
                worker.join(3)  # both use the same planner
            self._clear_hand(ReturnRobot(world.model, world.data, world.kin, realtime=False), world)
        except InterruptedError:
            pass
        except Exception as exc:
            app.log(f'[AUTO] {exc}')

    def _clear_hand(self, robot, world):
        """Raise the gripper above the lamps and stand a held lamp on the table. The folded rest pose has no room for it."""
        np, pp = self.sim.np, self.sim.pp
        angle = float(world.data.qpos[self.app.jmap.qadr[5]])
        if EMPTY_GRIP_RAD < angle < 0.10:
            robot.gripper(pp.G_CLOSE, 0.3)
        pinch, frame = robot.pinch()
        if pinch[2] < SAFE_PINCH_Z:
            a = -frame[:, 2]
            tilt = float(np.arctan2(np.hypot(a[0], a[1]), -a[2]))
            for height in (SAFE_PINCH_Z, 0.5 * (SAFE_PINCH_Z + pinch[2])):
                try:
                    robot.move_line(pinch, pinch - a * (height - pinch[2]) / max(0.5, -a[2]), tilt)
                    break
                except RuntimeError:
                    continue
        if self._holding(robot, world):
            self._put_down(robot, world, self._seen)

    def _put_down(self, robot, world, lamps):
        """Stopped while carrying a lamp: stand it on a free place of the table instead of dropping it from the rest pose."""
        np, pp = self.sim.np, self.sim.pp
        gap = 0.032  # a little more than the lamp radius
        def is_free(x, y):
            trays = [(self._holes.tray, (pp.PLACE['half'],) * 2)] if getattr(self._holes, 'tray', None) is not None else []
            trays.append((world.black_xy, world.black_half))
            return (all(abs(x - c[0]) > h[0] + gap or abs(y - c[1]) > h[1] + gap for c, h in trays)
                    and all(np.hypot(x - lamp.position[0], y - lamp.position[1]) > 2 * gap for lamp in lamps))
        for x, y in ((x, side * y) for y in (0.10, 0.12, 0.14) for x in (0.22, 0.26, 0.18, 0.30) for side in (1, -1)):
            if not is_free(x, y):
                continue
            spot = (x, y, FLOOR_Z)
            tilt = next((t for t in pp.TILT_CANDIDATES if self._reachable(world, t, spot, spot)), None)
            if tilt is None:
                continue
            self.app.log(f'[AUTO] putting the held lamp down at ({x:.2f}, {y:.2f})')
            low = np.array([x, y, FLOOR_Z + pp.NECK_Z + 0.003])
            _, a, _ = pp.gripper_frame(low, tilt)
            high = low - a * (pp.APPROACH_DIST + pp.SAFE_LIFT)
            robot.goto_pose(high, tilt, g=pp.G_CLOSE, speed=pp.CARRY_SPEED * 2.5)
            robot.move_line(high, low, tilt, g=pp.G_CLOSE)
            robot.hold(0.4)
            robot.gripper(pp.RELEASE_GAP_G, 1.0)
            robot.hold(0.3)
            robot.move_line(low, low - a * 0.030, tilt, g=pp.RELEASE_GAP_G)
            robot.gripper(pp.G_OPEN, 0.6)
            robot.move_line(low - a * 0.030, high, tilt, g=pp.G_OPEN)
            return
        raise VisionError('Take the lamp out of the gripper first')

    def _run_top_camera(self, robot, world):
        """GLF-ACT loop: back to rest, look with the top camera, move one lamp, until every lamp box lies over a hole."""
        app, np, pp = self.app, self.sim.np, self.sim.pp
        self.loading = True
        try:
            view = self._detector(robot)
            self._clear_hand(robot, world)
            first = self._rest_and_look(robot, world, view)
            while self.load_began is not None and self.started_at is None and time.time() - self.load_began < LOAD_S:
                robot.hold(0.05)
        finally:
            self.loading = False
        if self.started_at is None:
            self.started_at = time.time()
        spots, tilt, most, picks = [], None, 0, 0     # spots: [position, failed tries]
        app.log('[AUTO] GLF-ACT: coordinates from the top camera, checked again at rest after every lamp')

        def failed_at(position):
            for spot in spots:
                if np.linalg.norm(spot[0][:2] - position[:2]) < SAME_SPOT_M:
                    return spot
            spots.append([position, 0])
            return spots[-1]

        while True:
            lamps = first or self._rest_and_look(robot, world, view)
            first = None
            holes = self._holes
            if holes.tray is None:
                raise VisionError('The top camera sees no hole')
            if not lamps:
                raise VisionError('The top camera sees no lamp')
            most = max(most, len(lamps))
            placed = [lamp for lamp in lamps if lamp.hole is not None]
            waiting = [lamp for lamp in lamps if lamp.hole is None]
            scores = ', '.join(f'{lamp.score:.2f}' for lamp in placed)
            app.log(f'[AUTO] top camera: {len(lamps)} lamps, {len(placed)} over a hole'
                    + (f' (overlap {scores})' if scores else ''))
            if not waiting:
                if len(lamps) < most:
                    raise VisionError(f'The top camera sees only {len(lamps)} of {most} lamps')
                return True
            taken = {lamp.hole for lamp in placed}
            # A hole must also be free of a lamp that stands on its edge.
            free = [k for k in range(len(holes.pockets)) if k not in taken]
            if not free:
                raise VisionError('There is no free hole left')
            # Reading order as the arm sees the tray from its base: the far row first, in a row from its left (+y).
            # The top camera picture is upside down compared with this.
            waiting.sort(key=lambda lamp: (failed_at(lamp.position)[1], -round((lamp.position[0] - world.black_xy[0]) / 0.04 + 0.5),
                                           -lamp.position[1]))
            twins = {id(lamp): self._same_place(world, lamp) for lamp in waiting}
            choice = None
            for lamp in waiting:
                if failed_at(lamp.position)[1] >= MAX_ATTEMPTS:
                    continue
                def clear(k):
                    return all(other is lamp or np.linalg.norm(other.position[:2] - holes.centre(k)) > pp.PLACE['radius']
                               for other in waiting)
                # The same place in the brown tray as in the black one; other holes only if that one is taken.
                twin, reserved = twins[id(lamp)], {twins[id(other)] for other in waiting if other is not lamp}
                hole = next((k for k in sorted(free, key=lambda k: (k != twin, k in reserved)) if clear(k)), None)
                if hole is None:
                    continue
                goal = (*holes.centre(hole), pp.PLACE['floor_z'])
                candidates = ([] if tilt is None else [tilt]) + [t for t in pp.TILT_CANDIDATES if t != tilt]
                # An unreachable tilt costs many solver starts: first a quick pass, the thorough one only if it finds none.
                found = next((t for tries in (1, 8) for t in candidates
                              if self._reachable(world, t, lamp.position, goal, tries)), None)
                if found is not None:
                    tilt, choice = found, (lamp, hole)
                    break
                app.log(f'[AUTO] lamp at ({lamp.position[0]:.3f}, {lamp.position[1]:.3f}) is out of reach')
                failed_at(lamp.position)[1] = MAX_ATTEMPTS
            if choice is None or picks >= MAX_PICKS:
                raise VisionError(f'{len(waiting)} lamp(s) could not be placed')
            lamp, hole = choice
            picks += 1
            failed_at(lamp.position)[1] += 1       # forgotten once the lamp is gone from there
            held = []

            def lamp_position():
                """Camera position before the grasp; afterwards the lamp moves with the gripper (joint angles, FK)."""
                if robot.g_ref > pp.G_CLOSE + 0.02:
                    return lamp.position.copy()
                pinch, frame = robot.pinch()
                if not held:
                    offset = lamp.position - pinch
                    along = frame[:, 0]
                    offset += (HELD_SHIFT_M - offset @ along) * along  # the jaws centre the lamp in this direction
                    held.append(frame.T @ offset)
                return pinch + frame @ held[0]

            def check_grasp():
                if float(world.data.qpos[app.jmap.qadr[5]]) < EMPTY_GRIP_RAD:
                    raise GraspMissed('the gripper closed on nothing')

            number = picks
            try:
                if robot.style is not None:
                    if picks > 1:
                        pause = float(robot.style.rng.uniform(*REST_LOOK_S)) - (time.perf_counter() - self._rest_since)
                        robot.hold(max(0.0, pause))
                    robot.scout(lamp.position)
                pp.pick_and_place(robot, world.model, world.data, number, tuple(holes.centre(hole)), tilt,
                                  log=app.log, after_lift=check_grasp, lamp_pos=lamp_position,
                                  **({} if robot.style is None else {'wander': robot.wander, 'approach': robot.approach,
                                                                         'lift': robot.lift, 'lower': robot.lower}))
            except RuntimeError as exc:
                app.log(f'[AUTO] {exc}; looking again')
                self._clear_hand(robot, world)

    def _run(self, generation, mode):
        app, sim, pp = self.app, self.sim, self.sim.pp
        session, world = app.session, app.w
        leader = self

        class RecordingRobot(pp.Robot):
            # The interactive demo moves at an unhurried pace, like a learned policy.
            speed_factor = 0.6 if leader.interactive and mode == 'demo' else 1.0
            holding = False
            style = sim_act_style.ActStyle() if leader.interactive and mode == 'demo' else None  # never in a dataset
            strength = sim_act_style.FINE

            rush = 1.0       # extra pace of a straight line
            placing = False  # from the start of the carry until the jaws are off the lamp
            leaving = False  # from the release of a lamp to the rest pose: fast and smooth

            def styled(self, strength, move, *args):
                before, self.strength = self.strength, 0.0 if self.leaving else strength
                try:
                    return move(*args)
                finally:
                    self.strength = before

            def move_joints(self, q_goal, g_goal=None, duration=None, speed=pp.JOINT_SPEED):
                carrying = self.g_ref < pp.RELEASE_GAP_G
                if self.style is not None:
                    speed *= RETURN_FACTOR if self.leaving else CARRY_FACTOR if carrying else 1.0
                return self.styled(sim_act_style.CARRY if carrying else sim_act_style.FREE,
                                   super().move_joints, q_goal, g_goal, duration, speed)

            def move_line(self, p_start, p_end, tilt, g=None, seed=None):
                # Coming down with open jaws may tremble; with a lamp in or between them only short stops are safe.
                loose = self.g_ref > pp.RELEASE_GAP_G + 0.1 and min(p_start[2], p_end[2]) > LAMP_TOP_Z
                before = self.rush
                if self.style is not None:
                    self.rush *= RETURN_FACTOR if loose and self.leaving else PLACE_RUSH if self.placing else 1.0
                try:
                    return self.styled(sim_act_style.NEAR if loose else sim_act_style.FINE,
                                       super().move_line, p_start, p_end, tilt, g, seed)
                finally:
                    self.rush = before

            def wander(self, point, tilt, g, radius):
                """Miss the point to one side, then to the other, by less each time, and correct onto it."""
                here = point
                for offset in self.style.search_offsets(radius):
                    try:
                        self.move_line(here, point + offset, tilt, g)
                    except RuntimeError:  # out of reach on that side; nothing moved
                        continue
                    here = point + offset
                    super().hold(float(self.style.rng.uniform(0.05, 0.25)))
                if here is not point:
                    self.move_line(here, point, tilt, g)

            def approach(self, pre, grasp, tilt, a):
                """From the stretched arm down to the lamp neck: miss to one side, swing to the other, settle on the way down."""
                miss = self.style.search_offsets(0.014)[0]
                high, half = pre - a * pp.SAFE_LIFT, 0.5 * (pre + grasp)
                try:
                    self.goto_pose(high + miss, tilt, g=pp.G_OPEN)
                    points = [high + miss, pre - 0.5 * miss, half, grasp]
                except RuntimeError:  # out of reach on that side
                    self.goto_pose(high, tilt, g=pp.G_OPEN)
                    points = [high, pre, half, grasp]
                self.rush = APPROACH_RUSH
                try:
                    try:
                        for start, end in zip(points, points[1:]):
                            self.move_line(start, end, tilt, pp.G_OPEN)
                    except RuntimeError:
                        if start is points[2]:
                            raise
                        self.move_line(start, pre, tilt, pp.G_OPEN)
                        self.move_line(pre, grasp, tilt, pp.G_OPEN)
                finally:
                    self.rush = 1.0
                super().hold(0.15)

            def lift(self, grasp, pre, tilt, a):
                """Straight up as far as the arm reaches: along the tilted gripper a lamp of the far row would come close to the near row."""
                top = pre - a * pp.SAFE_LIFT
                for share in (1.0, 0.85, 0.7, 0.55, 0.4):
                    high = sim.np.array([grasp[0], grasp[1], grasp[2] + share * (top[2] - grasp[2])])
                    try:
                        self.move_line(grasp, high, tilt, pp.G_CLOSE)
                    except RuntimeError:  # out of reach that high up; nothing moved
                        continue
                    app.log(f'        straight up {1000 * (high[2] - grasp[2]):.0f} mm')
                    if share < 1.0:
                        self.move_line(high, top, tilt, pp.G_CLOSE)
                    return
                self.move_line(grasp, pre, tilt, pp.G_CLOSE)
                self.move_line(pre, top, tilt, pp.G_CLOSE)

            def lower(self, top, place, pre, tilt):
                """First over the hole while still high, so that the last part goes straight down past the placed lamps."""
                for share in (1.0, 0.85, 0.7, 0.55):
                    high = sim.np.array([place[0], place[1], place[2] + share * (top[2] - place[2])])
                    try:
                        self.move_line(top, high, tilt, pp.G_CLOSE)
                        return high
                    except RuntimeError:  # out of reach that high up; nothing moved
                        continue
                self.move_line(top, pre, tilt, pp.G_CLOSE)
                return pre

            def raise_lamp(self, tilt):
                """Higher before the carry: the joint path sags a little and must not touch the other lamps."""
                here = self.pinch()[0]
                for height in (0.03, 0.02, 0.01):
                    try:
                        return self.move_line(here, here + sim.np.array([0.0, 0.0, height]), tilt, pp.G_CLOSE)
                    except RuntimeError:
                        continue

            def over_tray(self):
                here, holes = self.pinch()[0][:2], leader._holes
                trays = [(world.black_xy, max(world.black_half))]
                if getattr(holes, 'tray', None) is not None:
                    trays.append((holes.tray, pp.PLACE['half']))
                return any(max(abs(here[0] - c[0]), abs(here[1] - c[1])) < half + 0.045 for c, half in trays)

            scouted = False

            def gripper(self, g_goal, duration):
                if self.style is not None and self.g_ref < pp.RELEASE_GAP_G <= g_goal:
                    self.leaving = True
                if self.placing:
                    duration *= PLACE_WAIT
                    self.placing = g_goal < pp.G_OPEN
                return self.styled(self.strength, super().gripper, g_goal, duration)

            def scout(self, lamp):
                """Stretch out in some direction and sway there as if searching; the way to the lamp starts from here."""
                self.leaving = False
                side = float(sim.np.degrees(sim.np.arctan2(lamp[1] - pp._PAN_XY[1], lamp[0] - pp._PAN_XY[0])))
                limit = float(sim.np.sign(side)) * max(0.0, abs(side) - SCOUT_MARGIN_DEG)
                heading = sim.np.radians(self.style.next_heading(limit))
                point = sim.np.array([pp._PAN_XY[0] + SCOUT_REACH_M * sim.np.cos(heading),
                                      pp._PAN_XY[1] + SCOUT_REACH_M * sim.np.sin(heading), SCOUT_Z])
                q = self.kin.ik_multistart(point, pp.gripper_frame(point, SCOUT_TILT)[0], seed=app.home_q[:5], tries=3)
                if q is None:
                    return
                self.move_joints(q, pp.G_OPEN, speed=SCOUT_SPEED)
                app.log('        arm stretched')
                for offset in self.style.look_around():
                    self.move_joints(sim.np.clip(q + offset, self.kin.lo, self.kin.hi), speed=SWAY_SPEED)
                self.scouted = True

            def goto_pose(self, p, tilt, g=None, duration=None, speed=pp.JOINT_SPEED):
                # From the folded rest pose the solver needs a better first guess than the current angles.
                scouted, self.scouted = self.scouted, False
                if scouted:
                    duration = APPROACH_S * self.speed_factor
                if self.style is not None and self.g_ref < pp.RELEASE_GAP_G and g == pp.G_CLOSE:
                    self.placing = True
                    self.raise_lamp(tilt)
                if scouted or leader.interactive and float(sim.np.max(sim.np.abs(self.q_ref - app.rest_q[:5]))) < 0.1:
                    q = self.kin.ik_multistart(p, pp.gripper_frame(p, tilt)[0], seed=app.home_q[:5])
                    if q is not None:
                        return self.move_joints(q, g, duration, speed)
                return super().goto_pose(p, tilt, g, duration, speed)

            def hold(self, seconds):
                self.holding = True
                try:
                    return super().hold(seconds * (PLACE_WAIT if self.placing else 1.0))
                finally:
                    self.holding = False

            def wait_while_paused(self):
                while ((mode == 'record' and session.state == session.PAUSED) or
                       (leader.interactive and leader.control_state == 'paused')) and not leader._stop and leader._generation == generation:
                    time.sleep(0.05)
                valid_state = (session.state == session.REC if mode == 'record' else session.state in (session.IDLE, session.DONE))
                if leader.interactive and leader.control_state != 'running':
                    valid_state = False
                if leader._stop or leader._generation != generation or not valid_state or app.w is not world:
                    raise InterruptedError('Episode ended')

            due = 0.0

            def pace(self, seconds):
                if self.style is None:
                    time.sleep(seconds)
                    return
                # Windows sleeps 4 ms when asked for 2: follow the clock, or the speed depends on the computer.
                now = time.perf_counter()
                self.due = max(self.due, now - 0.05) + seconds
                if self.due > now:
                    time.sleep(self.due - now)

            def step(self):
                self.wait_while_paused()
                q = sim.np.r_[self.q_ref, self.g_ref]
                if self.style is not None:
                    strength = self.strength
                    if strength > OVER_TRAY and self.g_ref < pp.RELEASE_GAP_G and self.over_tray():
                        strength = OVER_TRAY  # a held lamp passes close above the others
                    offset, stall = self.style.step(self.dt, strength)
                    if stall:  # the previous command stays: the arm stands still, then takes the new chunk
                        time.sleep(stall)
                        self.wait_while_paused()
                    q[:5] += offset
                with leader._lock:
                    leader._action = app.jmap.to_leader(q).astype(sim.np.float32)
                self.pace(self.dt if self.holding else self.dt / (self.speed_factor * self.rush))

        try:
            if self.interactive:
                self.note = ''
                robot = RecordingRobot(world.model, world.data, world.kin, realtime=False)
                ok = self._run_top_camera(robot, world)
                if self._generation == generation:
                    with self._lock:
                        self._result = (generation, ok)
                return
            with app.lock:
                lamps = {i: pp.lamp_body_pos(world.model, world.data, i) for i in range(1, 5)}
                slots = [(world.brown_xy[0] + x, world.brown_xy[1] + y) for x, y in pp.PLACE['pockets']]
            targets = [(x, y, pp.PLACE['floor_z']) for x, y in slots]
            tilt = pp.choose_tilt(world.kin, list(lamps.values()), targets)
            robot = RecordingRobot(world.model, world.data, world.kin, realtime=False)
            app.log('[AUTO] Synthetic leader: scripted pick and place, using simulator coordinates')
            for index, slot in zip(lamps, slots):
                pp.pick_and_place(robot, world.model, world.data, index, slot, tilt, log=app.log)
            if self._generation == generation:
                with app.lock:
                    ok = pp.report(world.model, world.data, list(lamps), slots, log=app.log)
                with self._lock:
                    self._result = (generation, ok)
                if not ok:
                    app.log('[AUTO] Pick and place incomplete; inspect the scene.')
        except InterruptedError:
            pass
        except Exception as exc:
            app.log(f'[AUTO] Planning stopped: {type(exc).__name__}: {exc}')
            self.note = str(exc) if isinstance(exc, VisionError) else ''
            with self._lock:
                self._result = (generation, False)
