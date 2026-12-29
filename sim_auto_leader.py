"""Synthetic leader for recording scripted pick-and-place demonstrations in MuJoCo."""
import os
import threading
import time


MAX_ATTEMPTS = 3        # tries for a lamp at one place before it is left there
MAX_PICKS = 16          # tries in one run
SAME_SPOT_M = 0.015     # a lamp this close to an earlier position was not moved
EMPTY_GRIP_RAD = 0.02   # jaw angle on a lamp neck: about 0.04; a gripper that closes further holds nothing
HELD_SHIFT_M = 0.0038   # a held lamp stands this far from the pinch point, along the closing direction
FLOOR_Z = 0.001
SAFE_PINCH_Z = 0.13     # a held lamp passes above the other lamps from this pinch height on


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
        self.load_began = float(os.environ.get('SKYNEX_LAUNCH_AT') or time.time())
        self.started_at = None  # the robot starts to work: the run time counts from here, without pauses
        self.message = ''       # how the last run ended
        self.loading = False    # waiting for the YOLO models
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
            self.control_state = 'running'

    def run_info(self):
        """State of the run in the terms of a model session, for the web page."""
        state = 'loading' if self.control_state == 'running' and self.started_at is None else self.control_state
        return {'state': state, 'load_started_at': self.load_began, 'started_at': self.started_at,
                'elapsed': round(max(0.0, self.run_seconds - self.run_left), 1), 'duration': self.run_seconds,
                'updated_at': time.time(), 'message': self.note if state == 'error' else self.message}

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
        for _ in range(900):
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
            robot.move_joints(rest[:5].copy(), float(rest[5]))
        robot.hold(0.3)
        lamps = self._look(robot, world, view)
        for _ in range(8):
            before, lamps = lamps, self._look(robot, world, view)
            if len(before) == len(lamps) and all(
                    min(np.linalg.norm(lamp.position - other.position) for other in before) < 0.002 for lamp in lamps):
                break
        return lamps

    def _reachable(self, world, tilt, lamp, hole):
        """Same points as pick_place.choose_tilt()."""
        np, pp = self.sim.np, self.sim.pp
        for base, z in ((lamp, pp.NECK_Z), (hole, pp.NECK_Z + pp.PLACE_CLEAR)):
            target = np.array([base[0], base[1], base[2] + z])
            _, a, _ = pp.gripper_frame(target, tilt)
            for back in (0.0, pp.APPROACH_DIST, pp.APPROACH_DIST + pp.SAFE_LIFT):
                point = target - a * back
                if world.kin.ik_multistart(point, pp.gripper_frame(point, tilt)[0], tries=8) is None:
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

        self._clear_hand(robot, world)
        while True:
            lamps = self._rest_and_look(robot, world, view)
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
            waiting.sort(key=lambda lamp: (failed_at(lamp.position)[1], round(abs(lamp.position[1]) / 0.03),
                                           lamp.position[0]))
            choice = None
            for lamp in waiting:
                if failed_at(lamp.position)[1] >= MAX_ATTEMPTS:
                    continue
                def clear(k):
                    return all(other is lamp or np.linalg.norm(other.position[:2] - holes.centre(k)) > pp.PLACE['radius']
                               for other in waiting)
                hole = next((k for k in free if clear(k)), None)
                if hole is None:
                    continue
                goal = (*holes.centre(hole), pp.PLACE['floor_z'])
                candidates = ([] if tilt is None else [tilt]) + [t for t in pp.TILT_CANDIDATES if t != tilt]
                found = next((t for t in candidates if self._reachable(world, t, lamp.position, goal)), None)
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
                pp.pick_and_place(robot, world.model, world.data, number, tuple(holes.centre(hole)), tilt,
                                  log=app.log, after_lift=check_grasp, lamp_pos=lamp_position)
            except RuntimeError as exc:
                app.log(f'[AUTO] {exc}; looking again')
                self._clear_hand(robot, world)

    def _run(self, generation, mode):
        app, sim, pp = self.app, self.sim, self.sim.pp
        session, world = app.session, app.w
        leader = self

        class RecordingRobot(pp.Robot):
            # Shorten motion interpolation only for the interactive simulated demo.
            speed_factor = 1.25 if leader.interactive and mode == 'demo' else 1.0
            holding = False

            def goto_pose(self, p, tilt, g=None, duration=None, speed=pp.JOINT_SPEED):
                # From the folded rest pose the solver needs a better first guess than the current angles.
                if leader.interactive and float(sim.np.max(sim.np.abs(self.q_ref - app.rest_q[:5]))) < 0.1:
                    q = self.kin.ik_multistart(p, pp.gripper_frame(p, tilt)[0], seed=app.home_q[:5])
                    if q is not None:
                        return self.move_joints(q, g, duration, speed)
                return super().goto_pose(p, tilt, g, duration, speed)

            def hold(self, seconds):
                self.holding = True
                try:
                    return super().hold(seconds)
                finally:
                    self.holding = False

            def step(self):
                while ((mode == 'record' and session.state == session.PAUSED) or
                       (leader.interactive and leader.control_state == 'paused')) and not leader._stop and leader._generation == generation:
                    time.sleep(0.05)
                valid_state = (session.state == session.REC if mode == 'record' else session.state in (session.IDLE, session.DONE))
                if leader.interactive and leader.control_state != 'running':
                    valid_state = False
                if leader._stop or leader._generation != generation or not valid_state or app.w is not world:
                    raise InterruptedError('Episode ended')
                q = sim.np.r_[self.q_ref, self.g_ref]
                with leader._lock:
                    leader._action = app.jmap.to_leader(q).astype(sim.np.float32)
                time.sleep(self.dt if self.holding else self.dt / self.speed_factor)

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
