"""Let a SkyNex policy run drive the simulator as if it were the real SO-101 follower.

The simulator is started in policy mode (SKYNEX_SCENE_MODE=policy) and listens on 127.0.0.1:SKYNEX_POLICY_PORT.
inference_worker.py (SkyNex's own Python, the same code that drives the real robot) connects twice:

* an observation connection: {"op": "obs", "after": seq} -> the next rendered snapshot
  {"seq", "state": [6 joint values, leader units as recorded in the datasets], "images": {camera: base64 jpeg}}
* a control connection: {"op": "act", "action": [6]} sets the arm target exactly like a leader reading.

Every line is JSON; the first message of a connection must carry the token from SKYNEX_POLICY_TOKEN. The simulator
renders the cameras in its Tk thread (OpenGL), this module only encodes and serves them.
"""
import base64
import json
import socket
import threading
import time

JPEG_QUALITY = 90


class PolicyLink:
    """Server side, lives in the simulator process. Also replaces the leader reader (app.reader)."""

    def __init__(self, port, token, log=print):
        self.port, self.token, self.log = int(port), str(token), log
        self.lock = threading.Lock()
        self.fresh = threading.Condition(self.lock)
        self.action, self.stamp = None, 0.0
        self.cams = []                 # cameras the current run needs (rendered only while a run is connected)
        self.snapshot = None           # (seq, t, state, {cam: rgb array})
        self.seq = 0
        self.clients = 0
        self.want = 0.0                # last time a client asked for an observation
        self.reset_request = False     # 'reset the scene before the run' (done in the Tk thread)
        self.setup_request = None      # joint mapping and start pose of the run (applied in the Tk thread)
        self.arm_reset_request = False
        self.arm_reset_done = threading.Event()
        self.arm_reset_error = None
        self.run_info = {}
        self.rest_pose = None
        self.sent = 0
        self.fps_report = (time.perf_counter(), 0, 0.0)
        self.server = None

    # ---- the leader-reader interface used by collect_ui (control_tick, leader_fresh)
    def get(self):
        with self.lock:
            return self.action, self.stamp

    def stop(self):
        pass

    # ---- Tk thread: publish rendered cameras + joint state
    def wants_frame(self):
        return self.clients > 0 and bool(self.cams) and time.perf_counter() - self.want < 2.0

    def publish(self, state, images):
        with self.lock:
            self.seq += 1
            self.snapshot = (self.seq, time.time(), [float(v) for v in state], images)
            self.fresh.notify_all()

    @property
    def active(self):
        with self.lock:
            return self.clients > 0 and self.action is not None and time.perf_counter() - self.stamp < 1.0

    # ---- socket server
    def start(self):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(('127.0.0.1', self.port))
        self.server.listen(4)
        threading.Thread(target=self._accept, daemon=True).start()
        self.log(f'[POLICY] waiting for SkyNex on 127.0.0.1:{self.port}')

    def _accept(self):
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn):
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        f = conn.makefile('rb')
        authed = False
        try:
            for line in f:
                try:
                    msg = json.loads(line)
                except ValueError:
                    break
                if not authed:
                    if msg.get('token') != self.token:
                        break
                    authed = True
                    with self.lock:
                        self.clients += 1
                reply = self._handle(msg)
                conn.sendall((json.dumps(reply) + '\n').encode())
        except OSError:
            pass
        finally:
            if authed:
                with self.lock:
                    self.clients -= 1
                    if self.clients == 0:
                        self.action, self.cams = None, []  # run over: the arm holds where it is
            try:
                conn.close()
            except OSError:
                pass

    def _handle(self, msg):
        op = msg.get('op')
        if op == 'hello':
            cams = [str(c) for c in msg.get('cams', [])][:5]
            with self.lock:
                self.cams = cams
                self.run_info = {'model': str(msg.get('model', ''))[:120]}
                # The control and observation sockets both say hello. Only
                # the first can request reset; the second must not cancel it.
                if msg.get('reset'):
                    self.reset_request = True
                    self.snapshot = None
                if 'mapping' in msg:  # control connection only
                    self.setup_request = {'mapping': str(msg.get('mapping') or ''), 'start_pose': msg.get('start_pose')}
                    self.snapshot = None  # the first observation must show the start pose
                self.want = time.perf_counter()
            return {'ok': True, 'rest_pose': self.rest_pose}
        if op == 'obs':
            after = int(msg.get('after', 0))
            deadline = time.perf_counter() + 2.0
            with self.lock:
                self.want = time.perf_counter()
                while (self.snapshot is None or self.snapshot[0] <= after) and time.perf_counter() < deadline:
                    self.fresh.wait(0.1)
                    self.want = time.perf_counter()
                snap = self.snapshot
            if snap is None or snap[0] <= after:
                return {'ok': False, 'error': 'simulator chưa gửi hình camera'}
            seq, t, state, images = snap
            return {'ok': True, 'seq': seq, 't': t, 'state': state,
                    'images': {k: encode_jpeg(v) for k, v in images.items()}}
        if op == 'reset_arm':
            with self.lock:
                self.action = None
                self.arm_reset_error = None
                self.arm_reset_done.clear()
                self.arm_reset_request = True
            if not self.arm_reset_done.wait(10.0):
                return {'ok': False, 'error': 'Simulator did not complete the arm reset.'}
            with self.lock:
                error = self.arm_reset_error
            return {'ok': False, 'error': error} if error else {'ok': True}
        if op == 'act':
            action = msg.get('action')
            if not isinstance(action, list) or len(action) != 6:
                return {'ok': False, 'error': 'action phải có 6 giá trị'}
            import numpy as np
            a = np.array([float(v) for v in action])
            if not np.all(np.isfinite(a)):
                return {'ok': False, 'error': 'action không hợp lệ'}
            with self.lock:
                self.action, self.stamp = a, time.perf_counter()
                self.sent += 1
            return {'ok': True}
        if op == 'release':
            with self.lock:
                self.action = None
            return {'ok': True}
        return {'ok': False, 'error': 'lệnh không hợp lệ'}

    def command_fps(self):
        """Actions received per second (shown on the toolbar)."""
        now = time.perf_counter()
        t0, n0, fps = self.fps_report
        if now - t0 >= 1.0:
            with self.lock:
                n = self.sent
            fps = (n - n0) / (now - t0)
            self.fps_report = (now, n, fps)
        return fps


def encode_jpeg(rgb):
    import cv2
    ok, buf = cv2.imencode('.jpg', rgb[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError('cannot encode camera image')
    return base64.b64encode(buf.tobytes()).decode('ascii')


class SimClient:
    """Client side (SkyNex's inference worker): one JSON-lines connection to the simulator."""

    def __init__(self, port, token, timeout=5.0):
        self.sock = socket.create_connection(('127.0.0.1', int(port)), timeout=timeout)
        self.sock.settimeout(timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        # Buffered: an unbuffered readline() makes one system call per byte, about a second for every set of images.
        self.f = self.sock.makefile('rb')
        self.token = token
        self.first = True

    def call(self, **msg):
        if self.first:
            msg['token'] = self.token
            self.first = False
        self.sock.sendall((json.dumps(msg) + '\n').encode())
        line = self.f.readline()
        if not line:
            raise ConnectionError('Simulator đã đóng kết nối.')
        reply = json.loads(line)
        if not reply.get('ok'):
            raise RuntimeError(reply.get('error') or 'Simulator từ chối lệnh.')
        return reply

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass
