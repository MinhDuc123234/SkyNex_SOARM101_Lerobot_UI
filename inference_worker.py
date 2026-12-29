"""Run a local policy with browser camera frames and a calibrated SO-101 follower."""
import json
import math
import os
import queue
import sys
import threading
import time
from contextlib import redirect_stdout

os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'

out=sys.stdout
frames=queue.Queue(maxsize=1)
stop=threading.Event()
abort=threading.Event()
pause=threading.Event()
KEYS=('shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos','wrist_flex.pos','wrist_roll.pos','gripper.pos')
RETURN_SPEED=50.0

def emit(**event):
    print(json.dumps(event,ensure_ascii=True,allow_nan=False),file=out,flush=True)

def read_commands():
    for line in sys.stdin:
        try: data=json.loads(line)
        except ValueError: continue
        if data.get('command')=='stop': stop.set(); continue
        if data.get('command')=='abort': abort.set(); stop.set(); return
        if data.get('command')=='pause': pause.set(); continue
        if data.get('command')=='resume': pause.clear(); continue
        if data.get('command')=='frame':
            try: frames.get_nowait()
            except queue.Empty: pass
            try: frames.put_nowait((time.monotonic(),data.get('images',{})))
            except queue.Full: pass
    abort.set(); stop.set()

def joint_positions(follower):
    measured=follower.get_observation()
    state=[float(measured[k]) for k in KEYS]
    if not all(math.isfinite(v) for v in state): raise RuntimeError('Vị trí khớp không hợp lệ.')
    return state

def return_to_start(follower,target,duration,speed=RETURN_SPEED):
    """Return to the recorded pose unless an immediate abort is requested."""
    if abort.is_set(): return False
    start=joint_positions(follower)
    distance=max(abs(a-b) for a,b in zip(start,target,strict=True))
    if distance>600: raise RuntimeError('Tư thế thu về quá xa; đã dừng robot.')
    travel_time=distance/speed
    emit(state='returning',message='Đang đưa Follower về tư thế lúc bắt đầu.')
    began=time.monotonic();best=[abs(a-b) for a,b in zip(start,target,strict=True)];last_progress=[began]*len(KEYS)
    deadline=min(90.0,max(12.0,travel_time*5+6))
    while not abort.is_set():
        now=time.monotonic();elapsed=now-began
        fraction=min(1.0,elapsed/travel_time) if travel_time else 1.0
        planned=[a+(b-a)*fraction for a,b in zip(start,target,strict=True)]
        measured=joint_positions(follower)
        remaining=[abs(a-b) for a,b in zip(measured,target,strict=True)]
        for i,error in enumerate(remaining):
            if best[i]-error>=.25:best[i]=error;last_progress[i]=now
            if error>2 and now-last_progress[i]>4:
                raise RuntimeError('Khớp '+KEYS[i].removesuffix('.pos')+' không tiến về tư thế ban đầu; đã dừng thu robot.')
        if fraction>=1 and max(remaining)<=2: return True
        if elapsed>deadline: raise RuntimeError('Follower chưa tới tư thế ban đầu trong thời gian cho phép; đã dừng thu robot.')
        requested=[actual+max(-5.0,min(5.0,wanted-actual)) for actual,wanted in zip(measured,planned,strict=True)]
        if abort.is_set(): return False
        follower.send_action(dict(zip(KEYS,requested,strict=True)))
        abort.wait(1/30)
    return False

FOLDED_POSE=(0.0,-110.0,95.0,79.0,-80.0,1.0)  # folded SO-101, where recorded episodes normally start

def sim_start_pose(checkpoint):
    """The folded pose if the model has seen it in training (inside its state range), else None: keep the sim's own."""
    try:
        from pathlib import Path
        from safetensors.numpy import load_file
        for file in Path(checkpoint).glob('policy_preprocessor*normalizer*.safetensors'):
            stats=load_file(str(file));low,high=stats.get('observation.state.min'),stats.get('observation.state.max')
            if low is not None and high is not None and len(low)==6 and all(a<=v<=b for a,v,b in zip(low,FOLDED_POSE,high)):
                return list(FOLDED_POSE)
    except Exception as exc: print('Start pose:',exc,file=sys.stderr)
    return None

class SimFollower:
    """The simulator in policy mode, seen through the same interface as SO101Follower (see sim_policy_bridge).

    A reader thread keeps asking the simulator for camera snapshots; every snapshot feeds the camera queue used by
    rollout_bridge (same JPEG/base64 format as the browser cameras) and updates the joint state."""
    def __init__(self,sim,max_relative_target=None):
        self.sim=sim;self.max_relative_target=max_relative_target;self.state=None;self.error=None;self.is_connected=False;self.is_calibrated=True
        self.bus=self;self.control=None;self.reader=None;self.closed=threading.Event();self.rest_pose=None
    def connect(self,calibrate=False):
        from sim_policy_bridge import SimClient
        deadline=time.monotonic()+150;last=None
        while not stop.is_set():
            try:
                self.control=SimClient(self.sim['port'],self.sim['token'])
                hello=self.control.call(op='hello',cams=sorted(set(self.sim['cameras'].values())),model=self.sim.get('model',''),reset=bool(self.sim.get('reset')),mapping=self.sim.get('mapping',''),start_pose=self.sim.get('start_pose'))
                self.rest_pose=hello.get('rest_pose')
                self.reader=SimClient(self.sim['port'],self.sim['token'])
                self.reader.call(op='hello',cams=sorted(set(self.sim['cameras'].values())),model=self.sim.get('model',''))
                break
            except OSError as exc:
                last=exc
                if self.control:self.control.close();self.control=None
                if time.monotonic()>deadline:raise RuntimeError('Không kết nối được simulator: '+str(last))
                stop.wait(1.0)
        if stop.is_set():return
        self.is_connected=True
        threading.Thread(target=self._read,daemon=True).start()
        began=time.monotonic()
        while self.state is None and not stop.is_set():
            if self.error:raise RuntimeError(self.error)
            if time.monotonic()-began>30:raise RuntimeError('Simulator chưa gửi hình camera.')
            stop.wait(.05)
    def _read(self):
        seq=0;roles=self.sim['cameras']
        try:
            while not self.closed.is_set():
                try:
                    snap=self.reader.call(op='obs',after=seq)
                except RuntimeError as exc:
                    # A rendered frame can occasionally take longer than the bridge's
                    # two-second observation wait; keep polling rather than killing
                    # the camera reader on the first missed frame.
                    if str(exc) == 'simulator chưa gửi hình camera':
                        continue
                    raise
                seq=snap['seq'];images=snap['images']
                frame={role:images[cam] for role,cam in roles.items() if cam in images}
                try:frames.get_nowait()
                except queue.Empty:pass
                # Use the simulator capture time, not the network receipt time:
                # encoding or transfer delays must not make an old image appear fresh.
                received=time.monotonic()
                captured=snap.get('t')
                age=max(0.0,time.time()-captured) if isinstance(captured,(int,float)) and math.isfinite(captured) else 0.0
                try:frames.put_nowait((received-age,frame))
                except queue.Full:pass
                self.state=[float(v) for v in snap['state']]
        except Exception as exc:
            if not self.closed.is_set():self.error='Mất kết nối simulator: '+str(exc)
    def get_observation(self):
        if self.error:raise RuntimeError(self.error)
        if self.state is None:raise RuntimeError('Chưa có trạng thái khớp từ simulator.')
        return dict(zip(KEYS,self.state,strict=True))
    def send_action(self,action):
        if self.error:raise RuntimeError(self.error)
        values=[float(action[k]) for k in KEYS]
        if self.max_relative_target is not None:
            if self.state is None:raise RuntimeError('Simulator has no joint state for the configured movement limit.')
            limit=float(self.max_relative_target)
            values=[position+max(-limit,min(limit,goal-position)) for position,goal in zip(self.state,values,strict=True)]
        self.control.call(op='act',action=values)
        return dict(zip(KEYS,values,strict=True))
    def disconnect(self):
        self.closed.set();self.is_connected=False
        try:
            if self.control:self.control.call(op='release')
        except Exception:pass
        for client in (self.control,self.reader):
            if client:client.close()

def run_sim(path,sim,duration,prompt,fps=30,settings=None):
    """Same rollout as the real robot, with the simulator as follower and camera source."""
    emit(state='loading',message='Đang khởi tạo thư viện model…')
    from policy_runtime import load_policy
    from rollout_bridge import run_rollout
    # Windows: load native numerical extensions before a thread blocks on stdin.
    import torch
    if __name__=='__main__':
        threading.Thread(target=read_commands,daemon=True).start()
    emit(state='loading',message='Đang nạp model và bộ xử lý…')
    config,cameras,model,pre,post=load_policy(path,settings) if settings is not None else load_policy(path)
    if stop.is_set(): return
    emit(state='connecting',message='Đang mở simulator và kết nối (lần đầu mất khoảng 10–30 giây)…',cameras=list(set(cameras.values())))
    follower=SimFollower({**sim,'start_pose':sim_start_pose(path)}, max_relative_target=(settings or {}).get('max_relative_target'))
    try:
        follower.connect()
        if stop.is_set(): return
        emit(state='waiting',message='Đang chờ hình camera ảo để chạy model.',cameras=list(set(cameras.values())))
        finished=run_rollout(follower,config,cameras,model,pre,post,prompt,fps,duration,frames,stop,emit,KEYS,pause=pause)
        if (finished or stop.is_set()) and not abort.is_set():
            emit(state='returning',message='Đang đưa tay ảo về tư thế nghỉ.')
            follower.control.sock.settimeout(15.0)
            follower.control.call(op='reset_arm')
            return True
        return False
    finally:
        follower.disconnect()

def run(path,port,profile,duration,prompt,fps=30,settings=None):
    emit(state='loading',message='Đang khởi tạo thư viện model…')
    from calibration_paths import calibration_dir
    from lerobot.robots.so_follower import SO101Follower,SO101FollowerConfig
    from policy_runtime import load_policy
    from rollout_bridge import run_rollout
    # Windows: load native numerical extensions before a thread blocks on stdin.
    import torch
    # On Windows a thread blocked on the stdin pipe can prevent NumPy's native
    # extension from loading. Start the command reader only after these imports.
    if __name__=='__main__':
        threading.Thread(target=read_commands,daemon=True).start()
    emit(state='loading',message='Đang nạp model và bộ xử lý…')
    config,cameras,model,pre,post=load_policy(path,settings) if settings is not None else load_policy(path)
    if stop.is_set(): return
    emit(state='connecting',message='Đang kết nối Follower…',cameras=list(set(cameras.values())))
    kwargs={'port':port,'id':profile,'use_degrees':True,'calibration_dir':calibration_dir('follower')}
    if settings is not None and settings.get('max_relative_target') is not None: kwargs['max_relative_target']=settings['max_relative_target']
    follower=SO101Follower(SO101FollowerConfig(**kwargs))
    try:
        follower.connect(calibrate=False)
        if not follower.is_calibrated: raise RuntimeError('Calibration Follower không khớp với motor.')
        if stop.is_set(): return
        start_pose=joint_positions(follower)
        emit(state='waiting',message='Đang chờ hình camera để chạy model.',cameras=list(set(cameras.values())))
        finished=run_rollout(follower,config,cameras,model,pre,post,prompt,fps,duration,frames,stop,emit,KEYS)
        if (finished or stop.is_set()) and not abort.is_set():
            speed=settings.get('return_speed',RETURN_SPEED) if settings else RETURN_SPEED
            return return_to_start(follower,start_pose,duration,speed) if speed!=RETURN_SPEED else return_to_start(follower,start_pose,duration)
        return False
    finally:
        try:
            if follower.is_connected: follower.disconnect()
            elif follower.bus.is_connected: follower.bus.disconnect()
        except Exception as exc: print('Disconnect error:',exc,file=sys.stderr,flush=True)

if __name__=='__main__':
    try:
        duration=int(sys.argv[4])
        settings=json.loads(sys.argv[7]) if len(sys.argv)>7 else None
        with redirect_stdout(sys.stderr):
            if sys.argv[2]=='sim': finished=run_sim(sys.argv[1],json.loads(sys.argv[3]),duration,sys.argv[5],int(sys.argv[6]),settings)
            else: finished=run(sys.argv[1],sys.argv[2],sys.argv[3],duration,sys.argv[5],int(sys.argv[6]),settings)
        sim_run=sys.argv[2]=='sim'
        if finished: emit(state='stopped',message='Tay robot ảo đã về tư thế ban đầu.' if sim_run else 'Follower đã về tư thế ban đầu.')
        else: emit(state='stopped',message='Đã dừng model.' if sim_run else 'Đã dừng model và ngắt Follower.')
    except Exception as exc: emit(state='error',message=str(exc) or type(exc).__name__)
