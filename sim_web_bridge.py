import base64, binascii, hmac, secrets, threading, time, math

_lock = threading.Lock()
_token = None
_frame = None
_last = 0.0
_last_view = 0.0
_scene_jpeg = None
_scene_seq = 0
_commands = []
_telemetry = []   # joint samples of the current GLF-ACT run, for the charts

def _keep_telemetry(run):
    """Add the newest sample of a GLF-ACT run; a clock that went back means a new run."""
    sample=run.get('telemetry') if isinstance(run,dict) else None
    number=lambda v: isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
    if not isinstance(sample,dict):
        _telemetry.clear();return
    if not number(sample.get('time')) or any(not isinstance(sample.get(k),list) or len(sample[k])!=6 or not all(map(number,sample[k])) for k in ('measured','target')):
        return
    if _telemetry and sample['time']<_telemetry[-1]['telemetry']['time']: _telemetry.clear()
    if _telemetry and sample['time']==_telemetry[-1]['telemetry']['time']: return
    _telemetry.append({'telemetry':{k:sample[k] for k in ('time','measured','target')},
                       **{k:run[k] if number(run.get(k)) else None for k in ('command_fps','camera_fps')}})
    del _telemetry[:-200]

def prepare():
    global _token, _frame, _last, _last_view, _scene_jpeg, _scene_seq, _commands
    with _lock:
        _token = secrets.token_urlsafe(32)
        _frame = None
        _last = 0.0
        _last_view = 0.0
        _scene_jpeg = None
        _commands = []
        _telemetry.clear()
        return _token

def receive(data):
    global _frame, _last, _scene_jpeg, _scene_seq
    token = data.get('token')
    with _lock:
        if not isinstance(token, str) or not _token or not hmac.compare_digest(token, _token):
            raise PermissionError('Invalid simulator session.')
        frame = data.get('frame')
        if not isinstance(frame, dict):
            raise ValueError('Invalid preview.')
        images = frame.get('images', {})
        if not isinstance(images, dict) or any(k not in ('scene','top','side','opposite','gripper') or not isinstance(v,str) or len(v)>2000000 for k,v in images.items()):
            raise ValueError('Invalid preview images.')
        controls = frame.get('controls', {})
        if not isinstance(controls,dict):
            raise ValueError('Invalid controls.')
        if 'scene' in images:
            try: jpeg=base64.b64decode(images['scene'],validate=True)
            except (ValueError,binascii.Error): raise ValueError('Invalid scene image.')
            if not jpeg.startswith(bytes.fromhex('ffd8')): raise ValueError('Invalid JPEG.')
            _scene_jpeg=jpeg
            _scene_seq+=1
        previous = _frame['images'] if _frame is not None else {}
        merged = dict(previous)
        merged.update(images)
        details=frame.get('details',{})
        if not isinstance(details,dict): details={}
        def clean_text(value,limit=100): return str(value)[:limit]
        def clean_rows(key,fields):
            rows=details.get(key,[])
            if not isinstance(rows,list): return []
            return [{field:clean_text(row.get(field,''),80) for field in fields}
                    for row in rows[:12] if isinstance(row,dict)]
        run=details.get('run')
        _keep_telemetry(run)
        details_clean={
            'run':{key:(value if isinstance(value,(int,float)) and math.isfinite(value) else clean_text(value or '',200)) for key,value in run.items() if key in ('state','load_started_at','started_at','elapsed','duration','updated_at','message')} if isinstance(run,dict) else None,
            'leader':clean_text(details.get('leader',''),200),
            'locked':bool(details.get('locked',False)),
            'yolo_enabled':bool(details.get('yolo_enabled',False)),
            'yolo_loaded':bool(details.get('yolo_loaded',False)),
            'yolo_device':clean_text(details.get('yolo_device',''),80),
            'gpu':clean_text(details.get('gpu',''),80),
            'joints':clean_rows('joints',('joint','leader','target','actual')),
            'record':{key:clean_text(details.get('record',{}).get(key,'--'),80)
                      for key in ('state','episode','episodes','frames')} if isinstance(details.get('record',{}),dict) else {},
            'mapping':clean_rows('mapping',('joint','sign','offset')),
            'scene':{key:clean_text(details.get('scene',{}).get(key,'--'),80)
                     for key in ('black','brown','lamps')} if isinstance(details.get('scene',{}),dict) else {},
        }
        _frame = {'images':merged, 'controls':{k:bool(v) for k,v in controls.items() if k in ('run','pause','resume','rest','reset','vision','back','return','pin','start_layout','rerun')}, 'mode':str(frame.get('mode',''))[:16], 'status':str(frame.get('status',''))[:250], 'hud':str(frame.get('hud',''))[:200], 'gripper_status':str(frame.get('gripper_status',''))[:160], 'details':details_clean}
        _last = time.monotonic()
        commands = _commands[:]
        _commands.clear()
        return commands, bool(_last_view) and time.monotonic() - _last_view < 2

def snapshot(compact=False, watch=True):
    global _last_view
    with _lock:
        if watch: _last_view = time.monotonic()
        active = _frame is not None and time.monotonic() - _last < 3
        if not active: return {'active':False}
        if compact:
            history={'telemetry_history':list(_telemetry)} if watch and _telemetry else {}
            return {'active':True, **_frame, **history, 'images':{k:v for k,v in _frame['images'].items() if k!='scene'}}
        return {'active':True, **_frame}

def scene_after(sequence):
    with _lock:
        if _frame is None or time.monotonic()-_last >= 3 or _scene_jpeg is None:
            return None, _scene_seq
        return (_scene_jpeg if _scene_seq > sequence else None), _scene_seq

def command(key):
    with _lock:
        if _frame is None or time.monotonic()-_last >= 3:
            raise ValueError('Simulator is not connected.')
        if key != 'yolo_toggle' and (key not in ('run','pause','resume','rest','reset','rerun','vision','pin','start_layout') or not _frame['controls'].get(key,False)):
            raise ValueError('This control is not available right now.')
        if len(_commands)>=4:
            raise ValueError('Please wait for the previous command.')
        _commands.append(key)


def start_run(duration, reset):
    """Start a new run in the open GLF-ACT simulator."""
    with _lock:
        if _frame is None or time.monotonic()-_last >= 3:
            raise ValueError('Simulator is not connected.')
        _commands.append({'start':{'duration':int(duration),'reset':bool(reset)}})


def pointer(event):
    if not isinstance(event,dict) or event.get('phase') not in ('down','move','up','wheel'):
        raise ValueError('Invalid pointer event.')
    phase=event['phase']
    if phase == 'wheel':
        direction=event.get('direction')
        if direction not in (-1,1): raise ValueError('Invalid zoom direction.')
        clean={'phase':phase,'direction':direction}
    else:
        x,y,button=event.get('x'),event.get('y'),event.get('button')
        if (isinstance(x,bool) or isinstance(y,bool) or not isinstance(x,(float,int))
                or not isinstance(y,(float,int)) or not math.isfinite(x) or not math.isfinite(y)
                or not 0<=x<=1 or not 0<=y<=1 or button not in (1,3)):
            raise ValueError('Invalid pointer coordinates.')
        clean={'phase':phase,'x':x,'y':y,'button':button}
    with _lock:
        if _frame is None or time.monotonic()-_last >= 3:
            raise ValueError('Simulator is not connected.')
        # Keep control clicks and release events; intermediate pointer moves can be dropped.
        if len(_commands)>=24:
            _commands[:]=[c for c in _commands if not (isinstance(c,dict) and c.get('phase')=='move')]
        if len(_commands)>=32: raise ValueError('Input queue is full.')
        _commands.append(clean)
