import base64, json, os, queue, threading, time
from types import SimpleNamespace
from urllib.request import Request, urlopen

def start(app, mode):
    token = os.environ.get('SKYNEX_SIM_WEB_TOKEN')
    if not token:
        return
    frames=queue.Queue(maxsize=1)
    actions=queue.Queue(maxsize=8)
    stop=threading.Event()
    last_camera=[0.0]
    minimized=[False]
    def objects_locked():
        if mode=='policy':
            link=getattr(app,'_policy_link',None)
            return bool(link and getattr(link,'clients',0)>0)
        leader=getattr(app,'_auto_leader',None)
        return bool(mode=='scripted' and leader and getattr(leader,'control_state','running') not in ('stopped','error'))
    def submit(scene):
        now=time.monotonic()
        images={'scene':scene.copy()}
        # Scene is prioritized at 30 FPS; camera thumbnails are refreshed
        # separately to avoid compressing four extra images on every frame.
        if now-last_camera[0] >= 1.0/10.0:
            last_camera[0]=now
            for name in ('top','side','opposite'):
                image=app.last_imgs.get(name)
                if image is not None:
                    images[name]=app.camera_preview(name,image).copy()
            grip=getattr(app,'_web_gripper',None)
            if grip is not None:
                images['gripper']=grip.copy()
        controls={key: str(widget.cget('state')) == 'normal'
                  for key,widget in getattr(app,'_web_controls',{}).items() if widget.winfo_exists()}
        status_var=getattr(app,'_web_status',None)
        ms=getattr(app,'ms',{})
        hud='loop %.1f/%s Hz  |  physics %.0f ms  |  cameras %.0f ms  |  3D %.0f ms' % (
            getattr(app,'fps_meas',0), getattr(app,'fps',0), ms.get('phys',0),
            ms.get('cam',0), ms.get('disp',0))
        tree=getattr(app,'tree',None)
        joints=[]
        if tree is not None and tree.winfo_exists():
            for item in tree.get_children(''):
                values=tree.item(item,'values')
                joints.append({'joint':str(tree.item(item,'text') or item),
                               'leader':str(values[0]) if len(values)>0 else '',
                               'target':str(values[1]) if len(values)>1 else '',
                               'actual':str(values[2]) if len(values)>2 else ''})
        leader_widget=getattr(app,'lbl_leader',None)
        leader_text=str(leader_widget.cget('text')) if leader_widget is not None else ''
        session=getattr(app,'session',None)
        cfg=getattr(session,'cfg',None)
        record={'state':str(getattr(session,'state','idle')),
                'episode':str(getattr(session,'ep_index','--')),
                'episodes':str(getattr(cfg,'n_episodes','--')),
                'frames':str(getattr(session,'frames','--'))}
        mapping=[]
        jmap=getattr(app,'jmap',None)
        if jmap is not None:
            for index,row in enumerate(joints):
                name=row['joint']
                signs=getattr(jmap,'sign',())
                offsets=getattr(jmap,'offset',())
                mapping.append({'joint':str(name),
                                'sign':str(signs[index]) if index<len(signs) else '',
                                'offset':str(offsets[index]) if index<len(offsets) else ''})
        world=getattr(app,'w',None)
        def xy(value):
            try: return '%.3f, %.3f' % (float(value[0]),float(value[1]))
            except (TypeError,ValueError,IndexError): return '--'
        scene={'black':xy(getattr(world,'black_xy',())),
               'brown':xy(getattr(world,'brown_xy',())),
               'lamps':str(len(getattr(world,'lamp_qadr',()))) if world is not None else '--'}
        vision=getattr(app,'_vision_window',None)
        yolo_enabled=bool(vision and vision.win.winfo_exists() and vision.enabled.get())
        auto=getattr(app,'_auto_leader',None)
        details={'run':auto.run_info() if mode=='scripted' and auto is not None else None,'leader':leader_text,'joints':joints,'record':record,'mapping':mapping,'scene':scene,'locked':objects_locked(),'yolo_enabled':yolo_enabled,'yolo_loaded':bool(vision and vision.loaded),'yolo_device':str(getattr(vision,'device','') or ''),'gpu':str(getattr(app,'skynex_renderer',None) or '').split('/')[0]}
        frame=(images,controls,status_var.get() if status_var else '',hud,getattr(app,'_web_gripper_status',''),details)
        try: frames.put_nowait(frame)
        except queue.Full:
            try:
                previous=frames.get_nowait()
                for key,value in previous[0].items():
                    if key!='scene' and key not in images:
                        images[key]=value
            except queue.Empty: pass
            try: frames.put_nowait(frame)
            except queue.Full: pass
    app._publish_ui_frame=submit
    app._web_scene_sent=False
    def worker():
        import cv2
        port=os.environ.get('SKYNEX_PORT','8766')
        next_send=0.0
        while not stop.is_set():
            try: frame=frames.get(timeout=0.5)
            except queue.Empty: continue
            delay=next_send-time.monotonic()
            if delay>0 and stop.wait(delay): break
            # Prefer the newest scene, retaining any camera refresh that arrived meanwhile.
            while True:
                try: newer=frames.get_nowait()
                except queue.Empty: break
                for key,value in frame[0].items():
                    if key!='scene' and key not in newer[0]:
                        newer[0][key]=value
                frame=newer
            images,controls,status,hud,gripper_status,details=frame
            encoded={}
            for name,img in images.items():
                quality=95 if name=='scene' else 90
                ok,data=cv2.imencode('.jpg',cv2.cvtColor(img,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,quality])
                if ok: encoded[name]=base64.b64encode(data).decode('ascii')
            payload=json.dumps({'token':token,'frame':{'mode':mode,'images':encoded,'controls':controls,'status':status,'hud':hud,'gripper_status':gripper_status,'details':details}}).encode()
            try:
                req=Request('http://127.0.0.1:'+port+'/api/sim-web-frame',data=payload,headers={'Content-Type':'application/json'},method='POST')
                with urlopen(req,timeout=1.5) as response:
                    result=json.load(response)
                    if 'scene' in encoded: app._web_scene_sent=True
                    if not minimized[0]:
                        try:
                            actions.put_nowait('__minimize__')
                            minimized[0]=True
                        except queue.Full: pass
                    for action in result.get('commands',[]):
                        try: actions.put_nowait(action)
                        except queue.Full: pass
            except Exception:
                pass
            next_send=time.monotonic()+1.0/30.0
    def drain():
        if not app.winfo_exists():
            stop.set()
            return
        while True:
            try: key=actions.get_nowait()
            except queue.Empty: break
            if key == '__minimize__':
                app.withdraw()
                continue
            if isinstance(key,dict) and 'start' in key:
                begin=getattr(app,'_scripted_start',None)
                if begin is not None:
                    begin(**key['start'])
                continue
            if isinstance(key,dict):
                phase=key.get('phase')
                if phase=='wheel':
                    app.zoom(key['direction'])
                else:
                    x=round(key['x']*max(1,app.canvas.winfo_width()))
                    y=round(key['y']*max(1,app.canvas.winfo_height()))
                    button=key['button']
                    if button==1 and objects_locked():
                        if getattr(app,'drag',None) is not None:
                            app.drag=None
                            app.mode=None
                            try: app.canvas.config(cursor='arrow')
                            except Exception: pass
                            continue
                        if phase=='down':
                            try:
                                if app.can_edit() and app.pick(x,y) is not None:
                                    continue
                            except Exception:
                                continue
                    event=SimpleNamespace(x=x,y=y)
                    if button == 1:
                        callback={'down':app.on_press,'move':app.on_move,'up':app.on_release}.get(phase)
                    else:
                        callback={'down':app.on_press_pan,'move':app.on_move_pan,'up':lambda e:setattr(app,'mode',None)}.get(phase)
                    if callback:
                        callback(event)
                continue
            if key == 'yolo_toggle':
                view=getattr(app,'_vision_window',None)
                if view is None or not view.win.winfo_exists():
                    from sim_yolo_vision import VisionWindow
                    import collect_ui as sim
                    view=app._vision_window=VisionWindow(app,sim)
                    view.win.withdraw()
                else:
                    view.enabled.set(not view.enabled.get())
                    view._toggle()
                continue
            widget=getattr(app,'_web_controls',{}).get(key)
            if widget is not None and widget.winfo_exists() and str(widget.cget('state'))=='normal':
                widget.invoke()
        app.after(20,drain)
    def minimize_native():
        if not app.winfo_exists():
            return
        app.update_idletasks()
        width,height=app.canvas.winfo_width(),app.canvas.winfo_height()
        if width<=200 or height<=200:
            app.after(60,minimize_native)
            return
        app._web_render_size=(width,height)
        app.rsize=(width,height)
        app._want=(width,height)
        app.withdraw()
        minimized[0]=True
    app.after(0,minimize_native)
    threading.Thread(target=worker,daemon=True).start()
    app.after(20,drain)
