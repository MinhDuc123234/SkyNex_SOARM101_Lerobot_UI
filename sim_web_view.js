(()=>{
 const panels=()=>[...document.querySelectorAll('[data-sim-web]')];
 let open=false,latest=null,busy=false,sceneBusy=false,sceneSeq=0,sceneUrl=null,splitScene=null,startingUntil=0,policySession=null,policyBusy=false;
 const monitors=new WeakMap();
 const text=(panel,role,value)=>{const e=panel.querySelector('[data-role="'+role+'"]');if(e)e.textContent=value};
 function fillRows(panel,key,rows,fields){
  const body=panel.querySelector('[data-detail-rows="'+key+'"]');if(!body)return;
  body.replaceChildren();
  for(const row of rows||[]){
   const tr=document.createElement('tr');
   for(const field of fields){const td=document.createElement('td');td.textContent=row[field]||'--';tr.appendChild(td)}
   body.appendChild(tr);
  }
 }
 function formatClock(value){value=Math.max(0,Math.floor(value||0));return String(Math.floor(value/60)).padStart(2,'0')+':'+String(value%60).padStart(2,'0')}
 /** The run shown in the panel: a model session, or GLF-ACT described in the same terms by the simulator. */
 function currentRun(){
  if(latest?.active&&latest.mode==='scripted'){window.skynexGlfLaunch=null;const run=latest.details?.run;return run?{...run,id:'glf-act',target:'sim'}:null}
  const launch=window.skynexGlfLaunch;
  if(launch&&!latest?.active&&Date.now()/1000-launch.at<90)return {id:'glf-act',target:'sim',state:'loading',load_started_at:launch.at,started_at:null,elapsed:0,duration:launch.duration};
  return policySession;
 }
 let spaceHeld=false;  // a focused button must not be clicked by the same key press
 const ended=s=>!!s&&['stopped','error'].includes(s.state);
 async function sendAction(action,panel){
  try{
   const rerunModel=action==='rerun'&&latest?.mode==='policy';
   const r=await fetch(rerunModel?'/api/inference-rerun':'/api/sim-web-command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(rerunModel?{id:policySession?.id}:{action})});
   const d=await r.json();if(!r.ok)throw Error(d.error||'Command failed');
  }catch(e){text(panel,'status',e.message)}
 }
 /** Space pauses / continues the run, R resets the scene while it is paused. */
 function onKey(e){
  const space=e.code==='Space',reset=e.code==='KeyR';
  if(!open||!latest?.active||!(space||reset)||e.ctrlKey||e.altKey||e.metaKey||document.querySelector('dialog[open]'))return;
  if(e.target.closest?.('input,textarea,select,[contenteditable=true]'))return;
  const state=currentRun()?.state,controls=latest.controls||{},panel=panels().find(p=>!p.hidden);
  if(!panel)return;
  const action=space?(controls.pause?'pause':state==='paused'?(latest.mode==='scripted'?'run':'resume'):null):(state==='paused'?'reset':null);
  if(space&&(e.type==='keyup'?spaceHeld:action||spaceHeld)){e.preventDefault();e.stopPropagation();spaceHeld=e.type==='keydown'}
  if(e.type!=='keydown'||e.repeat)return;
  if(action&&controls[action])sendAction(action,panel);
 }
 function renderPolicyTiming(panel){
  const box=panel.querySelector('[data-role=policy-timing]'),s=currentRun();
  if(!box)return;
  if(!s||s.target!=='sim'||!s.id){box.hidden=true;return}
  box.hidden=false;
  const now=Date.now()/1000,duration=Number(s.duration)||0,state=s.state||'loading';
  const over=ended(s);
  const loadEnd=s.started_at||(over?(s.updated_at||s.load_started_at||now):now);
  const load=Math.max(0,loadEnd-(s.load_started_at||now));
  let elapsed=Number(s.elapsed)||0;
  if(state==='running'&&s.updated_at)elapsed+=Math.max(0,now-s.updated_at);
  const remaining=Math.max(0,duration-elapsed);
  const phase=state==='stopped'&&!s.started_at?'Model stopped before starting':({loading:'Loading model',connecting:'Connecting to simulator',waiting:'Waiting for camera frames',running:'Model is running',paused:'Model paused',stopping:'Stopping model',returning:'Returning robot',stopped:'Model run finished',error:'Model run error'})[state]||'Preparing model';
  text(panel,'policy-phase',phase);text(panel,'policy-load-time',formatClock(load));
  text(panel,'policy-remaining',!s.started_at?'--:--':formatClock(remaining));
  text(panel,'policy-message',over?(s.message||''):'');
 }
 function updateMonitor(panel,session){
  const monitor=monitors.get(panel);if(!monitor)return;
  const status=panel.querySelector('[data-monitor-status]');
  if(latest?.active&&latest.mode==='scripted'){
   if(monitor.sessionId!==null){monitor.charts.begin();monitor.sessionId=null}
   if(status)status.textContent='Live charts are available for imported policy models.';
   return;
  }
  if(!session||session.target!=='sim'||!session.id){
   if(status)status.textContent='Waiting for a model run...';
   return;
  }
  if(monitor.sessionId!==session.id){monitor.charts.begin();monitor.sessionId=session.id}
  const history=Array.isArray(session.telemetry_history)?session.telemetry_history:[];
  for(const sample of history)monitor.charts.add({id:session.id,...sample},true);
  monitor.charts.add(session,true);
  if(status)status.textContent=monitor.charts.hasData()
   ? (['stopped','error'].includes(session.state)?'Run ended - showing the latest telemetry.':'Updating while the model runs.')
   : 'Waiting for model telemetry...';
  const tab=panel.querySelector('[data-detail-panel=monitor]');
  if(tab&&!tab.hidden&&panel.querySelector('[data-role=details]')?.open)monitor.charts.refresh();
 }
 async function policyPoll(){
  if(open&&!policyBusy){
   policyBusy=true;
   try{
    const r=await fetch('/api/inference-session?history=1',{cache:'no-store'});
    if(!r.ok)throw Error('Monitor connection failed');
    policySession=await r.json();
    for(const panel of panels())if(!panel.hidden){renderPolicyTiming(panel);updateMonitor(panel,policySession)}
   }catch{
    for(const panel of panels())if(!panel.hidden){
     const status=panel.querySelector('[data-monitor-status]');
     if(status)status.textContent='Connection lost - trying to reconnect...';
    }
   }finally{policyBusy=false}
  }
  setTimeout(policyPoll,open?250:1500);
 }
 function renderDetails(panel,details){
  details=details||{};
  const leader=panel.querySelector('[data-detail-leader]');
  if(leader)leader.textContent=details.leader||'Leader not connected';
  fillRows(panel,'joints',details.joints,[ 'joint','leader','target','actual' ]);
  fillRows(panel,'mapping',details.mapping,[ 'joint','sign','offset' ]);
  for(const key of ['state','episode','episodes','frames']){
   const e=panel.querySelector('[data-record="'+key+'"]');if(e)e.textContent=details.record?.[key]||'--';
  }
  for(const key of ['black','brown','lamps']){
   const e=panel.querySelector('[data-scene="'+key+'"]');if(e)e.textContent=details.scene?.[key]||'--';
  }
 }
 function navigation(enabled){
  for(const nav of document.querySelectorAll('[data-sim-nav]')){
   nav.hidden=!enabled;
   nav.setAttribute('aria-hidden',enabled?'false':'true');
   nav.title='Open simulator';
  }
 }
 function showLibrary(){
  open=false;
  document.body.classList.remove('simulator-mode');
  for(const panel of panels()){
   const zoom=panel.querySelector('[data-role=zoom]');if(zoom?.open)zoom.close();
   panel.hidden=true;
  }
  const nav=document.querySelector('[data-sim-nav]');if(nav)nav.removeAttribute('aria-current');
 }
 function render(data){
  navigation(!!data.active||performance.now()<startingUntil);
  if(!data.active&&sceneUrl){URL.revokeObjectURL(sceneUrl);sceneUrl=null}
  for(const panel of panels()){
   panel.hidden=!open;
   if(!open)continue;
   text(panel,'heading',data.mode==='scripted'?'Automated pick & place':'Model simulation');
   text(panel,'hud',data.active?(data.hud||''):'');
   text(panel,'gripper-status',data.active?(data.gripper_status||''):'');
   text(panel,'status',data.active?(data.status||'Simulator connected'):'Waiting for simulator...');
   const lockNote=panel.querySelector('[data-role=object-lock]');if(lockNote)lockNote.hidden=!(data.active&&data.details&&data.details.locked);
   renderDetails(panel,data.active?data.details:null);
   panel.querySelector('[data-role=waiting]').hidden=!!data.active;
   for(const image of panel.querySelectorAll('[data-image]')){
    const key=image.dataset.image,value=data.active&&data.images&&data.images[key];
    if(key==='scene'&&data.active&&!value){
     if(sceneUrl&&image.getAttribute('src')!==sceneUrl)image.src=sceneUrl;
     continue;
    }
    if(value){const src='data:image/jpeg;base64,'+value;if(image.getAttribute('src')!==src)image.src=src}
    else image.removeAttribute('src');
   }
   const zoom=panel.querySelector('[data-role=zoom]'),zoomImage=panel.querySelector('[data-role=zoom-image]');
   if(zoom.open&&zoom.dataset.camera){
    const image=data.active&&data.images&&data.images[zoom.dataset.camera];
    if(image){const src='data:image/jpeg;base64,'+image;if(zoomImage.getAttribute('src')!==src)zoomImage.src=src}
    else zoomImage.removeAttribute('src');
   }
   for(const button of panel.querySelectorAll('[data-action]')){
    const action=button.dataset.action;
    if(action==='yolo_toggle'){
     const enabled=!!data.details?.yolo_enabled,loaded=!!data.details?.yolo_loaded;
     button.hidden=false;button.disabled=!data.active;
     button.textContent=enabled?(loaded?'YOLO: On':'YOLO: On (no model)'):'YOLO: Off';
     button.setAttribute('aria-pressed',enabled?'true':'false');
     continue;
    }
    button.hidden=(action==='resume'&&data.mode==='scripted')||(action==='run'&&data.mode==='policy')||
      (['pin','start_layout'].includes(action)&&!(action in (data.controls||{})));
    if(action==='rerun'&&data.mode==='policy'){button.hidden=false;button.disabled=!data.active||!ended(policySession)||!policySession.can_rerun;continue}
    button.disabled=!data.active||!data.controls||!data.controls[action];
   }
  }
 }
 async function poll(){
  if(!busy){
   busy=true;
   try{
    const watch=open?'1':'0';
    const r=await fetch('/api/sim-web?compact=1&watch='+watch,{cache:'no-store'});
    if(!r.ok)throw Error();
    latest=await r.json();render(latest);
   }catch{latest={active:false};render(latest)}finally{busy=false}
  }
  setTimeout(poll,open?100:1500);
 }
 async function scenePoll(){
  const started=performance.now();
  if(open&&!sceneBusy&&splitScene!==false){
   sceneBusy=true;
   try{
    const r=await fetch('/api/sim-web-scene?after='+sceneSeq,{cache:'no-store'});
    if(r.status===404){splitScene=false}
    else if(r.status===204){
     const n=Number(r.headers.get('X-Frame-Sequence'));
     if(Number.isFinite(n)&&n<sceneSeq){sceneSeq=0;if(sceneUrl)URL.revokeObjectURL(sceneUrl);sceneUrl=null}
    }else if(r.ok){
     const n=Number(r.headers.get('X-Frame-Sequence')),blob=await r.blob();
     if(Number.isFinite(n))sceneSeq=n;
     const url=URL.createObjectURL(blob),old=sceneUrl;sceneUrl=url;splitScene=true;
     for(const panel of panels())if(!panel.hidden)panel.querySelector('[data-image=scene]').src=url;
     if(old)URL.revokeObjectURL(old);
    }
   }catch{}finally{sceneBusy=false}
  }
  setTimeout(scenePoll,open&&splitScene!==false?Math.max(0,33-(performance.now()-started)):250);
 }
 function initialize(){
  const nav=document.querySelector('[data-sim-nav]');
  nav?.addEventListener('click',e=>{
   e.preventDefault();
   if(nav.hidden)return;
   showSimulator();
  });
  const mainNav=document.querySelector('[data-path=main]');
  mainNav?.addEventListener('click',e=>{if(open&&location.pathname==='/'){e.preventDefault();showLibrary()}});
  for(const panel of panels()){
   const anchor=panel.querySelector('[data-monitor-anchor]');
   if(anchor&&window.createInferenceCharts){
    const charts=window.createInferenceCharts(anchor,{maxSamples:200});
    charts.begin();monitors.set(panel,{charts,sessionId:null});
   }
   const scene=panel.querySelector('[data-image=scene]');
   let held=null,lastMove=0,chain=Promise.resolve();
   function sendPointer(payload){
    chain=chain.catch(()=>{}).then(()=>fetch('/api/sim-web-pointer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}));
   }
   function coords(e){
    const rect=scene.getBoundingClientRect(),nw=scene.naturalWidth,nh=scene.naturalHeight;
    if(!nw||!nh)return null;
    const scale=Math.min(rect.width/nw,rect.height/nh),w=nw*scale,h=nh*scale;
    const x=(e.clientX-rect.left-(rect.width-w)/2)/w,y=(e.clientY-rect.top-(rect.height-h)/2)/h;
    return {x:Math.max(0,Math.min(1,x)),y:Math.max(0,Math.min(1,y))};
   }
   scene.addEventListener('contextmenu',e=>e.preventDefault());
   scene.addEventListener('pointerdown',e=>{if(!latest?.active||![0,2].includes(e.button))return;const p=coords(e);if(!p)return;e.preventDefault();held=e.button===0?1:3;scene.setPointerCapture(e.pointerId);sendPointer({phase:'down',button:held,...p})});
   scene.addEventListener('pointermove',e=>{if(!held||performance.now()-lastMove<30)return;const p=coords(e);if(!p)return;lastMove=performance.now();sendPointer({phase:'move',button:held,...p})});
   const release=e=>{if(!held)return;const p=coords(e);if(p)sendPointer({phase:'up',button:held,...p});held=null};
   scene.addEventListener('pointerup',release);scene.addEventListener('pointercancel',release);
   scene.addEventListener('wheel',e=>{if(!latest?.active)return;e.preventDefault();sendPointer({phase:'wheel',direction:e.deltaY<0?-1:1})},{passive:false});
   const zoom=panel.querySelector('[data-role=zoom]');
   panel.querySelector('[data-role=zoom-close]').addEventListener('click',()=>zoom.close());
   for(const image of panel.querySelectorAll('.sim-web-camera img')){
    image.tabIndex=0;image.setAttribute('role','button');
    const show=()=>{if(!image.getAttribute('src'))return;zoom.dataset.camera=image.dataset.image;panel.querySelector('[data-role=zoom-image]').src=image.src;zoom.showModal()};
    image.addEventListener('click',show);
    image.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();show()}});
   }
   panel.querySelector('[data-role=details]')?.addEventListener('toggle',()=>{if(!panel.hidden)requestAnimationFrame(()=>monitors.get(panel)?.charts.refresh())});
   for(const tab of panel.querySelectorAll('[data-detail-tab]')){
    tab.addEventListener('click',()=>{
     const selected=tab.dataset.detailTab;
     for(const item of panel.querySelectorAll('[data-detail-tab]'))item.setAttribute('aria-selected',item===tab?'true':'false');
     for(const section of panel.querySelectorAll('[data-detail-panel]'))section.hidden=section.dataset.detailPanel!==selected;
     if(selected==='monitor')requestAnimationFrame(()=>monitors.get(panel)?.charts.refresh());
    });
   }
   for(const button of panel.querySelectorAll('[data-action]')){
    button.addEventListener('click',async()=>{
     button.disabled=true;
     await sendAction(button.dataset.action,panel);
    });
   }
  }
  if(new URLSearchParams(location.search).get('sim')==='1'){
   history.replaceState(null,'',location.pathname);
   window.skynexOpenSim();
  }
  window.addEventListener('keydown',onKey,true);window.addEventListener('keyup',onKey,true);
  window.addEventListener('resize',()=>{for(const panel of panels())if(!panel.hidden)monitors.get(panel)?.charts.refresh()});
  poll();scenePoll();policyPoll();
 }
 function showSimulator(){
  open=true;
  document.body.classList.add('simulator-mode');
  const nav=document.querySelector('[data-sim-nav]');
  if(nav){nav.hidden=false;nav.setAttribute('aria-hidden','false');nav.setAttribute('aria-current','page')}
  for(const panel of panels())panel.hidden=false;
  if(latest)render(latest);
 }
 window.skynexOpenSim=()=>{
  if(!panels().length){window.skynexHandoffNavigation=true;location.href='/?sim=1';return}
  startingUntil=performance.now()+15000;
  navigation(true);
  const dialog=document.querySelector('#prepare-dialog');
  if(dialog?.open){window.skynexDetachPrepare=true;dialog.close()}
 };
 if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',initialize,{once:true});else initialize();
})();
