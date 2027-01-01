(()=>{
 const dialog=document.querySelector('#prepare-dialog'),select=document.querySelector('#modal-checkpoint');
 const warnings=document.querySelector('#modal-warnings'),errorBox=document.querySelector('#modal-run-error'),run=document.querySelector('#modal-run'),status=document.querySelector('#modal-run-status');
 let model=null,loadVersion=0,simMode=false,glfMode=false,layoutsLoaded=false,simDetached=false;
 const SIM_CAMS=['top','side','opposite','wrist','front'];
 const simPanel=document.querySelector('#modal-sim'),simCams=document.querySelector('#modal-sim-cams');
 function defaultSimCam(name,used){
  name=name.toLowerCase().replace(/^cam_/,'');
  const guess={head:'top',camera1:'top',top:'top',side:'side',camera3:'side',wrist:'wrist',camera2:'wrist',opposite:'opposite',front:'front'}[name];
  if(guess&&!used.has(guess))return guess;return SIM_CAMS.find(c=>!used.has(c))||SIM_CAMS[0];
 }
 function buildSimCams(){
  const inputs=settings.cameraInputs();simCams.replaceChildren();
  if(glfMode){simCams.innerHTML='<p class="prepare-sim-note">Tự động gán: top -> top</p>';return}
  if(!inputs){simCams.innerHTML='<p class="prepare-sim-note">Không đọc được camera của checkpoint.</p>';return}
  const used=new Set(),rows=[];
  inputs.forEach(input=>{const name=input.source.slice('observation.images.'.length),camera=defaultSimCam(name,used);used.add(camera);rows.push(name+' -> '+camera)});
  simCams.innerHTML='<p class="prepare-sim-note">Tự động gán: '+rows.join(' | ')+'</p>';
 }
 async function loadLayouts(){
  if(layoutsLoaded)return;const sel=document.querySelector('#modal-sim-layout');
  try{const r=await (await fetch('/api/scene-layouts')).json();(r.layouts||[]).forEach(l=>sel.add(new Option(l.name||l.file,l.file)));layoutsLoaded=true;
   const keep=localStorage.getItem('skynex.collect.layout')||'';if([...sel.options].some(o=>o.value===keep))sel.value=keep}catch(e){}
  window.skyNexGpuMenu(document.querySelector('#modal-sim-gpu'));
 }
 function simSettings(){
  const inputs=settings.cameraInputs()||[],cameras={},roles={},used=new Set();
  if(!glfMode)inputs.forEach((input,i)=>{const name=input.source.slice('observation.images.'.length);cameras[input.source]=defaultSimCam(name,used);used.add(cameras[input.source]);roles[input.source]=['head','side','wrist'][i]});
  return {cameras,roles,layout:document.querySelector('#modal-sim-layout').value,gpu:document.querySelector('#modal-sim-gpu').value,reset:document.querySelector('#modal-sim-reset').checked,mapping:document.querySelector('#modal-sim-mapping').value};
 }
 function clearError(){warnings.replaceChildren();errorBox.hidden=true}
 function warning(text){let li=document.createElement('li');li.textContent=text;warnings.append(li)}
 const settings=window.createInferenceSettings(dialog.querySelector('.prepare-policy'));
 const controller=window.createInferenceController({status:text=>status.textContent=text,onFinish:()=>{simDetached=false}});
 function update(){
  const cp=model?.checkpoints.find(c=>c.path===select.value),type=cp?.policy?.toLowerCase();
  document.querySelector('#modal-prompt-hint').textContent=type==='multi_task_dit'?'Nhập mô tả tác vụ giống dữ liệu dùng để huấn luyện model.':type==='act'||type==='smolvla'?'':'Chưa xác định cách policy sử dụng prompt.';
  if(glfMode){buildSimCams();clearError();return}
  const loading=settings.checkpoint(model,select.value);
  if(simMode){Promise.resolve(loading).then(()=>{if(simMode)buildSimCams()})}
  clearError();
 }
 select.addEventListener('change',update);
 window.openGlfPrepare=()=>{
  run.disabled=false;select.disabled=false;
  model={name:'glf-act',target:'sim',checkpoints:[]};simMode=true;glfMode=true;
  dialog.classList.add('prepare-sim','prepare-glf');simPanel.hidden=false;
  document.querySelector('#prepare-dialog-title').textContent='Chuẩn bị chạy trong mô phỏng';
  document.querySelector('#modal-prompt-hint').textContent='';document.querySelector('#modal-duration').value='600';status.textContent='';loadLayouts();
  document.querySelector('#modal-model-name').textContent='GLF-ACT';
  select.replaceChildren(new Option('pick_place_sim · glf-act','builtin'));
  document.querySelector('#modal-run').textContent='Mở sim & chạy model';
  buildSimCams();clearError();dialog.showModal();
 };
 window.openPrepare=async(id,checkpoint)=>{
  run.disabled=false;select.disabled=false;
  model=null;simMode=false;glfMode=false;dialog.classList.remove('prepare-sim','prepare-glf');simPanel.hidden=true;const version=++loadVersion;document.querySelector('#prepare-dialog-title').textContent='Chuẩn bị chạy trong mô phỏng';document.querySelector('#modal-model-name').textContent='Đang tải model…';document.querySelector('#modal-prompt').value='';document.querySelector('#modal-duration').value='60';select.replaceChildren(new Option('Đang tải…',''));clearError();status.textContent='';dialog.showModal();
  try{
   const response=await fetch('/api/models');if(!response.ok)throw Error('Không đọc được thư viện model.');
   const models=await response.json();if(version!==loadVersion||!dialog.open)return;
   model=models.find(m=>m.id===id);
   if(!model)throw Error('Không tìm thấy model trong thư viện.');
   simMode=true;glfMode=false;dialog.classList.remove('prepare-glf');dialog.classList.add('prepare-sim');simPanel.hidden=false;
   run.textContent='Mở sim & chạy model';loadLayouts();
   document.querySelector('#modal-model-name').textContent=model.name;select.replaceChildren();
   if(!model.checkpoints.length)select.add(new Option('Không tìm thấy checkpoint',''));
   model.checkpoints.forEach(c=>select.add(new Option(c.name+' · '+c.policy,c.path)));
   if(model.checkpoints.some(c=>c.path===checkpoint))select.value=checkpoint;
   update();
  }catch(e){if(version!==loadVersion||!dialog.open)return;document.querySelector('#modal-model-name').textContent=window.robotStudioI18n?.t(e.message)||e.message;select.replaceChildren(new Option('Không có checkpoint',''))}
 };
 run.addEventListener('click',async()=>{
  if(glfMode){
   if(run.disabled)return;
   const durationInput=document.querySelector('#modal-duration'),duration=durationInput.valueAsNumber;clearError();
   if(!durationInput.checkValidity()||!Number.isInteger(duration)){warning('Thời gian chạy phải là số giây nguyên lớn hơn 0.');errorBox.hidden=false;return}
   const {gpu,reset}=simSettings(),layout='';  // always the default scene: the dialog has no layout choice
   run.disabled=true;window.skynexGlfLaunch={at:Date.now()/1000,duration};
   try{const r=await fetch('/api/scripted-sim-launch',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({duration,layout,gpu,reset})});const d=await r.json();if(!r.ok)throw Error(d.error||d.message||'Could not start GLF-ACT');dialog.close();window.skynexOpenSim?.()}
   catch(e){window.skynexGlfLaunch=null;clearError();warning(e.message);errorBox.hidden=false}
   finally{run.disabled=false}
   return;
  }
  let selectedSettings;
  let sim=null;
  try{selectedSettings=settings.values();sim=simSettings()}catch(e){clearError();warning(e.message);errorBox.hidden=false;return}
  const version=loadVersion,duration=document.querySelector('#modal-duration').valueAsNumber;
  run.disabled=true;select.disabled=true;clearError();
  window.skynexInferenceLaunched=()=>{simDetached=true;run.disabled=false;select.disabled=false;window.skynexDetachPrepare=true;dialog.close()};
  controller.start(model,select.value,duration,document.querySelector('#modal-prompt').value,selectedSettings,sim).catch(e=>{if(version===loadVersion&&dialog.open){warning(e.message);errorBox.hidden=false;run.disabled=false;select.disabled=false}});
 });
 const close=()=>dialog.close();
 document.querySelector('#prepare-close').addEventListener('click',close);document.querySelector('#prepare-cancel').addEventListener('click',close);
 dialog.addEventListener('close',()=>{loadVersion++;const keep=(!!window.skynexDetachPrepare&&simMode)||simDetached;window.skynexDetachPrepare=false;if(!keep)controller.stop(true);});
})();
