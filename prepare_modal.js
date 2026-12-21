(()=>{
 const dialog=document.querySelector('#prepare-dialog'),select=document.querySelector('#modal-checkpoint');
 const warnings=document.querySelector('#modal-warnings'),errorBox=document.querySelector('#modal-run-error'),run=document.querySelector('#modal-run'),stop=document.querySelector('#modal-stop'),back=document.querySelector('#modal-back'),exportButton=document.querySelector('#modal-export'),status=document.querySelector('#modal-run-status');
 let model=null,loadVersion=0,simMode=false,layoutsLoaded=false;
 const SIM_CAMS=[['top','top · nhìn từ trên xuống'],['side','side · bên hông'],['opposite','opposite · phía khay nâu'],['wrist','wrist · camera cổ tay'],['front','front · phía trước robot']];
 const simPanel=document.querySelector('#modal-sim'),simCams=document.querySelector('#modal-sim-cams');
 function defaultSimCam(name,used){
  name=name.toLowerCase().replace(/^cam_/,'');
  const guess={head:'top',camera1:'top',top:'top',side:'side',camera3:'side',wrist:'wrist',camera2:'wrist',opposite:'opposite',front:'front'}[name];
  if(guess&&!used.has(guess))return guess;return (SIM_CAMS.find(([c])=>!used.has(c))||SIM_CAMS[0])[0];
 }
 function buildSimCams(){
  const inputs=settings.cameraInputs();simCams.replaceChildren();
  if(!inputs){simCams.innerHTML='<p class="prepare-sim-note">Không đọc được camera của checkpoint.</p>';return}
  let saved={};try{saved=JSON.parse(localStorage.getItem('skynex.sim.cams.'+select.value)||'{}')}catch(e){}
  const used=new Set();
  inputs.forEach(input=>{
   const name=input.source.slice('observation.images.'.length);
   const label=document.createElement('label');label.className='prepare-field';
   label.innerHTML='<span></span><select></select>';label.querySelector('span').textContent='Đầu vào model: '+name;
   const sel=label.querySelector('select');sel.dataset.source=input.source;
   SIM_CAMS.forEach(([v,t])=>sel.add(new Option('Camera ảo '+t,v)));
   const pick=SIM_CAMS.some(([c])=>c===saved[input.source])?saved[input.source]:defaultSimCam(name,used);sel.value=pick;used.add(pick);
   sel.addEventListener('change',()=>{const map={};simCams.querySelectorAll('select').forEach(s=>map[s.dataset.source]=s.value);try{localStorage.setItem('skynex.sim.cams.'+select.value,JSON.stringify(map))}catch(e){}});
   simCams.append(label);
  });
 }
 async function loadLayouts(){
  if(layoutsLoaded)return;const sel=document.querySelector('#modal-sim-layout');
  try{const r=await (await fetch('/api/scene-layouts')).json();(r.layouts||[]).forEach(l=>sel.add(new Option(l.name||l.file,l.file)));layoutsLoaded=true;
   const keep=localStorage.getItem('skynex.collect.layout')||'';if([...sel.options].some(o=>o.value===keep))sel.value=keep}catch(e){}
  try{const g=localStorage.getItem('skynex.collect.gpu');if(g)document.querySelector('#modal-sim-gpu').value=g}catch(e){}
 }
 function simSettings(){
  const inputs=settings.cameraInputs()||[],cameras={},roles={},seen=new Set();
  simCams.querySelectorAll('select').forEach(s=>{cameras[s.dataset.source]=s.value});
  inputs.forEach((input,i)=>{roles[input.source]=['head','side','wrist'][i]});
  for(const v of Object.values(cameras)){if(seen.has(v))throw Error('Mỗi đầu vào của model phải dùng một camera ảo khác nhau.');seen.add(v)}
  if(!inputs.length||inputs.some(i=>!cameras[i.source]))throw Error('Chọn camera ảo cho từng đầu vào của model.');
  return {cameras,roles,layout:document.querySelector('#modal-sim-layout').value,gpu:document.querySelector('#modal-sim-gpu').value,reset:document.querySelector('#modal-sim-reset').checked};
 }
 function clearError(){warnings.replaceChildren();errorBox.hidden=true}
 function warning(text){let li=document.createElement('li');li.textContent=text;warnings.append(li)}
 const progress=window.createInferenceProgress(dialog.querySelector('.prepare-policy'));
 const settings=window.createInferenceSettings(dialog.querySelector('.prepare-policy'));
 const charts=window.createInferenceCharts(dialog.querySelector('#camera-section'));
 const controller=window.createInferenceController({status:text=>status.textContent=text,onProgress:session=>{progress.update(session);charts.add(session);stop.textContent=['stopping','returning'].includes(session.state)?'Dừng ngay':'Dừng model'},onFinish:error=>{if(error&&dialog.open){clearError();warning(error);errorBox.hidden=false;progress.update({state:'error',message:error})}stop.hidden=true;run.disabled=false;select.disabled=false}});
 function update(){
  const cp=model?.checkpoints.find(c=>c.path===select.value),type=cp?.policy?.toLowerCase();
  document.querySelector('#modal-prompt-hint').textContent=type==='multi_task_dit'?'Nhập mô tả tác vụ giống dữ liệu dùng để huấn luyện model.':type==='act'||type==='smolvla'?'':'Chưa xác định cách policy sử dụng prompt.';
  const loading=settings.checkpoint(model,select.value);
  if(simMode){simCams.innerHTML='<p class="prepare-sim-note">Đang đọc camera của checkpoint…</p>';Promise.resolve(loading).then(()=>{if(simMode)buildSimCams()})}
  clearError();
 }
 select.addEventListener('change',update);
 window.openPrepare=async(id,checkpoint)=>{
  model=null;simMode=false;dialog.classList.remove('prepare-sim');simPanel.hidden=true;const version=++loadVersion;progress.reset();charts.reset();exportButton.hidden=true;dialog.classList.remove('inference-active');back.hidden=true;document.querySelector('#prepare-dialog-title').textContent='Chuẩn bị chạy';document.querySelector('#modal-model-name').textContent='Đang tải model…';document.querySelector('#modal-prompt').value='';document.querySelector('#modal-duration').value='60';select.replaceChildren(new Option('Đang tải…',''));clearError();status.textContent='';dialog.showModal();
  try{
   const response=await fetch('/api/models');if(!response.ok)throw Error('Không đọc được thư viện model.');
   const models=await response.json();if(version!==loadVersion||!dialog.open)return;
   model=models.find(m=>m.id===id);
   if(!model)throw Error('Không tìm thấy model trong thư viện.');
   simMode=model.target==='sim';dialog.classList.toggle('prepare-sim',simMode);simPanel.hidden=!simMode;
   document.querySelector('#prepare-dialog-title').textContent=simMode?'Chuẩn bị chạy trong mô phỏng':'Chuẩn bị chạy';run.textContent=simMode?'Mở sim & chạy model':'Chạy model';
   if(simMode)loadLayouts();
   document.querySelector('#modal-model-name').textContent=model.name+(simMode?' · model mô phỏng':' · model robot thật');select.replaceChildren();
   if(!model.checkpoints.length)select.add(new Option('Không tìm thấy checkpoint',''));
   model.checkpoints.forEach(c=>select.add(new Option(c.name+' · '+c.policy,c.path)));
   if(model.checkpoints.some(c=>c.path===checkpoint))select.value=checkpoint;
   update();
  }catch(e){if(version!==loadVersion||!dialog.open)return;document.querySelector('#modal-model-name').textContent=e.message;select.replaceChildren(new Option('Không có checkpoint',''))}
 };
 run.addEventListener('click',async()=>{
  let selectedSettings;
  let sim=null;
  try{selectedSettings=settings.values(simMode?{sim:true}:undefined);if(simMode)sim=simSettings()}catch(e){clearError();warning(e.message);errorBox.hidden=false;return}
  const version=loadVersion;run.disabled=true;stop.hidden=false;back.hidden=true;exportButton.hidden=true;select.disabled=true;clearError();dialog.classList.add('inference-active');document.querySelector('#prepare-dialog-title').textContent='Theo dõi chạy model';progress.begin(document.querySelector('#modal-duration').valueAsNumber);charts.begin();
  try{await controller.start(model,select.value,document.querySelector('#modal-duration').valueAsNumber,document.querySelector('#modal-prompt').value,selectedSettings,sim)}
  catch(e){if(version===loadVersion&&dialog.open){progress.update({state:'error',message:e.message});warning(e.message);errorBox.hidden=false;errorBox.scrollIntoView({block:'nearest'})}}
  finally{run.disabled=false;stop.hidden=true;select.disabled=false;if(version===loadVersion&&dialog.open){back.hidden=false;exportButton.hidden=!charts.hasData()}}
 });
 back.addEventListener('click',()=>{dialog.classList.remove('inference-active');document.querySelector('#prepare-dialog-title').textContent='Chuẩn bị chạy';back.hidden=true;exportButton.hidden=true;progress.reset();charts.reset();clearError();status.textContent=''});
 exportButton.addEventListener('click',async()=>{exportButton.disabled=true;try{await charts.save()}catch(e){charts.error(e.message)}finally{exportButton.disabled=false}});
 stop.addEventListener('click',()=>{status.textContent='Đang dừng model…';progress.update({state:'stopping',message:'Đang dừng model…'});stop.textContent='Dừng ngay';controller.stop()});
 const close=()=>dialog.close();
 document.querySelector('#prepare-close').addEventListener('click',close);document.querySelector('#prepare-cancel').addEventListener('click',close);
 dialog.addEventListener('close',()=>{loadVersion++;controller.stop(true);document.dispatchEvent(new Event('robot-studio-stop-cameras'))});
})();
