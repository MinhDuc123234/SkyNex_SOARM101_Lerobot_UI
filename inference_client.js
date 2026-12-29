(()=>{
 const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
 async function api(path,body){
  const response=await fetch(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
  const data=await response.json();if(!response.ok)throw Error(data.error||'Không kết nối được máy chủ.');return data;
 }
 window.createInferenceController=({status,onFinish})=>{
  let id=null,stopRequested=false,abortRequested=false;
  async function stop(abort=false){
   stopRequested=true;abortRequested ||= abort;
   if(id)try{await api('/api/inference-stop',{id,abort})}catch{}
  }
  async function start(model,checkpoint,duration,prompt,settings,sim){
   if(id)throw Error('Model đang chạy.');
   stopRequested=false;abortRequested=false;
   const fps=settings.fps??30;
   if(!Number.isInteger(duration)||duration<1||duration>3600)throw Error('Thời gian chạy phải từ 1 đến 3600 giây.');
   if(!Number.isInteger(fps)||fps<1||fps>60)throw Error('FPS phải là số nguyên từ 1 đến 60.');
   if(!model||!model.checkpoints.some(c=>c.path===checkpoint))throw Error('Chưa có checkpoint hợp lệ.');
   const selected=model.checkpoints.find(c=>c.path===checkpoint);
   if(selected.policy?.toLowerCase()==='smolvla'&&!prompt.trim())throw Error('Nhập prompt cho model SmolVLA.');
   status('Đang kiểm tra checkpoint…');
   const check=await api('/api/validate-checkpoint',{id:model.id,path:checkpoint,camera_roles:sim.roles});
   if(stopRequested){onFinish(null);return}
   if(!check.weights_present)throw Error('Không tìm thấy file model.safetensors.');
   const {fps:unusedFps,...serverSettings}=settings;
   status('Đang mở simulator…');
   const result=await api('/api/inference-start',{id:model.id,path:checkpoint,duration,prompt,fps,settings:serverSettings,target:'sim',sim:{cameras:sim.cameras,layout:sim.layout,gpu:sim.gpu,reset:sim.reset,mapping:sim.mapping}});
   id=result.id;
   window.skynexInferenceLaunched?.({id,duration});
   if(stopRequested)await stop(abortRequested);
   try{
    let session=null,nextPoll=0;
    while(id){
     const tick=performance.now();
     if(!session||tick>=nextPoll){
      session=await api('/api/inference-session');nextPoll=performance.now()+200;
      if(session.id!==id)throw Error('Phiên model đã thay đổi.');
      status(session.message||'Đang chạy model…');
      if(['stopped','error'].includes(session.state)){
       const error=session.state==='error'?session.message:null;id=null;onFinish(error);return;
      }
     }
     await sleep(Math.max(0,200-(performance.now()-tick)));
    }
   }catch(e){await stop(true);id=null;onFinish(e.message)}
  }
  return {start,stop};
 };
})();
