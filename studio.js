(()=>{
const $=s=>document.querySelector(s),el=(t,c,v)=>{let x=document.createElement(t);x.className=c;if(v!=null)x.textContent=v;return x};
function notice(t,e=false){let n=$('#notice');n.textContent=t;n.className='p-space-md rounded-lg '+(e?'bg-error-container text-on-error-container':'bg-surface-container text-on-surface')}
async function api(u,p){let r=await fetch(u,p?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)}:{}),d=await r.json();if(!r.ok){const e=Error(d.error);e.status=r.status;throw e}return d}
let models=[];
function render(){
 let studioBox=$('#models');studioBox.replaceChildren();let q=$('#modelSearchInput').value.toLowerCase().trim();
 let matched=models.filter(m=>(m.name+' '+m.path+' '+m.source+' '+m.checkpoints.map(c=>c.policy).join(' ')).toLowerCase().includes(q));
 let found=matched.filter(m=>m.target==='sim'&&m.origin!=='lelab');
 const builtinMatch=('glf-act gap tha tu dong pick_place_sim simulator').includes(q);
 $('#empty').textContent='Chưa có model mô phỏng trong SkyNex.';
 $('#empty').hidden=!!found.length||builtinMatch;
 $('#studio-model-count').textContent=(found.length+(builtinMatch?1:0))+' mục';
 if(builtinMatch){
  const card=el('article','model-card flex flex-col justify-between p-space-md rounded-xl bg-surface-container-low hover:bg-surface-container/70 transition-all duration-200 group');
  card.innerHTML='<div class="flex flex-col gap-space-md"><div class="flex items-start justify-between gap-space-sm"><div class="flex flex-col gap-1 min-w-0"><h3 class="name font-headline-sm text-body-lg font-medium text-on-surface tracking-tight break-all mt-1"></h3><span class="source font-label-sm text-label-sm text-outline font-mono break-all"></span></div></div><div class="state p-space-sm rounded-lg bg-surface-container-lowest font-body-sm text-body-sm leading-relaxed text-on-surface-variant"></div></div><div class="model-actions pt-space-sm mt-space-sm bg-surface-container-low"><select class="w-full max-w-[200px] bg-surface-container-highest/60 text-on-surface font-label-sm text-label-sm px-2.5 py-1.5 rounded-lg font-mono"><option>pick_place_sim · glf-act</option></select><button type="button" class="prepare-button prepare-sim-button ml-auto inline-flex items-center gap-1.5 px-space-md py-1.5 rounded-lg bg-primary text-on-primary font-label-md text-label-md shrink-0">Chuẩn bị mô phỏng</button></div>';
  card.querySelector('.name').textContent='glf-act';card.querySelector('.source').textContent='pick_place_sim.pt';
  const state=card.querySelector('.state');state.textContent='—';
  const check=el('button','px-3 py-2 rounded-lg bg-surface-container-high text-secondary text-label-sm hover:bg-surface-container-highest','Kiểm tra file model');check.type='button';
  check.addEventListener('click',async()=>{check.disabled=true;state.dataset.result='checking';state.textContent='Đang kiểm tra file model…';
   try{const result=await api('/api/check-checkpoint-files',{id:'glf-act'}),issues=result.issues||[];state.dataset.result=issues.length?'missing':'complete';state.replaceChildren(el('div','file-result-title',issues.length?'Thiếu file hoặc file không hợp lệ:':'Đã đủ các file được kiểm tra để nạp model.'));issues.forEach(i=>state.append(el('div','',i.detail)))}
   catch(e){state.dataset.result='missing';state.textContent=e.status===400||e.status===404?'Máy chủ SkyNex chưa cập nhật. Hãy tắt và mở lại SkyNex.':'Không kiểm tra được: '+e.message}finally{check.disabled=false}});
  card.insertBefore(check,card.lastElementChild);
  card.querySelector('.prepare-button').addEventListener('click',()=>window.openGlfPrepare?.());studioBox.append(card);
 }
 
 
 for(let m of found){
  let card=el('article','model-card flex flex-col justify-between p-space-md rounded-xl bg-surface-container-low hover:bg-surface-container/70 transition-all duration-200 group');
  card.innerHTML='<div class="flex flex-col gap-space-md"><div class="flex items-start justify-between gap-space-sm"><div class="flex flex-col gap-1 min-w-0"><h3 class="name font-headline-sm text-body-lg font-medium text-on-surface tracking-tight break-all mt-1"></h3><span class="source font-label-sm text-label-sm text-outline font-mono break-all"></span></div></div><div class="state p-space-sm rounded-lg bg-surface-container-lowest font-body-sm text-body-sm leading-relaxed text-on-surface-variant"></div></div><div class="model-actions pt-space-sm mt-space-sm bg-surface-container-low"><select aria-label="Chọn checkpoint" class="w-full max-w-[200px] bg-surface-container-highest/60 text-on-surface font-label-sm text-label-sm px-2.5 py-1.5 rounded-lg font-mono"></select><button type="button" class="prepare-button ml-auto inline-flex items-center gap-1.5 px-space-md py-1.5 rounded-lg bg-primary text-on-primary font-label-md text-label-md shrink-0">Chuẩn bị chạy</button></div>';
  if(m.origin!=='lelab'){const remove=el('button','model-remove','');remove.type='button';remove.setAttribute('aria-label','Xóa '+m.name+' khỏi thư viện');remove.innerHTML='<span class="material-symbols-outlined text-[18px]">delete</span>';remove.addEventListener('click',()=>openRemoveDialog(m));card.querySelector('.name').parentElement.parentElement.append(remove)}
  card.querySelector('.name').textContent=m.name;card.querySelector('.source').textContent=m.source;if(m.target==='sim'){const b=card.querySelector('.prepare-button');b.textContent='Chuẩn bị mô phỏng';b.classList.add('prepare-sim-button')}
  const state=card.querySelector('.state');
  const checkedPaths=new Set();
  function showAudit(){
   state.replaceChildren();
   if(!checkedPaths.has(select.value)){state.dataset.result='';state.textContent='—';return}
   state.dataset.result='missing';
   if(!m.exists){state.textContent=m.origin==='lelab'?'Chưa tìm thấy model trong cache hoặc thư mục LeLab.':'Thư mục không còn tồn tại';return}
   if(!m.checkpoints.length){state.textContent='Không tìm thấy checkpoint hợp lệ';return}
   const cp=m.checkpoints.find(c=>c.path===select.value);
   if(!Array.isArray(cp?.issues)){state.dataset.result='checking';state.textContent='Chưa kiểm tra file model.';return}
   const issues=cp.issues.filter(i=>!['missing_dependency','unsupported_policy'].includes(i.code));
   state.dataset.result=issues.length?'missing':'complete';
   state.append(el('div','file-result-title',issues.length?'Thiếu file hoặc file không hợp lệ:':'Đã đủ các file được kiểm tra để nạp model.'));
   const labels={missing_file:'Thiếu file:',missing_dependency:'Thiếu thư viện:',unsupported_policy:'Policy chưa có trong môi trường:',invalid_config:'Cấu hình không hợp lệ:',invalid_processor:'Bộ xử lý không hợp lệ:',artifact_error:'Lỗi artifact:',missing_tokenizer_cache:'Chưa tìm thấy tokenizer trong cache:',missing_base_cache:'Chưa tìm thấy model nền trong cache:',missing_base_weights:'Chưa tìm thấy weights model nền trong cache:'};
   issues.forEach(issue=>{const line=el('div','');line.append(el('span','',labels[issue.code]||'Cần kiểm tra:'),document.createTextNode(' '+issue.detail));state.append(line)});
   const compatibility=cp?.robot_compatibility;
   if(compatibility&&compatibility.status!=='unverified'){
    const shapes=[compatibility.state_shape?.join(' × '),compatibility.action_shape?.join(' × ')];
    const robot=el('div','robot-file-compatibility');
    if(compatibility.status==='incompatible'){
     robot.dataset.state='incompatible';robot.append(el('strong','','Không tương thích định dạng SO-101'),el('span','',' · Checkpoint khai báo trạng thái '+(shapes[0]||'?')+' và action '+(shapes[1]||'?')+'. SkyNex cần 6 trạng thái và 6 action.'));
    }else{
     robot.dataset.state='unknown';robot.append(el('strong','','Chưa xác định được khả năng tương thích robot'),el('span','',' · Checkpoint chưa khai báo đầy đủ kích thước trạng thái và action.'));
    }
    state.append(robot);
    if(!issues.length)state.dataset.result='incompatible';
   }
  }
  let select=card.querySelector('select');if(!m.checkpoints.length)select.append(el('option','','Không có checkpoint'));
  m.checkpoints.forEach(c=>{let o=el('option','',c.name+' · '+c.policy);o.value=c.path;select.append(o)});select.disabled=!m.checkpoints.length;
  card.querySelector('.prepare-button').disabled=!m.checkpoints.length;card.querySelector('.prepare-button').addEventListener('click',()=>window.openPrepare(m.id,select.value));
  let check=el('button','px-3 py-2 rounded-lg bg-surface-container-high text-secondary text-label-sm hover:bg-surface-container-highest','Kiểm tra file model');
  check.type='button';check.disabled=!m.checkpoints.length;
  select.addEventListener('change',showAudit);
  check.addEventListener('click',async()=>{check.disabled=true;select.disabled=true;state.dataset.result='checking';state.textContent='Đang kiểm tra file model…';try{let result=await api('/api/check-checkpoint-files',{id:m.id,path:select.value});const cp=m.checkpoints.find(c=>c.path===select.value);if(cp){cp.issues=result.issues;cp.robot_compatibility=result.robot_compatibility}checkedPaths.add(select.value);showAudit()}catch(e){checkedPaths.delete(select.value);state.dataset.result='missing';state.textContent=e.status===404?'Máy chủ SkyNex chưa cập nhật. Hãy tắt và mở lại SkyNex.':'Không kiểm tra được: '+e.message}finally{check.disabled=false;select.disabled=false}});
  card.insertBefore(check,card.lastElementChild);studioBox.append(card);showAudit();
 }

}
async function refresh(){try{
 models=await api('/api/models');render();return true;
}catch(e){notice(e.message,true);return false}}

const removeDialog=$('#remove-dialog'), removeError=$('#remove-error'),removeSubmit=$('#remove-submit');
let removingId=null,removing=false;
function openRemoveDialog(model){removingId=model.id;$('#remove-description').innerHTML='Xóa <strong id="remove-name" class="text-on-surface"></strong> khỏi thư viện Windows? Các file model vẫn được giữ trên máy.';removeSubmit.textContent='Xóa khỏi thư viện';$('#remove-name').textContent=model.name;$('#remove-path').textContent=model.path;removeError.textContent='';removeError.classList.add('hidden');removeDialog.showModal()}
$('#remove-cancel').addEventListener('click',()=>{if(!removing)removeDialog.close()});
removeDialog.addEventListener('cancel',e=>{if(removing)e.preventDefault()});
$('#remove-form').addEventListener('submit',async e=>{
 e.preventDefault();if(!removingId||removing)return;removing=true;removeSubmit.disabled=true;removeError.classList.add('hidden');
 try{await api('/api/remove-model',{id:removingId});removeDialog.close();removingId=null;notice('Đã xóa model khỏi thư viện; file model vẫn được giữ.');await refresh()}
 catch(e){removeError.textContent=e.message;removeError.classList.remove('hidden')}
 finally{removing=false;removeSubmit.disabled=false}
});

document.querySelectorAll('dialog').forEach(modal=>{
 modal.addEventListener('click',event=>{
  if(event.target!==modal)return;
  const bounds=modal.getBoundingClientRect();
  if(event.clientX>=bounds.left&&event.clientX<=bounds.right&&event.clientY>=bounds.top&&event.clientY<=bounds.bottom)return;
  const cancelEvent=new Event('cancel',{cancelable:true});
  if(modal.dispatchEvent(cancelEvent))modal.close();
 });
});
$('#modelSearchInput').addEventListener('input',render);
api('/api/system').then(s=>$('#system').textContent='LeRobot '+s.lerobot+' · Python '+s.python).catch(()=>$('#system').textContent='Không đọc được môi trường');
refresh();
})();
