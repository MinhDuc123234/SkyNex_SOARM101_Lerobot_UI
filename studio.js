(()=>{
const $=s=>document.querySelector(s);
$('#glf-prepare').addEventListener('click',()=>window.openGlfPrepare());

document.querySelectorAll('dialog').forEach(modal=>{
 modal.addEventListener('click',event=>{
  if(event.target!==modal)return;
  const bounds=modal.getBoundingClientRect();
  if(event.clientX>=bounds.left&&event.clientX<=bounds.right&&event.clientY>=bounds.top&&event.clientY<=bounds.bottom)return;
  const cancelEvent=new Event('cancel',{cancelable:true});
  if(modal.dispatchEvent(cancelEvent))modal.close();
 });
});
fetch('/api/system').then(r=>r.json()).then(s=>$('#system').textContent='LeRobot '+s.lerobot+' · Python '+s.python).catch(()=>$('#system').textContent='Không đọc được môi trường');
})();
