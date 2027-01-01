/* Home page: 3D view of the SO-101 follower URDF with a slider per joint. Display only, it never moves a robot. */
import * as THREE from 'three';
import {OrbitControls} from '/assets/so101/OrbitControls.js';
import {GLTFLoader} from '/assets/so101/GLTFLoader.js';
import {toCreasedNormals} from '/assets/so101/BufferGeometryUtils.js';
import {MeshoptDecoder} from '/assets/so101/meshopt_decoder.module.js';

const BASE='/assets/so101/',ORDER=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper'];
const root=document.querySelector('#robot-viewer'),canvas=root.querySelector('canvas'),status=root.querySelector('.robot-viewer-status');
const UNITS={deg:{scale:180/Math.PI,digits:1,step:1},rad:{scale:1,digits:3,step:.01}};

const triple=(node,name)=>(node?.getAttribute(name)||'0 0 0').trim().split(/\s+/).map(Number);
function place(object,origin){
 const [x,y,z]=triple(origin,'xyz'),[r,p,w]=triple(origin,'rpy');
 object.position.set(x,y,z);object.rotation.set(r,p,w,'ZYX');  // URDF: roll, pitch, yaw about fixed axes
}
const child=(node,tag)=>[...node.children].find(c=>c.tagName===tag);

async function loadRobot(){
 const response=await fetch(BASE+'robot.urdf');if(!response.ok)throw Error('robot.urdf '+response.status);
 const urdf=new DOMParser().parseFromString(await response.text(),'text/xml').documentElement;
 const loader=new GLTFLoader().setMeshoptDecoder(MeshoptDecoder),files=new Map(),links={},joints={},children=new Set();
 const colors={};
 for(const m of urdf.children)if(m.tagName==='material')colors[m.getAttribute('name')]=child(m,'color').getAttribute('rgba').split(' ').map(Number);
 const materials=Object.fromEntries(Object.entries(colors).map(([name,[r,g,b]])=>[name,new THREE.MeshStandardMaterial({color:new THREE.Color().setRGB(r,g,b,THREE.SRGBColorSpace),roughness:.55,metalness:.05})]));
 const mesh=file=>{if(!files.has(file))files.set(file,loader.loadAsync(BASE+file).then(g=>{
  g.scene.traverse(o=>{if(o.isMesh)o.geometry=toCreasedNormals(o.geometry,.6)});return g.scene}));return files.get(file)};  // the files have no normals
 const waiting=[];
 for(const node of urdf.children){
  if(node.tagName!=='link')continue;
  const link=links[node.getAttribute('name')]=new THREE.Group();
  for(const visual of node.children){
   if(visual.tagName!=='visual')continue;
   const holder=new THREE.Group();place(holder,child(visual,'origin'));link.add(holder);
   const material=materials[child(visual,'material').getAttribute('name')];
   waiting.push(mesh(visual.querySelector('mesh').getAttribute('filename')).then(scene=>{
    const part=scene.clone();part.traverse(o=>{if(o.isMesh){o.material=material;o.castShadow=o.receiveShadow=true}});holder.add(part)}));
  }
 }
 for(const node of urdf.children){
  if(node.tagName!=='joint')continue;
  const frame=new THREE.Group(),turning=new THREE.Group(),name=child(node,'child').getAttribute('link');
  place(frame,child(node,'origin'));frame.add(turning);turning.add(links[name]);links[child(node,'parent').getAttribute('link')].add(frame);children.add(name);
  if(node.getAttribute('type')!=='revolute')continue;
  const limit=child(node,'limit'),axis=new THREE.Vector3(...triple(child(node,'axis'),'xyz')).normalize();
  joints[node.getAttribute('name')]={value:0,lower:Number(limit.getAttribute('lower')),upper:Number(limit.getAttribute('upper')),
   set(v){this.value=v;turning.quaternion.setFromAxisAngle(axis,v)}};
 }
 await Promise.all(waiting);
 return {object:links[Object.keys(links).find(n=>!children.has(n))],joints};
}

function buildPanel(joints,changed){
 const panel=root.querySelector('.joint-panel'),list=panel.querySelector('[data-joints]'),rows=[];let unit='deg';
 const show=row=>{const u=UNITS[unit],text=(row.joint.value*u.scale).toFixed(u.digits);row.number.value=text;row.slider.value=row.joint.value;row.slider.setAttribute('aria-valuetext',text+' '+unit)};
 const set=(row,value)=>{row.joint.set(Math.min(row.joint.upper,Math.max(row.joint.lower,value)));show(row);changed()};
 for(const name of ORDER){
  const joint=joints[name],div=document.createElement('div'),label=document.createElement('label'),slider=document.createElement('input'),number=document.createElement('input');
  const row={joint,slider,number};div.className='joint-row';label.textContent=name;label.htmlFor='joint-'+name;
  Object.assign(slider,{type:'range',id:'joint-'+name,min:joint.lower,max:joint.upper,step:'any'});
  number.type='number';number.setAttribute('aria-label',name);
  slider.addEventListener('input',()=>set(row,Number(slider.value)));
  slider.addEventListener('keydown',e=>{const d={ArrowLeft:-1,ArrowDown:-1,ArrowRight:1,ArrowUp:1}[e.key];if(d){e.preventDefault();set(row,joint.value+d*UNITS[unit].step/UNITS[unit].scale)}});
  number.addEventListener('change',()=>Number.isFinite(number.valueAsNumber)?set(row,number.valueAsNumber/UNITS[unit].scale):show(row));
  div.append(label,slider,number);list.append(div);rows.push(row);
 }
 function choose(next){
  unit=next;const u=UNITS[unit];
  for(const b of panel.querySelectorAll('[data-unit]'))b.setAttribute('aria-pressed',String(b.dataset.unit===unit));
  for(const row of rows){row.number.step=u.step;row.number.title=(row.joint.lower*u.scale).toFixed(u.digits)+' … '+(row.joint.upper*u.scale).toFixed(u.digits)+' '+unit;show(row)}
 }
 for(const b of panel.querySelectorAll('[data-unit]'))b.addEventListener('click',()=>choose(b.dataset.unit));
 panel.querySelector('[data-reset]').addEventListener('click',()=>rows.forEach(row=>set(row,0)));
 choose('deg');panel.hidden=false;
}

async function start(){
 const renderer=new THREE.WebGLRenderer({canvas,antialias:true,alpha:true});
 renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.shadowMap.enabled=true;
 const scene=new THREE.Scene(),camera=new THREE.PerspectiveCamera(38,1,.01,10);
 camera.up.set(0,0,1);camera.position.set(.8,-.72,.52);
 scene.add(new THREE.HemisphereLight(0xdfe9ff,0x27324a,1.6));
 const sun=new THREE.DirectionalLight(0xffffff,2.4);sun.position.set(.5,-.6,1.2);sun.castShadow=true;sun.shadow.mapSize.set(2048,2048);sun.shadow.bias=-.0005;sun.shadow.normalBias=.002;
 Object.assign(sun.shadow.camera,{left:-.6,right:.6,top:.6,bottom:-.6,near:.1,far:3});scene.add(sun);
 const grid=new THREE.GridHelper(1.6,32,0x55688a,0x2a3a55);grid.rotation.x=Math.PI/2;scene.add(grid);
 const floor=new THREE.Mesh(new THREE.PlaneGeometry(1.6,1.6),new THREE.ShadowMaterial({opacity:.35}));floor.position.z=-.0005;floor.receiveShadow=true;scene.add(floor);
 const controls=new OrbitControls(camera,canvas);controls.target.set(.18,0,.12);controls.minDistance=.25;controls.maxDistance=2.5;controls.maxPolarAngle=Math.PI*.55;
 let queued=false;
 function draw(){  // only when something changed, so an open Home page costs nothing
  if(queued)return;queued=true;
  requestAnimationFrame(()=>{queued=false;if(canvas.clientWidth)renderer.render(scene,camera)});
 }
 function resize(){
  const w=canvas.clientWidth,h=canvas.clientHeight;if(!w||!h)return;
  renderer.setSize(w,h,false);camera.aspect=w/h;
  const side=getComputedStyle(root.querySelector('.joint-panel')).position==='absolute'&&w<1100?w/8:0;
  camera.setViewOffset(w,h,-side,0,w,h);  // centre the robot in the space right of the joint panel
  camera.updateProjectionMatrix();draw();
 }
 controls.addEventListener('change',draw);controls.update();
 const {object,joints}=await loadRobot();
 scene.add(object);buildPanel(joints,draw);status.hidden=true;
 new ResizeObserver(resize).observe(canvas);resize();
}
start().catch(e=>{status.hidden=false;status.textContent='Không tải được mô hình 3D: '+e.message});
