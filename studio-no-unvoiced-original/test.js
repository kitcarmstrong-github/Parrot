'use strict';
// Run from any directory with Node.js. No npm packages required.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {convert,TRACHEA,polynomial}=require('./model.js');
const read=name=>fs.readFileSync(path.join(__dirname,name));
const wav=read('../8.wav');
// The packaged app should work when opened directly, without a local web server.
const page=read('index.html').toString().replaceAll('\r\n','\n');
for(const file of ['style.css','model.js','studio.js']) {
  assert(page.includes(read(file).toString().replaceAll('\r\n','\n')),file+' missing or outdated. Run build.py.');
}
assert(page.includes(wav.toString('base64')),'Missing embedded sample. Run build.py.');
assert.equal(wav.readUInt16LE(22),1);
assert.equal(wav.readUInt32LE(24),16000);
assert.equal(wav.readUInt16LE(34),16);
const data=wav.indexOf('data')+8;
const sample=Float32Array.from({length:wav.readUInt32LE(data-4)/2},(_,i)=>wav.readInt16LE(data+2*i)/32768);
const rows=read('reference.csv').toString().trim().split(/\r?\n/).slice(1).map(s=>s.split(',').map(Number));
function median(v) {
  v.sort((a,b)=>a-b);
  return .5*(v[(v.length-1)>>1]+v[v.length>>1]);
}
function check(x,label) {
  const result=convert(x);
  const {audio,excitation,voiced,state,radii,ms}=result;
  assert.equal(x.length,audio.length);
  assert.equal(audio.length,excitation.length);
  assert(excitation instanceof Float32Array,'excitation must be playable by Web Audio');
  assert.equal(radii.length,Math.ceil(x.length/160));
  assert.equal(state.length,voiced.length);
  assert(state.every(v=>v===0 || v===1 || v===2));
  assert(audio.every(v=>Number.isFinite(v) && Math.abs(v)<.91));
  assert(excitation.every(Number.isFinite));
  assert(audio.some(v=>Math.abs(v)>.89));
  assert(audio.some((v,i)=>Math.abs(v-x[i])>.2));
  for(const row of radii) {
    assert.equal(row.length,5);
    row.forEach((v,i)=>{
      const area=Math.PI*v*v*100;
      assert(area>=(i ? 4.5 : 4)-1e-8 && area<=(i ? 720 : 32)+1e-8);
    });
  }
  console.log(label,Math.round(ms)+' ms',voiced.reduce((a,b)=>a+b,0),'voiced frames');
  return result;
}
// Independent, full-order step-up and a dense scan of the Python reference grid.
function verifyPeaks(row) {
  const area=[...Array(18).fill(TRACHEA),...row].map(r=>r*r*Math.PI*100);
  let a=[1];
  for(let j=0;j<23;j++) {
    const k=j===22 ? .9 : (area[j+1]-area[j])/(area[j+1]+area[j]);
    const old=[...a,0];
    a=old.map((v,i)=>v+k*old[j+1-i]);
  }
  const sparse=polynomial(area.slice(18),new Float64Array(24));
  a.forEach((v,i)=>assert(Math.abs(v-sparse[i])<1e-9));
  const f=Array.from({length:600},(_,i)=>100+5900*i/599);
  const p=f.map(hz=>{
    let r=0,s=0;
    a.forEach((v,j)=>{const w=2*Math.PI*j*hz/32000;r+=v*Math.cos(w);s+=v*Math.sin(w);});
    return r*r+s*s;
  });
  return f.filter((_,i)=>p[i]<p[i-1] && p[i]<p[i+1]).slice(0,3);
}
const demo=check(sample,'Reference speech');
for(const state of [0,1,2]) assert(demo.state.includes(state),'sample should exercise silent, unvoiced and voiced states');
assert.equal(rows.length,demo.voiced.length);
const errors=[[],[],[]];
rows.forEach((row,i)=>{
  assert.equal(row[0],demo.voiced[i]);
  if(!row[0]) return;
  const f=verifyPeaks(demo.radii[i]);
  assert.equal(f.length,3);
  f.forEach((hz,j)=>{
    if(Number.isFinite(row[1+j])) {
      assert(Math.abs(demo.targets[i][j]-row[1+j])<.0001);
      errors[j].push(Math.abs(hz-row[1+j]));
    }
    assert(Math.abs(hz-demo.tracks[i][j])<5);
  });
});
const med=errors.map(median);
console.log('Median absolute errors on the reference grid (Hz)',med);
assert(med[1]<20 && med[2]<90);
assert.throws(()=>convert(new Float32Array(120)),/longer/);
assert.throws(()=>convert(new Float32Array(16000)),/No sound/);
assert.throws(()=>convert(new Float32Array(480001)),/30 seconds/);
assert.throws(()=>convert(new Float32Array(16000).fill(.03)),/No voiced/);
// Pulse trains through three independent damped resonators, without the sample.
for(const pitch of [92,155,238,306]) {
  const x=Float32Array.from({length:24000},(_,i)=>i%Math.round(16000/pitch)===0 ? 1 : 0);
  for(const hz of [540,1640,2790]) {
    const r=.985,k=2*r*Math.cos(2*Math.PI*hz/16000);
    for(let i=1;i<x.length;i++) x[i]+=k*x[i-1]-r*r*(x[i-2]||0);
  }
  check(x,pitch+' Hz synthetic vowel');
}
check(Float32Array.from({length:480000},(_,i)=>sample[i%sample.length]),'30-second clip');
if(process.argv.includes('--save-example')) {
  const dest=path.join(__dirname,'parrot-studio-example.wav');
  const out=Buffer.from(wav);
  demo.audio.forEach((v,i)=>out.writeInt16LE(Math.round(32767*v),data+2*i));
  fs.writeFileSync(dest,out);
  console.log('Saved',dest);
}
