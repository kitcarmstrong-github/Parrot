'use strict';
const $=id=>document.getElementById(id), SR=16000, maxTime=30;
const chart=$('chart'), scrub=$('scrub'), record=$('record');
const ctx=chart.getContext('2d'), wave=$('signal').getContext('2d');
const clamp=(v,min,max)=>Math.min(Math.max(v,min),max);
const icon=(e,name)=>e.querySelector('use').setAttribute('href','#'+name);
const labelTime=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
const urlFor=(text,type='text/javascript')=>URL.createObjectURL(new Blob([text],{type}));
const decoder=new OfflineAudioContext(1,1,SR);
let ac, clip, source, startAt, raf, offset=0, mode='bird', busy='', capture, worker, errorTimer;
function warn(msg) {
  clearTimeout(errorTimer);
  $('warning').textContent=msg;
  $('warning').hidden=false;
  errorTimer=setTimeout(()=>$('warning').hidden=true,6500);
}
function readyAudio() {
  if(!ac || ac.state==='closed') ac=new AudioContext({latencyHint:'interactive'});
  if(ac.state==='suspended') return ac.resume();
  return Promise.resolve();
}
function controls(state='') {
  busy=state;
  record.disabled=!!state && state!=='recording';
  $('sample').disabled=$('openFile').disabled=!!state;
  for(const id of ['human','bird','excitation','playPause','scrub','save']) $(id).disabled=!clip || !!state;
  const live=state==='recording', exporting=state==='exporting';
  record.classList.toggle('on',live);
  $('meter').hidden=!live;
  icon(record,live ? 'stop':'mic');
  record.querySelector('span').textContent=live ? 'Stop & play' : 'Record a phrase';
  $('prompt').textContent=({recording:'Listening…',access:'Microphone',working:'Fitting the voice…',exporting:'Saving video…'})[state] || 'Say something';
  $('hint').textContent=({recording:'0:00 / 0:30',access:'Allow microphone access to record.',working:'Analyzing the speech and tube shape.',exporting:'Keep this tab in view.'})[state] || 'Hear it back as a grey parrot.';
  if(exporting) record.querySelector('span').textContent='Exporting…';
}

// One audio clock drives both the on-screen animation and the saved video.
const ink='#173c34', muted='#58736b', teal='#167c64', coral='#d7623e', blue='#4964bb';
const rgba=['#b4e1d0','#ffbe99','#bfcdf8'];
function line(x,y,x2,y2,color,width=1,dashes=[]) {
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dashes);
  ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.stroke();ctx.setLineDash([]);
}
function text(value,x,y,size=14,color=muted,weight=500,align='left') {
  ctx.font=weight+' '+size+'px "Segoe UI",Arial,sans-serif';
  ctx.fillStyle=color;ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillText(value,x,y);
}
function circle(x,y,r,c) {
  ctx.fillStyle=c;ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fill();
}
// Cache the static axes and all frequency tracks. Each tick needs only the tube and cursor.
const plot=document.createElement('canvas');
plot.width=chart.width;plot.height=chart.height;
const X=66, endX=724, bottom=394, topY=268;
const fy=f=>bottom-f*(bottom-topY)/4500;
const fx=t=>X+(endX-X)*t/clip.duration;
function basePlot() {
  ctx.setTransform(2,0,0,2,0,0);
  ctx.fillStyle='#fff';ctx.fillRect(0,0,760,440);
  text('Grey parrot vocal tract',30,32,21,ink,650);
  text('23 sections   ·   12.6 cm',726,32,15,muted,500,'right');
  const w=660/23, x=50, y=131;
  // Dashed upper and lower bounds and physical region labels.
  ctx.fillStyle='#f3f8f5';ctx.fillRect(x,76,w*18,110);
  ctx.fillStyle='#fff4ee';ctx.fillRect(x+18*w,76,w,110);
  ctx.fillStyle='#f3f6fe';ctx.fillRect(x+19*w,76,4*w,110);
  for (const [a,b,r] of [[0,18,.1864],[18,19,.3192],[19,23,1.514]]) {
    for(const sign of [-1,1]) line(x+a*w,y+sign*35*r,x+b*w,y+sign*35*r,'#809087',1,[3,3]);
  }
  text('Trachea',x+9*w,64,15,teal,600,'center');
  text('Larynx',x+18.5*w-14,64,15,coral,600,'right');
  line(x+18.5*w-10,64,x+18.5*w,64,coral);
  line(x+18.5*w,64,x+18.5*w,87,coral);
  text('Mouth',x+21*w,64,15,blue,600,'center');
  text('Syrinx',x,199,14,muted);
  text('Beak',x+660,199,14,muted,500,'right');
  line(30,220,730,220,'#e2e9e4');
  text('Formant tracks',30,244,19,ink,650);
  for(const [j,c] of [teal,coral,blue].entries()) {
    line(252+j*66,244,272+j*66,244,c,3);
    text('F'+(j+1),279+j*66,244,15,ink,600);
  }
  for(let j=0;j<4;j++) circle(483+j*6,244,1.85,'#7a8b86');
  text('Original F2 & F3',510,244,14);
  text('Hz',725,244,14,muted,500,'right');
  for(let f=0;f<=4000;f+=1000) {
    const y=fy(f);
    line(X,y,endX,y,'#e1eae4');text(f,56,y,13,muted,500,'right');
  }
  if(clip) {
    const step=[.1,.2,.5,1,2,5,10].find(x=>clip.duration/x<=7);
    for(let i=0;i*step<clip.duration+.00001;i++)
      text((Number((i*step).toFixed(1)))+'s',fx(i*step),414,13,muted,500,'center');
    ctx.save();
    ctx.beginPath();ctx.rect(X,topY,endX-X,bottom-topY);ctx.clip();
    for(const [k,c] of [teal,coral,blue].entries()) {
      for(let i=0;i<clip.tracks.length;i++) {
        const f=clip.tracks[i][k], t=.02+i*.01;
        if(!Number.isFinite(f)) continue;
        const x=fx(t), prev=clip.tracks[i-1]?.[k];
        if(k && clip.targets[i][k]>0) circle(x,fy(clip.targets[i][k]),1.65,'#84968f');
        if(prev>0) line(fx(t-.01),fy(prev),x,fy(f),c,2);
        else circle(x,fy(f),1.5,c);
      }
    }
    ctx.restore();
  }
  plot.getContext('2d').drawImage(chart,0,0);
}
function draw(t) {
  ctx.drawImage(plot,0,0,760,440);
  if(!clip) return;
  const p=clamp((t-.02)*100,0,clip.radii.length-1), k=Math.floor(p);
  const r=clip.radii[k].map((v,j)=>v*(clip.radii[Math.min(k+1,clip.radii.length-1)][j]/v)**(p-k));
  const w=660/23, y=131;
  for(let j=0;j<23;j++) {
    const x=50+j*w, h=35*(j<18 ? .18097104 : r[j-18]);
    const region=j<18 ? 0 : j===18 ? 1 : 2;
    ctx.fillStyle=rgba[region];ctx.fillRect(x,y-h,w,2*h);
    ctx.strokeStyle=[teal,coral,blue][region];ctx.lineWidth=1.3;
    ctx.strokeRect(x,y-h,w,2*h);
  }
  const area=r.map(v=>Math.round(Math.PI*v*v*100));
  const lo=Math.min(...area.slice(1)),hi=Math.max(...area.slice(1));
  const range=lo===hi ? lo : lo+'–'+hi;
  text('Larynx  '+area[0]+' mm²     ·     Mouth  '+range+' mm²',380,199,14,muted,500,'center');
  const x=fx(t);
  line(x,topY,x,bottom,ink,1.6);
  circle(x,topY,3.3,ink);
  const i=Math.round(p);
  for(const [j,c] of [teal,coral,blue].entries()) {
    const f=clip.tracks[i][j];
    if(f>0 && f<=4500) {circle(x,fy(f),4.5,'white');circle(x,fy(f),3.1,c);}
  }
}
let bars=[];
function buildWave() {
  const w=wave.canvas.clientWidth,h=wave.canvas.clientHeight;
  wave.canvas.width=w*2;wave.canvas.height=h*2;
  wave.setTransform(2,0,0,2,0,0);
  bars=[];
  if(!clip) return;
  const a=clip[mode], count=Math.max(1,Math.floor(w/4));
  for(let i=0;i<count;i++) {
    let peak=0;
    for(let j=Math.floor(i*a.length/count);j<(i+1)*a.length/count;j++) peak=Math.max(peak,Math.abs(a[j]));
    bars.push(Math.max(3,(h-5)*Math.pow(peak,.55)));
  }
}
function paint(t) {
  if(!clip) return;
  draw(t);
  const w=wave.canvas.width/2,h=wave.canvas.height/2;
  const ratio=t/clip.duration;
  wave.clearRect(0,0,w,h);
  bars.forEach((size,i)=>{
    wave.fillStyle=i/bars.length<=ratio ? '#147c5e':'#98b9ad';
    wave.fillRect(i*w/bars.length,(h-size)/2,2.5,size);
  });
  wave.fillStyle=ink;wave.fillRect(clamp(ratio*w,0,w-2),0,2,h);
  scrub.value=ratio;
  $('elapsed').textContent=labelTime(t);
}
new ResizeObserver(()=>{buildWave();paint(current());}).observe(wave.canvas);
function current() {
  return source ? clamp(ac.currentTime-startAt,0,clip.duration) : offset;
}
function playing(v) {
  document.body.classList.toggle('sounding',v);
  icon($('playPause'),v ? 'pause':'play');
  $('playPause').setAttribute('aria-label',v ? 'Pause' : 'Play');
}
function pause() {
  if(source) {
    offset=current();source.onended=null;source.stop();source.disconnect();source=null;
  }
  cancelAnimationFrame(raf);
  playing(false);
}
function tick() {paint(current());if(source) raf=requestAnimationFrame(tick);}
function bufferFor(samples) {
  const buffer=ac.createBuffer(1,samples.length,SR);
  buffer.copyToChannel(samples,0);return buffer;
}
function play() {
  if(!clip || busy) return;
  pause();
  if(offset>=clip.duration-.002) offset=0;
  const src=ac.createBufferSource();
  src.buffer=bufferFor(clip[mode]);
  src.connect(ac.destination);
  source=src;
  startAt=ac.currentTime-offset;
  src.onended=()=>{
    if(source!==src) return;
    source=null;src.disconnect();playing(false);cancelAnimationFrame(raf);
    offset=clip.duration;paint(offset);
  };
  src.start(0,offset);playing(true);tick();
}
$('playPause').onclick=async()=>{
  if(source) pause();
  else {await readyAudio();play();}
};
function choose(which) {
  const resume=!!source;
  pause(); mode=which;
  if(clip && offset>=clip.duration-.002) offset=0;
  for(const id of ['bird','human','excitation']) $(id).setAttribute('aria-pressed',String(id===mode));
  buildWave();paint(offset);
  if(resume) play();
}
$('human').onclick=()=>choose('human');
$('bird').onclick=()=>choose('bird');
$('excitation').onclick=()=>choose('excitation');
scrub.oninput=()=>{
  const resume=!!source;
  pause();offset=Number(scrub.value)*clip.duration;paint(offset);
  if(resume && offset<clip.duration) play();
};
function convert(samples,name,autoplay=true,start=performance.now()) {
  pause();controls('working');
  if(!worker) {
    const url=urlFor($('engine').textContent);
    worker=new Worker(url);
    URL.revokeObjectURL(url);
  }
  worker.onerror=()=>{
    worker.terminate();worker=null;controls();warn('The model could not start. Try opening this file in Edge or Chrome.');
  };
  worker.onmessage=({data})=>{
    if(data.error) {controls();warn(data.error);return;}
    clip={...data,human:samples,bird:data.audio,duration:samples.length/SR};
    offset=0;
    $('name').textContent=name;$('name').title=name;
    $('duration').textContent=labelTime(clip.duration);
    basePlot();choose('bird');controls();
    $('meta').textContent=clip.duration.toFixed(2)+' s  ·  Ready in '+Math.round(performance.now()-start)+' ms';
    if(autoplay && ac?.state==='running') play();
  };
  worker.postMessage(samples);
}
async function fromAudio(bytes,name,autoplay) {
  pause();controls('working');
  try {
    const decoded=await decoder.decodeAudioData(bytes);
    if(decoded.duration>maxTime+.001) throw Error('length');
    const samples=new Float32Array(decoded.length);
    for(let c=0;c<decoded.numberOfChannels;c++) {
      const data=decoded.getChannelData(c);
      for(let i=0;i<data.length;i++) samples[i]+=data[i]/decoded.numberOfChannels;
    }
    convert(samples,name,autoplay);
  } catch(e) {
    controls();warn(e.message==='length' ? 'Choose a clip of 30 seconds or less.' : 'Could not read this clip. Try a WAV or MP3 file.');
  }
}
function sample(autoplay) {
  const data=Uint8Array.from(atob($('demo').textContent),ch=>ch.charCodeAt(0));
  return fromAudio(data.buffer,'Sample phrase',autoplay);
}
$('sample').onclick=async()=>{await readyAudio();sample(true);};
$('openFile').onclick=()=>$('file').click();
$('file').onchange=async()=>{
  const file=$('file').files[0];$('file').value='';
  if(!file) return;
  if(file.size>32*1024*1024) return warn('Choose a smaller audio file of 30 seconds or less.');
  pause();controls('working');
  try {
    await readyAudio();
    await fromAudio(await file.arrayBuffer(),file.name,true);
  } catch {controls();warn('Could not open the audio file.');}
};

// Record PCM with the output disconnected from the microphone signal.
// The fallback supports browsers that disable worklet modules on file URLs.
const worklet = 'class Mic extends AudioWorkletProcessor {'+
  ' process(inputs){const a=inputs[0][0];if(a)this.port.postMessage(a);return true;}'+
  '}registerProcessor("pcm-in",Mic);';
let installed=false;
async function micNode() {
  if(ac.audioWorklet) {
    try {
      if(!installed) {
        const url=urlFor(worklet);
        try {await ac.audioWorklet.addModule(url);installed=true;}
        finally {URL.revokeObjectURL(url);}
      }
      const node=new AudioWorkletNode(ac,'pcm-in',{channelCount:1,channelCountMode:'explicit'});
      node.port.onmessage=e=>receive(node,e.data);
      return node;
    } catch { /* Use PCM callbacks below. */ }
  }
  const node=ac.createScriptProcessor(1024,1,1);
  node.onaudioprocess=e=>receive(node,e.inputBuffer.getChannelData(0));
  return node;
}
function receive(node,data) {
  if(!capture || capture.node!==node) return;
  const room=capture.raw.length-capture.pos;
  capture.raw.set(data.subarray(0,room),capture.pos);
  capture.pos+=Math.min(room,data.length);
  let v=0;
  for(const x of data) v=Math.max(v,Math.abs(x));
  capture.level=Math.max(v,capture.level*.94);
  if(capture.pos===capture.raw.length) finishMic();
}
function release(m) {
  clearInterval(m.timer);clearTimeout(m.limit);
  if(m.node?.port) m.node.port.close();
  if(m.node && 'onaudioprocess' in m.node) m.node.onaudioprocess=null;
  m.node?.disconnect();m.input?.disconnect();
  m.stream?.getTracks().forEach(t=>t.stop());
}
async function startMic() {
  if(!navigator.mediaDevices?.getUserMedia) return warn('Microphone unavailable here. Use Edge or Chrome, or open an audio file.');
  pause();controls('access');
  const m={pos:0,level:0};
  try {
    const audioReady=readyAudio();
    m.stream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true},video:false});
    await audioReady;
    m.input=ac.createMediaStreamSource(m.stream);
    m.node=await micNode();
    m.raw=new Float32Array(ac.sampleRate*maxTime);
    capture=m;
    m.stream.getAudioTracks()[0].onended=()=>{if(capture===m) finishMic();};
    m.input.connect(m.node);m.node.connect(ac.destination);
    controls('recording');
    m.timer=setInterval(()=>{
      $('hint').textContent=labelTime(m.pos/ac.sampleRate)+' / 0:30';
      $('meter').firstElementChild.style.width=Math.min(100,160*Math.sqrt(m.level))+'%';
    },70);
    m.limit=setTimeout(()=>{if(capture===m) finishMic();},maxTime*1000+250);
  } catch(e) {
    release(m);capture=null;controls();
    warn(e.name==='NotAllowedError' ? 'Microphone access is off. Allow it in your browser or open an audio file.' :
      'Could not start the microphone. Check your input device or open a recording.');
  }
}
async function finishMic() {
  if(!capture) return;
  const start=performance.now();
  const m=capture;capture=null;release(m);controls('working');
  if(m.pos<.2*ac.sampleRate) {controls();warn('Try recording a few words before pressing Stop.');return;}
  try {
    const offline=new OfflineAudioContext(1,Math.round(m.pos*SR/ac.sampleRate),SR);
    const src=offline.createBufferSource();
    src.buffer=offline.createBuffer(1,m.pos,ac.sampleRate);
    src.buffer.copyToChannel(m.raw.subarray(0,m.pos),0);
    src.connect(offline.destination);src.start();
    const resampled=await offline.startRendering();
    convert(resampled.getChannelData(0).slice(),'Your recording',true,start);
  } catch {controls();warn('Recording could not be processed. Try opening a WAV file.');}
}
record.onclick=()=>capture ? finishMic() : startMic();
window.addEventListener('pagehide',()=>{if(capture){release(capture);capture=null;controls();}pause();});

function download(blob,ext) {
  const url=URL.createObjectURL(blob);
  const a=document.createElement('a');
  a.href=url;a.download='grey-parrot.'+ext;
  document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(url),60000);
}
function wav(samples) {
  const b=new ArrayBuffer(44+samples.length*2), view=new DataView(b);
  const tag=(i,s)=>{for(let j=0;j<s.length;j++) view.setUint8(i+j,s.charCodeAt(j));};
  const u32=(i,v)=>view.setUint32(i,v,true), u16=(i,v)=>view.setUint16(i,v,true);
  tag(0,'RIFF');u32(4,b.byteLength-8);tag(8,'WAVEfmt ');u32(16,16);
  u16(20,1);u16(22,1);u32(24,SR);u32(28,SR*2);u16(32,2);u16(34,16);
  tag(36,'data');u32(40,samples.length*2);
  samples.forEach((v,i)=>view.setInt16(44+i*2,Math.round(clamp(v,-1,1)*32767),true));
  return new Blob([b],{type:'audio/wav'});
}
$('audioOut').onclick=()=>{download(wav(clip.bird),'wav');$('exports').close();};
$('csvOut').onclick=()=>{
  const header=['frame_index','time_seconds',...Array.from({length:23},(_,i)=>'tube_'+(i+1)+'_radius_cm')].join(',');
  const lines=clip.radii.map((r,i)=>[i,(.02+i*.01).toFixed(6),...Array(18).fill('0.180971'),...r.map(x=>x.toFixed(6))].join(','));
  download(new Blob([[header,...lines].join('\r\n')+'\r\n'],{type:'text/csv'}),'csv');
  $('exports').close();
};
const formats=['video/mp4;codecs=avc1.42E01F,mp4a.40.2','video/mp4;codecs=avc1,mp4a.40.2','video/webm;codecs=vp8,opus','video/webm'];
const mime=window.MediaRecorder && chart.captureStream && formats.find(f=>MediaRecorder.isTypeSupported(f));
const ext=mime?.includes('mp4') ? 'mp4' : 'webm';
$('videoOut').disabled=!mime;
$('videoOut').querySelector('span').textContent=mime ? ext.toUpperCase() : 'Unavailable';
$('exportNote').textContent=mime ? 'The animation takes one playback to save. Keep this tab visible during export.' : 'This browser does not support recording the animation.';
$('save').onclick=()=>{pause();$('exports').showModal();};
$('about').onclick=()=>$('help').showModal();
for(const b of document.querySelectorAll('.x')) b.onclick=()=>b.closest('dialog').close();
$('videoOut').onclick=async()=>{
  $('exports').close();pause();controls('exporting');
  let stream,src,rec,frame;
  const chunks=[];
  try {
    await readyAudio();
    stream=chart.captureStream(30);
    const bus=ac.createMediaStreamDestination();
    stream.addTrack(bus.stream.getAudioTracks()[0]);
    // Keep the encoder's start/stop latency outside the recorded speech.
    const lead=.10, tail=.20;
    const padded=new Float32Array(clip.bird.length+Math.round((lead+tail)*SR));
    padded.set(clip.bird,Math.round(lead*SR));
    src=ac.createBufferSource();src.buffer=bufferFor(padded);src.connect(bus);
    rec=new MediaRecorder(stream,{mimeType:mime,videoBitsPerSecond:3500000});
    rec.ondataavailable=e=>{if(e.data.size) chunks.push(e.data);};
    draw(0);
    await new Promise((resolve,reject)=>{
      rec.onstop=resolve;rec.onerror=reject;
      rec.start();
      const start=ac.currentTime+lead;
      function render() {
        const t=clamp(ac.currentTime-start,0,clip.duration);
        draw(t);
        $('hint').textContent=Math.round(t/clip.duration*100)+'%  ·  Keep this tab in view';
        frame=requestAnimationFrame(render);
      }
      src.onended=()=>{if(rec.state==='recording') rec.stop();};
      src.start();render();
    });
    if(!chunks.length) throw Error('Empty video');
    download(new Blob(chunks,{type:mime}),ext);
  } catch {warn('Video export failed. Try Edge or Chrome, or export the WAV.');}
  finally {
    cancelAnimationFrame(frame);
    if(rec?.state==='recording') rec.stop();
    if(src) {src.onended=null;src.disconnect();}
    stream?.getTracks().forEach(t=>t.stop());
    controls();paint(offset);
  }
};
basePlot();draw(0);sample(false);
