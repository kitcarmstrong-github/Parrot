'use strict';
// Offline worker for Parrot Studio. The input is mono 16 kHz PCM.
// Geometry and target weights from parrot_multitube.py. See studio/README.md.
const SR = 16000, FRAME = 640, HOP = 160, ORDER = 18;
const SILENT=0, UNVOICED=1, VOICED=2;
const TRACHEA = 0.18097104020215402, BEAK = .90;
const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));
const vec = n => new Float64Array(n);
const series = (n, f) => Array.from({length:n}, (_,i) => f(i));
const hamming = Float64Array.from(series(FRAME, i => .54 - .46*Math.cos(2*Math.PI*i/(FRAME-1))));
function median(values) {
  values.sort((a,b)=>a-b);
  const j = values.length >> 1;
  return values.length % 2 ? values[j] : .5 * (values[j-1]+values[j]);
}
function smooth5(x) {
  return x.map((_,i) => median(series(5,j => x[i+j-2] ?? 0)));
}

// Autocorrelation LPC with pre-emphasis and diagonal loading as in lpc_analysis.py.
function levinson(frame) {
  const r = vec(ORDER+1), a = vec(ORDER+1), old = vec(ORDER+1);
  for (let lag=0;lag<=ORDER;lag++) {
    let dot=0;
    for (let j=lag;j<FRAME;j++) dot+=frame[j]*frame[j-lag];
    r[lag]=dot/FRAME;
  }
  a[0]=1;
  r[0]*=1+1e-8;
  let err=r[0];
  for(let m=1;m<=ORDER && err>Number.EPSILON*r[0];m++) {
    let v=r[m];
    for(let j=1;j<m;j++) v+=a[j]*r[m-j];
    const k=clamp(-v/err,-.9999,.9999);
    old.set(a);
    for(let j=1;j<m;j++) a[j]=old[j]+k*old[m-j];
    a[m]=k;
    err*=1-k*k;
  }
  return a;
}

// Simultaneous Aberth iteration for the complex roots of the LPC polynomial.
// Only converged positive-frequency poles with bandwidth <400 Hz are targets.
function formants(a) {
  const n=a.length-1, re=vec(n), im=vec(n), done=new Uint8Array(n);
  for(let j=0;j<n;j++) {
    const theta=2*Math.PI*(j+.37)/n;
    re[j]=.97*Math.cos(theta);
    im[j]=.97*Math.sin(theta);
  }
  for(let it=0;it<38;it++) {
    let unsettled=0;
    for(let j=0;j<n;j++) {
      if(done[j]) continue;
      const x=re[j], y=im[j];
      let p=1,q=0,dp=0,dq=0;
      for(let i=1;i<=n;i++) {
        const d=dp*x-dq*y+p, v=p*x-q*y+a[i];
        dq=dp*y+dq*x+q; dp=d;
        q=p*y+q*x; p=v;
      }
      let u=0,v=0;
      for(let k=0;k<n;k++) if(k!==j) {
        const dx=x-re[k], dy=y-im[k], den=dx*dx+dy*dy+1e-30;
        u+=dx/den; v-=dy/den;
      }
      dp-=p*u-q*v; dq-=p*v+q*u;
      const den=dp*dp+dq*dq+1e-40;
      const dx=(p*dp+q*dq)/den, dy=(q*dp-p*dq)/den;
      re[j]-=dx; im[j]-=dy;
      if(dx*dx+dy*dy < 1e-20) done[j]=1;
      else unsettled++;
    }
    if(!unsettled) break;
  }
  const hz=[];
  for(let j=0;j<n;j++) if(done[j] && im[j]>0) {
    const f=Math.atan2(im[j],re[j])*SR/(2*Math.PI);
    const bw=-Math.log(Math.hypot(re[j],im[j]))*SR/Math.PI;
    if(f>200 && bw<400 && bw>=0) hz.push(f);
  }
  hz.sort((a,b)=>a-b);
  return [0,1,2].map(j=>hz[j]>=[200,700,1700][j] && hz[j]<=[1100,3200,4200][j] ? hz[j] : NaN);
}

function analyze(x) {
  const count=Math.ceil(x.length/HOP), frame=vec(FRAME);
  const f0=vec(count).fill(NaN), power=vec(count), voiced=new Uint8Array(count), state=new Uint8Array(count);
  const targets=series(count,()=>[NaN,NaN,NaN]);
  let peak=0;
  for(let i=0;i<count;i++) {
    for(let j=i*HOP;j<Math.min(x.length,i*HOP+FRAME);j++) power[i]+=x[j]*x[j];
    peak=Math.max(peak,power[i]);
  }
  for(let i=0;i<count;i++) {
    const s=i*HOP, len=Math.min(FRAME,x.length-s);
    if(power[i]<1e-12) continue;
    frame.fill(0);
    let mean=0;
    for(let j=0;j<len;j++) {
      const k=s+j;
      frame[j]=(x[k]-.97*(k ? x[k-1] : 0))*hamming[j];
      mean+=x[k];
    }
    targets[i]=formants(levinson(frame));
    if(power[i]<=Math.max(1e-12,.003*peak)) continue;
    state[i]=UNVOICED;
    if(len<FRAME) continue;
    mean/=len;
    let sum=0, best=0, lag=0;
    for(let j=0;j<len;j++) {
      frame[j]=x[s+j]-mean;
      sum+=frame[j]*frame[j];
    }
    for(let k=40;k<228;k++) {
      let r=0;
      for(let j=k;j<len;j++) r+=frame[j]*frame[j-k];
      if(r>best) {best=r; lag=k;}
    }
    if(best>.25*sum && sum>1e-10) {
      f0[i]=SR/lag;
      if(Number.isFinite(targets[i][1])) {voiced[i]=1;state[i]=VOICED;}
    }
  }
  for(let j=0;j<3;j++) {
    const valid=targets.filter(t=>Number.isFinite(t[j]));
    if(valid.length>5) smooth5(valid.map(t=>t[j])).forEach((v,i)=>valid[i][j]=v);
  }
  return {targets,f0,voiced,state};
}

// Five variable log-areas: larynx and four pharynx/mouth sections.
// The 18 identical trachea sections give zero reflection at junctions 1..17.
const minArea=[4,4.5,4.5,4.5,4.5], span=minArea.map((m,i)=>Math.log((i ? 720 : 32)/m));
function areas(u) {
  return u.map((v,i)=>minArea[i]*Math.exp(span[i]*v));
}
function polynomial(area,a) {
  a.fill(0); a[0]=1;
  let prev=Math.PI*100*TRACHEA*TRACHEA;
  for(let m=18;m<=23;m++) {
    const next=area[m-18];
    const k=m===23 ? BEAK : (next-prev)/(next+prev);
    for(let j=1;j<=m-18;j++) {
      const left=a[j], right=a[m-j];
      a[j]=left+k*right; a[m-j]=right+k*left;
    }
    a[m]=k; prev=next;
  }
  return a;
}

// Evaluate the sparse denominator on the same 600-bin grid as the reference.
// Do not skip bins here. Two nearby peaks can look like a single resonance.
const df=5900/599, freqs=series(600,i=>100+i*df);
const basis=freqs.map(f=>{
  const t=vec(48);
  for(let j=0;j<24;j++) {
    t[j]=Math.cos(2*Math.PI*j*f/32000);
    t[24+j]=Math.sin(2*Math.PI*j*f/32000);
  }
  return t;
});
const coeff=vec(24);
function powerAt(i) {
  const t=basis[i];
  let x=1,y=0;
  for(let j=1;j<=5;j++) {x+=t[j]*coeff[j]; y+=t[24+j]*coeff[j];}
  for(let j=18;j<=23;j++) {x+=t[j]*coeff[j]; y+=t[24+j]*coeff[j];}
  return x*x+y*y;
}
function peaks(u) {
  polynomial(areas(u),coeff);
  const ans=[NaN,NaN,NaN];
  let n=0, left=powerAt(0), mid=powerAt(1);
  for(let i=2;i<600;i++) {
    const right=powerAt(i);
    if(mid<left && mid<right) {
      // Parabolic interpolation avoids forcing adjacent vowels onto 10 Hz steps.
      const d=(left-right)/(2*(left+right-2*mid));
      ans[n++]=freqs[i-1]+df*clamp(d,-.5,.5);
      if(n===3) break;
    }
    left=mid; mid=right;
  }
  return ans;
}
const grid=series(1024,i=>{
  const u=series(5,j=>((i>>(2*j))&3)/3);
  return {u,pk:peaks(u)};
});
function cost(u,pk,t,prev) {
  let c=0;
  for(let j=0;j<5;j++) c+=.05*(u[j]-prev[j])**2;
  for(let j=1;j<3;j++) if(t[j]>0) c+=(j===1 ? 1 : .5)*(pk[j]>0 ? Math.log(pk[j]/t[j])**2 : 1);
  return c;
}
function fitOne(t,prev) {
  let best=prev, score=cost(prev,peaks(prev),t,prev);
  for(const {u,pk} of grid) {
    const d=cost(u,pk,t,prev);
    if(d<score) {score=d; best=u;}
  }
  // Bounded local refinement, with a continuity penalty across successive frames.
  const u=best.slice();
  for(const step of [.12,.06,.03,.015,.0075,.00375,.001875]) {
    for(let j=0;j<5;j++) {
      const center=u[j];
      let pos=center;
      for(let dir=-1;dir<=1;dir+=2) {
        u[j]=clamp(center+dir*step,0,1);
        if(u[j]===center) continue;
        const d=cost(u,peaks(u),t,prev);
        if(d<score) {score=d; pos=u[j];}
      }
      u[j]=pos;
    }
  }
  return u;
}
function fit({targets,voiced}) {
  let prev=[.5,.5,.5,.5,.5];
  const shapes=targets.map((t,i)=>{
    if(voiced[i]) prev=fitOne(t,prev);
    return prev.slice();
  });
  for(let i=0;i<shapes.length;) {
    if(!voiced[i]) {i++; continue;}
    const start=i;
    while(voiced[i]) i++;
    const seg=shapes.slice(start,i);
    for(let j=0;j<5;j++) {
      const x=seg.map(u=>u[j]);
      const sm=x.length<6 ? x.fill(median(x)) : smooth5(x);
      seg.forEach((u,k)=>u[j]=sm[k]);
    }
  }
  const tracks=shapes.map((u,i)=>voiced[i] ? peaks(u) : [NaN,NaN,NaN]);
  return {shapes,tracks};
}

// Frame centres are 20 ms from the start of each 40 ms window.
function position(sample,n) {
  return clamp((sample-FRAME/2)/HOP,0,n-1);
}
function interpolate(x,p) {
  const i=Math.floor(p);
  return x[i]+(p-i)*(x[Math.min(i+1,x.length-1)]-x[i]);
}
function pitchTrack(f0) {
  const center=median(Array.from(f0).filter(Number.isFinite));
  const out=vec(f0.length);
  let prev=-1;
  for(let i=0;i<f0.length;i++) if(Number.isFinite(f0[i])) {
    out[i]=clamp(f0[i]*279/center,111,333);
    if(prev<0) out.fill(out[i],0,i);
    else for(let j=prev+1;j<i;j++) out[j]=out[prev]+(j-prev)/(i-prev)*(out[i]-out[prev]);
    prev=i;
  }
  out.fill(out[prev],prev+1);
  return out;
}
const decimator=series(41,i=>{
  const k=i-20;
  return (k===0 ? .5 : Math.sin(Math.PI*k/2)/(Math.PI*k))*(.54+.46*Math.cos(Math.PI*k/20));
});
function synth(x,shapes,voiced,state,f0) {
  const n=x.length, pitch=pitchTrack(f0);
  const y=vec(2*n), a=vec(24), low=vec(y.length), voice=vec(n), source=vec(y.length), excitation=vec(n);
  const level=vec(Math.ceil(n/HOP));
  for(let i=0;i<level.length;i++) {
    const start=i*HOP,end=Math.min(n,start+FRAME);
    let e=0;
    for(let j=start;j<end;j++) e+=x[j]*x[j];
    level[i]=Math.sqrt(e/Math.max(1,end-start));
  }
  let phase=0, prev=0, seed=0x6d2b79f5;
  const random=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return (seed>>>0)/4294967296;};
  for(let s=0;s<y.length;s+=160) {
    const end=Math.min(s+160,y.length);
    const pos=position((s+end)/4,shapes.length), k=Math.floor(pos);
    const u=shapes[k].map((v,j)=>v+(pos-k)*(shapes[Math.min(k+1,shapes.length-1)][j]-v));
    polynomial(areas(u),a);
    for(let i=s;i<end;i++) {
      let v=0;
      const frame=Math.round(position(i/2,state.length));
      if(state[frame]===VOICED) {
        const hz=interpolate(pitch,position(i/2,pitch.length));
        phase+=Math.PI*hz/SR;
        // Sum a bandlimited 1/h^2 harmonic series using a sine recurrence.
        const twice=2*Math.cos(phase);
        let b=Math.sin(phase), c=0, flow=0;
        for(let h=1;h<60 && h*hz<SR;h++) {
          flow+=b/(h*h);
          const next=twice*b-c; c=b; b=next;
        }
        v=flow-prev;
        prev=flow;
      } else if(state[frame]===UNVOICED) {
        // White-noise excitation supplies aperiodic energy in unvoiced frames.
        v=(2*random()-1)*interpolate(level,position(i/2,level.length));
        prev=0;
      } else {
        prev=0;
      }
      source[i]=v;
      for(let j=1;j<=5 && j<=i;j++) v-=a[j]*y[i-j];
      for(let j=18;j<=23 && j<=i;j++) v-=a[j]*y[i-j];
      y[i]=v;
      // 4 kHz Butterworth roll-off at the 32 kHz model rate.
      low[i]=.0976310729378175*(v+2*(y[i-1]||0)+(y[i-2]||0))
             +.9428090415820634*(low[i-1]||0)-(low[i-2]||0)/3;
    }
  }
  let es=0, ex=0;
  for(let i=0;i<n;i++) {
    const v=interpolate(voiced,position(i,voiced.length));
    for(let j=Math.max(0,20-2*i);j<Math.min(41,low.length+20-2*i);j++) {
      voice[i]+=low[2*i+j-20]*decimator[j];
      excitation[i]+=source[2*i+j-20]*decimator[j];
    }
    if(v>.5) {es+=voice[i]**2; ex+=x[i]**2;}
  }
  // Match the synthesized source level to voiced input energy without mixing input PCM.
  const gain=Math.sqrt(ex/(es+1e-15));
  for(let i=0;i<n;i++) {
    const frame=Math.round(position(i,state.length));
    if(state[frame]===VOICED) {voice[i]*=gain; excitation[i]*=gain;}
    else if(state[frame]===SILENT) excitation[i]=0;
  }
  const out=new Float32Array(n), sum=vec(n);
  let peak=0;
  for(let s=-FRAME+HOP;s<n;s+=HOP) {
    const start=Math.max(0,s), end=Math.min(n,s+FRAME);
    let src=0, dst=0;
    for(let i=start;i<end;i++) {src+=x[i]**2; dst+=voice[i]**2;}
    const g=Math.min(20,Math.sqrt(src/(dst+1e-15)));
    for(let i=start;i<end;i++) {
      const w=hamming[i-s];
      const stateAt=state[Math.round(position(i,state.length))];
      const localGain=stateAt===VOICED ? g : Math.min(1,g);
      sum[i]+=w; out[i]+=w*voice[i]*localGain;
    }
  }
  for(let i=0;i<n;i++) {
    out[i]/=sum[i];
    peak=Math.max(peak,Math.abs(out[i]));
  }
  if(!(peak>0 && Number.isFinite(peak))) throw Error('Could not synthesize that clip. Try a different phrase.');
  for(let i=0;i<n;i++) out[i]*=.9/peak;
  return {audio:out,excitation:Float32Array.from(excitation)};
}
function convert(samples) {
  const start=performance.now();
  if(samples.length<SR*.2) throw Error('Try a longer phrase of at least a few words.');
  if(samples.length>SR*30) throw Error('Choose a clip of 30 seconds or less.');
  let peak=0, sum=0;
  for(const v of samples) {peak=Math.max(peak,Math.abs(v)); sum+=v*v;}
  if(!Number.isFinite(peak) || peak<.0001 || sum<1e-10) throw Error('No sound detected. Check the microphone and try again.');
  const x=Float64Array.from(samples,v=>v/peak);
  const {targets,f0,voiced,state}=analyze(x);
  if(voiced.reduce((a,b)=>a+b,0)<3) throw Error('No voiced speech detected. Speak closer to the microphone and try again.');
  const {shapes,tracks}=fit({targets,voiced});
  const {audio,excitation}=synth(x,shapes,voiced,state,f0);
  const radii=shapes.map(u=>areas(u).map(v=>Math.sqrt(v/(100*Math.PI))));
  return {audio,excitation,radii,targets,tracks,voiced,state,ms:performance.now()-start};
}
if(typeof module!=='undefined') module.exports={convert,analyze,polynomial,peaks,TRACHEA};
else self.onmessage=({data})=>{
  try {
    const result=convert(data);
    self.postMessage(result,[result.audio.buffer,result.excitation.buffer]);
  } catch(e) {self.postMessage({error:e.message});}
};
