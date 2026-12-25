// Float64 butterflies and overlap accumulator. The final waveform alone is rounded to float32.
const N=1024,H=256,K=513
const win=Float64Array.from({length:N},(_,n)=>.5-.5*Math.cos(2*Math.PI*n/N))
const cs=win.map((_,n)=>Math.cos(2*Math.PI*n/N)), sn=win.map((_,n)=>Math.sin(2*Math.PI*n/N))
const reverse=Uint16Array.from(win,(_,n)=>{let v=0;for(let j=0;j<10;j++){v=(v<<1)|(n&1);n>>=1}return v})
function fft(r,i,inverse) {
  for(let j=0;j<N;j++){const k=reverse[j];if(k>j){let a=r[k];r[k]=r[j];r[j]=a;a=i[k];i[k]=i[j];i[j]=a}}
  for(let size=2;size<=N;size*=2){
    const half=size>>1,step=N/size
    for(let b=0;b<N;b+=size)for(let j=0;j<half;j++){
      const a=b+j,k=a+half,w=j*step,c=cs[w],s=inverse?sn[w]:-sn[w]
      const x=r[k]*c-i[k]*s,y=r[k]*s+i[k]*c
      r[k]=r[a]-x;i[k]=i[a]-y;r[a]+=x;i[a]+=y
    }
  }
}
// Spectrum is row major [frames, 513]. Match torch.istft(center=true, normalized=false).
export function istft(mag,cos,sin){
  const frames=mag.length/K
  if(!Number.isInteger(frames)||frames<2||cos.length!==mag.length||sin.length!==mag.length)throw Error('复谱尺寸错误')
  const overlap=new Float64Array((frames-1)*H+N),power=new Float64Array(overlap.length)
  const r=new Float64Array(N),im=new Float64Array(N)
  for(let a=0;a<frames;a++){
    for(let k=0;k<K;k++){
      const p=a*K+k
      r[k]=mag[p]*cos[p];im[k]=k===0||k===K-1?0:mag[p]*sin[p]
      if(k>0&&k<K-1){r[N-k]=r[k];im[N-k]=-im[k]}
    }
    fft(r,im,true)
    for(let n=0;n<N;n++){const j=a*H+n;overlap[j]+=r[n]*win[n]/N;power[j]+=win[n]*win[n]}
  }
  const pcm=new Float32Array((frames-1)*H)
  for(let k=0;k<pcm.length;k++){const j=k+N/2;pcm[k]=overlap[j]/power[j];if(!Number.isFinite(pcm[k]))throw Error('波形含非有限值')}
  return pcm
}
// HTK filter matrix and periodic Hann window come from the original Vocos frontend.
// Sparse triangular bands keep the computation entirely client side.
export function logMel(pcm,fb,window=win){
  if(pcm.length<=512||fb.length!==K*100||window.length!==N)throw Error('参考音频或 Mel 滤波器尺寸错误')
  const bands=Array.from({length:100},()=>[])
  for(let k=0;k<K;k++)for(let b=0;b<100;b++)if(fb[k*100+b])bands[b].push([k,fb[k*100+b]])
  const frames=Math.floor(pcm.length/H)+1,out=new Float32Array(frames*100)
  const r=new Float64Array(N),im=new Float64Array(N),amp=new Float64Array(K)
  for(let a=0;a<frames;a++){
    for(let j=0;j<N;j++){
      let n=a*H+j-N/2
      n=n<0?-n:n>=pcm.length?2*pcm.length-2-n:n
      r[j]=pcm[n]*window[j];im[j]=0
    }
    fft(r,im,false)
    for(let k=0;k<K;k++)amp[k]=Math.hypot(r[k],im[k])
    for(let b=0;b<100;b++){
      let v=0;for(const [k,w] of bands[b])v+=w*amp[k]
      out[a*100+b]=Math.log(Math.max(1e-7,v))
    }
  }
  return out
}
export function wav(x){
  const buf=new ArrayBuffer(44+2*x.length),v=new DataView(buf)
  const tag=(pos,t)=>{for(let i=0;i<t.length;i++)v.setUint8(pos+i,t.charCodeAt(i))}
  tag(0,'RIFF');v.setUint32(4,buf.byteLength-8,true);tag(8,'WAVEfmt ');v.setUint32(16,16,true)
  v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,24000,true);v.setUint32(28,48000,true)
  v.setUint16(32,2,true);v.setUint16(34,16,true);tag(36,'data');v.setUint32(40,x.length*2,true)
  for(let i=0;i<x.length;i++)v.setInt16(44+2*i,Math.max(-32768,Math.min(32767,Math.round(32768*x[i]))),true)
  return new Uint8Array(buf)
}
