// The model's 400-point uncentered STFT is not GigaAM's 320-point frontend or
// ZipEnhancer's centered, reflected STFT. 400 = 20 x 20; cache the two DFT plans.
const size=400, hop=160, bins=201, mels=128;
const hann=Float32Array.from({length:size},(_,j)=>0.5-0.5*Math.cos(2*Math.PI*j/size));
const cos=Float64Array.from({length:size},(_,j)=>Math.cos(2*Math.PI*j/size));
const sin=Float64Array.from({length:size},(_,j)=>-Math.sin(2*Math.PI*j/size));
const logStep=Math.log(6.4)/27,maxMel=15+Math.log(8)/logStep;
const edges=Float64Array.from({length:mels+2},(_,j)=>{const m=maxMel*j/(mels+1);return m<15?m*200/3:1000*Math.exp((m-15)*logStep);});
const bands=Array.from({length:mels},(_,i)=>{const lo=edges[i],mid=edges[i+1],hi=edges[i+2],first=Math.ceil(lo/40);
  const weights=Float32Array.from({length:Math.min(bins,Math.ceil(hi/40))-first},(_,j)=>{const hz=(first+j)*40;return Math.min((hz-lo)/(mid-lo),(hi-hz)/(hi-mid))*2/(hi-lo);});return {first,weights};});
export function d1LogMel(samples:Float32Array){
  if(!samples.length)throw Error('D1 needs nonempty mono 16 kHz audio.');
  const frames=1+Math.max(0,Math.ceil((samples.length-size)/hop)),data=new Float32Array(mels*frames),power=new Float32Array(bins);
  const x=new Float32Array(size),re=new Float64Array(size),im=new Float64Array(size);
  for(let t=0;t<frames;t++){
    for(let n=0;n<size;n++)x[n]=(samples[t*hop+n]??0)*hann[n];
    // X[k] = sum_a exp(-2pi i k a/400) sum_b x[a+20b] exp(-2pi i (k%20)b/20).
    for(let l=0;l<20;l++)for(let a=0;a<20;a++){let r=0,i=0;for(let b=0;b<20;b++){const w=(l*b%20)*20,s=x[a+20*b];r+=s*cos[w];i+=s*sin[w];}re[l*20+a]=r;im[l*20+a]=i;}
    for(let k=0;k<bins;k++){let r=0,i=0;const base=k%20*20;for(let a=0;a<20;a++){const w=k*a%size,c=cos[w],s=sin[w];r+=re[base+a]*c-im[base+a]*s;i+=re[base+a]*s+im[base+a]*c;}power[k]=r*r+i*i;}
    for(let m=0;m<mels;m++){const {first,weights}=bands[m];let sum=0;for(let j=0;j<weights.length;j++)sum+=weights[j]*power[first+j];data[m*frames+t]=(Math.max(-12,Math.log10(sum))+4)/4;}
  }
  return {data,frames};
}
