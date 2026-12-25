// Same dictionary, parsing rules, pauses and tone sandhi as frontend_bi.py.
const cache=new WeakMap();
function init(lex){
 if(cache.has(lex))return cache.get(lex);
 const ids=new Map(lex.vocab.map((p,i)=>[p,i]));
 const cmu=new Map(lex.cmu.split('\n').map(s=>s.split(' ')));
 const x={ids,cmu,W:ids.get('<w>'),SP:ids.get('<sp>'),LP:ids.get('<lp>')};
 cache.set(lex,x);return x
}
const DIG='零一二三四五六七八九'
function integer(s,year){
 if(s.length>12||s[0]==='0'||year)return [...s].map(x=>DIG[+x]).join('')
 let out='',gap=false
 for(let k=0;k<s.length;k++){
  const d=+s[k],pos=s.length-k-1,g=Math.floor(pos/4),u=pos%4
  if(d){if(out&&gap)out+='零';gap=false;if(!(d===1&&u===1&&!out))out+=DIG[d];out+=['','十','百','千'][u]}
  else gap=true
  if(!u&&g&&+s.slice(Math.max(0,k-3),k+1))out+=['','万','亿'][g]
 }
 return out
}
function ennum(a,d){
 function say(n){
  if(n<20)return [d[n]]
  for(const [base,word] of [[1e9,'billion'],[1e6,'million'],[1e3,'thousand'],[100,'hundred'],[10,'']])
   if(n>=base)return [...(word?[...say(Math.floor(n/base)),word]:[d[18+Math.floor(n/10)]]),...(n%base?say(n%base):[])]
 }
 if(a.startsWith('0')||a.length>12)return [...a].map(x=>d[+x])
 if(a.length===4&&((+a>=1100&&+a<=1999)||(+a>=2010&&+a<=2099))){
  const b=+a.slice(2);return [...say(+a.slice(0,2)),...((b>0&&b<10)?['oh']:[]),...(b?say(b):['hundred'])]
 }
 return say(+a)
}
export function words(text,lex,lang='auto'){
 const {cmu,ids,W,SP,LP}=init(lex)
 function eng(x){
  if(/^[A-Z']+$/.test(x)&&x.length<=5&&!['A','I'].includes(x)&&('AI US UK USA API GPU CPU TTS IT EU TV CEO USB PC ID BBC OK HTML HTTP NPU GPT UI ASR'.split(' ').includes(x)||!cmu.has(x.toLowerCase())))
   return [...x].filter(c=>c!=="'").flatMap(c=>lex.letters[c.charCodeAt(0)-65].split(' ').map(p=>ids.get(p)))
  x=x.toLowerCase()
  if(cmu.has(x))return [...cmu.get(x)].map(c=>LP+1+lex.alpha.indexOf(c))
  const o=[];let s=x.replaceAll("'",'')
  while(s){
   if(s==='e'&&x.length>3&&o.length)break
   const [a,p]=lex.rules.find(([a])=>s.startsWith(a));o.push(...p.replaceAll('+',' ').split(' '));s=s.slice(a.length)
  }
  return o.map(p=>ids.get(p))
 }
 const res=[];let gap=W
 function emit(k,p){if(p.length){res.push([k,p,gap]);gap=W}}
 function mandarin(x){
  let pos=0;const py=[],ends=[],cuts=[]
  while(pos<x.length){
   let n=Math.min(x.length-pos,lex.maxlen)
   while(n&&!lex.words[x.slice(pos,pos+n)])--n
   if(!n)throw Error('未收录的汉字 '+x[pos])
   py.push(...lex.words[x.slice(pos,pos+n)]);pos+=n;ends.push(pos)
  }
  for(let q=0;q<ends.length;q++){if(q+1<ends.length&&ends[q+1]-(q?ends[q-1]:0)===2)q++;cuts.push(ends[q])}
  let prev=0
  for(const end of cuts){
   const phones=[]
   for(let i=prev;i<end;i++){
    const c=x[i],v=py[i],n=py[i+1]?.at(-1);let t=v.at(-1)
    if(t==='3'&&n==='3'||c==='不'&&n==='4')t='2'
    if(c==='一'&&n&&'1234'.includes(n)&&x[i-1]!=='第')t=n==='4'?'2':'4'
    for(const p of lex.phones[v.slice(0,-1)+t])phones.push(ids.get(p))
   }
   emit(x.slice(prev,end),phones);prev=end
  }
 }
 const t=text.normalize('NFKC').replaceAll('’',"'").replace(/(?<=[0-9]),(?=[0-9]{3}(?:[^0-9]|$))/g,'').replace(/(?<![A-Za-z])([A-Za-z]+)\./g,(m,w)=>(Object.hasOwn(lex.abbrev,w.toLowerCase())?lex.abbrev[w.toLowerCase()]:m)+' ')
 const han=/[\u3400-\u4dbf\u4e00-\u9fff]/,zh=lang==='zh'||(lang==='auto'&&(han.test(t)||!/[A-Za-z]/.test(t)))
 for(const m of t.matchAll(/[\u3400-\u4dbf\u4e00-\u9fff]+|(?:[A-Za-z]\.){2,}|[A-Za-z]+(?:'[A-Za-z]+)*|-?[0-9]+(?:\.[0-9]+)?%?|[.,!?。！？、…;:，；：—~+\/=&×-]/g)){
  const x=m[0]
  if(han.test(x))mandarin(x)
  else if(/[a-zA-Z]/.test(x[0])){
   let y=x.replaceAll('.','');if(x.endsWith('.'))y=y.toUpperCase()
   emit(y.toLowerCase(),eng(y))
  }else if(/[0-9%]$/.test(x)){
   const [a,b]=x.replace(/[-%]/g,'').split('.'),left=t.slice(0,m.index).trimEnd().slice(-1),right=t.slice(m.index+x.length).trimStart().slice(0,1)
   if(zh&&(han.test(right)||!/[A-Za-z]/.test(left+right)))mandarin((x[0]==='-'?'负':'')+(x.endsWith('%')?'百分之':'')+integer(a,right==='年')+(b?'点'+[...b].map(c=>DIG[+c]).join(''):''))
   else for(const k of [...(x[0]==='-'?['minus']:[]),...ennum(a,lex.digit),...(b?['point',...[...b].map(c=>lex.digit[+c])]:[]),...(x.endsWith('%')?['percent']:[])])emit(k,eng(k))
  }else if('+&=×'.includes(x)){
   if(zh)mandarin({'+':'加','&':'和','=':'等于','×':'乘以'}[x])
   else{const k={'+':'plus','&':'and','=':'equals','×':'times'}[x];emit(k,eng(k))}
  }else if('.!?。！？…'.includes(x))gap=LP
  else if(!'-/'.includes(x)&&gap!==LP)gap=SP
 }
 if(!res.length)throw Error('请输入中文或英文')
 return res
}
export function encode(text,lex,lang='auto'){
 const ids=[1];for(const [k,p,g] of words(text,lex,lang)){if(ids.length>1)ids.push(g);ids.push(...p)}
 if(ids.some(v=>!Number.isInteger(v)))throw Error('词表不匹配')
 return [...ids,3]
}
