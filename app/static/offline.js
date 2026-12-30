// Exact ranking formulation from src/engine.py, using precomputed synthetic similarity matrices.
// Only the synthetic catalog is embedded; no real data, connections, or services are needed.
function offlineRequest(path, options){
 const D=OFFLINE_DATA, N=D.movies.length, ids=D.movies.map(m=>m.movieId);
 if(path.startsWith("/api/catalog")){
   const query=new URLSearchParams(path.split("?")[1]||"").get("q")||"";
   return {movies:D.movies.filter(m=>m.title.toLowerCase().includes(query.toLowerCase())),total:N,dataset:"synthetic_demo",alpha:D.alpha,example_users:Object.keys(D.histories).map(Number)};
 }
 if(path==="/api/benchmark")return D.benchmark;
 if(path==="/api/benchmark/real")return D.real_benchmark||{available:false};
 if(path==="/api/benchmark/robustness")return D.robustness||{available:false};
 const b=JSON.parse(options.body),h={...(D.histories[b.user_id]||{})};
 for(const id of b.favorites)h[id]=5;
 const liked=Object.keys(h).map(Number).filter(id=>h[id]>3), weights=liked.map(id=>h[id]-3);
 const sum=weights.reduce((a,v)=>a+v,0);
 const seen=new Set(Object.keys(h).map(Number));
 const raw={popular:D.popularity.map(x=>x??-Infinity),latent:(D.latent[b.user_id]||Array(N).fill(null)).map(x=>x??-Infinity)};
 function similarities(matrix,known=false){
   if(!liked.length)return Array(N).fill(-Infinity);
   return ids.map((id,i)=>known&&!D.counts[i]?-Infinity:liked.reduce((a,seed,j)=>a+matrix[i][ids.indexOf(seed)]*weights[j]/sum,0));
 }
 raw.content=similarities(D.content);raw.knn=similarities(D.knn,true);
 for(const scores of Object.values(raw))ids.forEach((id,i)=>{if(seen.has(id))scores[i]=-Infinity});
 function ranks(a){
   const sorted=a.map((v,i)=>[v,i]).filter(x=>Number.isFinite(x[0])).sort((x,y)=>x[0]-y[0]),out=Array(N).fill(0);
   for(let i=0;i<sorted.length;){let j=i+1;while(j<sorted.length&&Math.abs(sorted[j][0]-sorted[i][0])<1e-10)j++;for(let k=i;k<j;k++)out[sorted[k][1]]=(i+1+j)/2/sorted.length;i=j}return out;
 }
 const c=Object.fromEntries(Object.entries(raw).map(([key,val])=>[key,ranks(val)]));
 const active=["latent","knn"].filter(key=>raw[key].some(Number.isFinite));
 const content=raw.content.some(Number.isFinite),a=b.alpha??D.alpha;
 const cf=ids.map((_,i)=>active.length?active.reduce((s,key)=>s+c[key][i],0)/active.length:0);
 raw.hybrid=ids.map((id,i)=>seen.has(id)?-Infinity:content&&active.length?(1-a)*c.content[i]+a*cf[i]:content?c.content[i]:active.length?cf[i]:c.popular[i]);
 const values=raw[b.method].some(Number.isFinite)?raw[b.method]:raw.popular;
 const choices=ids.map((id,i)=>[id,i,values[i]]).filter(x=>Number.isFinite(x[2])).sort((x,y)=>Math.abs(y[2]-x[2])<1e-10?x[0]-y[0]:y[2]-x[2]).slice(0,b.k);
 const genres=new Set(liked.flatMap(id=>D.movies[ids.indexOf(id)].genres)),words=new Set(liked.flatMap(id=>D.movies[ids.indexOf(id)].keywords));
 return {dataset:"synthetic_demo",method:b.method,alpha:a,results:choices.map(([id,i,score])=>{
   const m=D.movies[i],g=m.genres.filter(x=>genres.has(x)).sort(),w=m.keywords.filter(x=>words.has(x)).sort(),r=[];
   if(g.length)r.push("Shared genres: "+g.join(", "));if(w.length)r.push("Shared themes: "+w.slice(0,3).join(", "));
   return {...m,score,reason:r.join(" · ")||(D.counts[i]?"Supported by training ratings":"Catalog content match"),signals:Object.fromEntries(Object.entries(c).map(([key,val])=>[key,val[i]]))};
 })};
}
