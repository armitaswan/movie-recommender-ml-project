const $=id=>document.getElementById(id);
const chosen=new Map();
let all=[], timer, catalogRequest=0, requestId=0, initialAlpha=.5, source="";
const palette=[["#526e76","#e5a777"],["#503c64","#c7b7d9"],["#84574e","#f2bf93"],["#45664d","#b8dba4"],["#856d3d","#ead19b"],["#425a84","#b3cedb"]];
const el=(tag,text,cls)=>{const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(cls)node.className=cls;return node};
async function request(path,options){if(typeof OFFLINE_DATA!=="undefined")return offlineRequest(path,options);const r=await fetch(path,options);if(!r.ok){const e=await r.json().catch(()=>({}));throw Error(typeof e.detail==="string"?e.detail:"Unable to complete request.");}return r.json();}
function drawChoices(){
  const list=$("choices");list.replaceChildren();
  if(!all.length){list.append(el("p","No matching films.","muted small"));return}
  for(const m of all){const b=el("button",undefined,"choice");b.type="button";b.setAttribute("aria-pressed",chosen.has(m.movieId));b.append(el("span",m.title),el("span",chosen.has(m.movieId)?"−":"+"));b.onclick=()=>{if(chosen.has(m.movieId))chosen.delete(m.movieId);else if(chosen.size<30)chosen.set(m.movieId,m.title);drawChoices();drawSelected()};list.append(b)}
}
function drawSelected(){const list=$("selected");list.replaceChildren();for(const [id,title] of chosen){const b=el("button",title+" ×","chip");b.setAttribute("aria-label","Remove "+title);b.onclick=()=>{chosen.delete(id);drawChoices();drawSelected()};list.append(b)}}
async function loadCatalog(q=""){const id=++catalogRequest;const data=await request("/api/catalog?q="+encodeURIComponent(q));if(id!==catalogRequest)return;all=data.movies;drawChoices();return data}
function makeCard(m,i){
 const card=el("article",undefined,"movie"),poster=el("div",undefined,"poster");
 const pal=palette[(m.movieId-1)%palette.length];poster.style.setProperty("--poster-a",pal[0]);poster.style.setProperty("--poster-b",pal[1]);poster.append(el("span",String(i+1).padStart(2,"0"),"rank"),el("b",m.title));card.append(poster);
 const body=el("div",undefined,"movie-body");body.append(el("h4",m.title),el("div",[m.year,...m.genres].filter(Boolean).join(" · "),"meta"),el("p",m.overview,"overview"),el("p",m.reason,"reason"));
 const s=el("div",undefined,"signals");for(const [key,label] of [["content","Content"],["latent","Latent"],["knn","Neighbor"],["popular","Popularity"]]){const row=el("div",undefined,"signal"),track=el("span",undefined,"track"),fill=el("span",undefined,"fill");fill.style.width=(m.signals[key]*100).toFixed(0)+"%";track.append(fill);track.title=label+" relative percentile: "+Math.round(m.signals[key]*100)+"%";row.append(el("span",label),track);s.append(row)}body.append(s);card.append(body);return card;
}
async function recommend(){
 const id=++requestId;
 $("recommend").disabled=true;$("message").textContent="Finding films…";
 try{const body={favorites:[...chosen.keys()],user_id:$("user").value?Number($("user").value):null,method:$("method").value,k:Number($("count").value),alpha:Number($("alpha").value)};
 const d=await request("/api/recommend",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 if(id!==requestId)return;const grid=$("results");grid.replaceChildren();d.results.forEach((m,i)=>grid.append(makeCard(m,i)));
 if(!d.results.length)grid.append(el("p","No unseen films match this profile. Try fewer favorites.","muted"));
 $("result-count").textContent=d.results.length+" films";$("results-note").textContent=chosen.size||body.user_id?("Ranked by "+$("method").selectedOptions[0].textContent.split(" — ")[0]+". Bars show relative signal strength, not probabilities."):"Popular films to get you started. Select favorites to personalize.";
 $("message").textContent="";
 }catch(e){if(id===requestId)$("message").textContent=e.message;}finally{if(id===requestId)$("recommend").disabled=false}
}
async function benchmark(){try{const b=await request("/api/benchmark"),node=$("benchmark");node.replaceChildren(el("h3","Evaluation"));if(!b.available){node.append(el("p","Run python -m src.train --demo to populate the benchmark with measured results.","muted"));return}node.append(el("p",(b.dataset==="synthetic_demo"?"Synthetic demonstration, not a real-world benchmark. ":"User-supplied dataset. ")+b.report.eligible_test_users+" eligible test users. NDCG@10; chronological holdout.","muted"));for(const m of b.metrics.filter(x=>x.metric==="ndcg")){const row=el("div",undefined,"bench-row"),track=el("div",undefined,"track"),fill=el("span",undefined,"fill");fill.style.width=(m.mean*100)+"%";track.append(fill);row.append(el("span",m.method),track,el("span",m.mean.toFixed(3)));node.append(row)}}catch{ $("benchmark").append(el("p","Evaluation not available.","muted"));}}
async function realBenchmark(){
 const node=$("real-benchmark");
 try{
  const b=await request("/api/benchmark/real");if(!b.available){node.replaceChildren(el("h3","MovieLens research benchmark"),el("p","Aggregate benchmark results not available.","muted"));return}
  node.replaceChildren(el("h3","MovieLens 100K — research benchmark"),el("p","Real ratings from 1997–1998 · Independent research · No raw data redistributed","muted"));
  const stats=el("div",undefined,"real-stats");
  for(const [v,l] of [["100,000","Real ratings"],["1,682","Catalog films"],["943","MovieLens users"]]){const c=el("div",undefined,"research-stat");c.append(el("strong",v),el("span",l));stats.append(c)}node.append(stats);
  node.append(el("p","Chronological split: 69,997 train · 15,003 validation · 15,000 test. Hybrid weight selected on validation: 75% collaborative (NDCG@20).","muted"));
  const controls=el("div",undefined,"bench-controls"),chart=el("div"),note=el("p",undefined,"research-note");
  function select(label,values,initial){const box=el("label",label),s=el("select");for(const [v,t] of values){const o=el("option",t);o.value=v;s.append(o)}s.value=initial;box.append(s);controls.append(box);return s}
  const cutoff=select("Ranking cutoff",[[5,"Top 5"],[10,"Top 10"],[20,"Top 20"]],10);
  const cohort=select("Evaluation cohort",[["all","All eligible · 212"],["warm","Warm users · 57"],["cold_user","Cold users · 155"]],"all");
  const metric=select("Metric",[["ndcg","NDCG"],["recall","Recall"],["precision","Precision"],["map","MAP"],["coverage","Catalog coverage"],["hit_rate","Hit rate"],["diversity","Diversity"],["novelty","Novelty (bits)"]],"ndcg");
  const labels={popular:"Popularity",content:"Content",latent:"Latent factors",knn:"Item-KNN",hybrid:"Hybrid"};
  function render(){
    const all=cohort.value==="all",k=Number(cutoff.value),name=metric.value;
    metric.querySelectorAll("option").forEach(o=>o.disabled=!all&&!["ndcg","recall","precision","map"].includes(o.value));
    if(metric.selectedOptions[0].disabled){metric.value="ndcg";return render()}
    let values=all?b.metrics.filter(r=>r.k===k&&r.metric===name).map(r=>({method:r.method,value:r.mean,lo:r.ci95_low,hi:r.ci95_high})):b.segments.filter(r=>r.k===k&&r.segment===cohort.value).map(r=>({method:r.method,value:r[name]}));
    values.sort((a,b)=>b.value-a.value);chart.replaceChildren();
    const max=name==="novelty"?Math.max(...values.map(r=>r.value),1):1;
    for(const r of values){const row=el("div",undefined,"bench-row"),track=el("div",undefined,"track"),fill=el("span",undefined,"fill"),v=el("strong",r.value.toFixed(3));fill.style.width=(r.value/max*100)+"%";track.append(fill);
      if(r.lo!==undefined&&r.lo!=="")track.title="95% bootstrap CI: "+Number(r.lo).toFixed(3)+"–"+Number(r.hi).toFixed(3);
      row.append(el("span",labels[r.method]),track,v);chart.append(row)}
    note.textContent=cohort.value==="cold_user"?"All methods use popularity for users without training history. Equal scores are expected.":cohort.value==="warm"?"Warm users expose the personalized ranking performance, without cold-start fallback masking differences.":"Item-KNN achieved the highest measured overall NDCG@10 (0.1943), followed by Hybrid (0.1907). Differences are descriptive, not claims of significance.";
  }
  [cutoff,cohort,metric].forEach(s=>s.onchange=render);node.append(controls,chart,note);render();
  const cit=el("p",undefined,"research-source");cit.append(document.createTextNode("Source: "));const a=el("a","GroupLens MovieLens 100K");a.href="https://grouplens.org/datasets/movielens/100k/";a.target="_blank";a.rel="noopener";cit.append(a,document.createTextNode(" · Harper & Konstan (2015), DOI: "));const doi=el("a","10.1145/2827872");doi.href="https://doi.org/10.1145/2827872";doi.target="_blank";doi.rel="noopener";cit.append(doi,document.createTextNode(". Historical catalog and title/genre features; results do not establish present-day performance. No endorsement implied."));node.append(cit);
 }catch(e){node.replaceChildren(el("h3","Research benchmark"),el("p",e.message,"muted"))}
}
$("search").addEventListener("input",()=>{clearTimeout(timer);timer=setTimeout(()=>loadCatalog($("search").value).catch(e=>$("message").textContent=e.message),180)});
$("alpha").oninput=()=>{$("alpha-value").textContent=Math.round($("alpha").value*100)+"%"};
$("method").onchange=()=>{$("alpha").disabled=$("method").value!=="hybrid"};
$("recommend").onclick=recommend;
$("reset").onclick=()=>{chosen.clear();$("search").value="";$("user").value="";$("method").value="hybrid";$("alpha").value=initialAlpha;$("alpha").disabled=false;$("alpha").oninput();drawSelected();loadCatalog().then(recommend).catch(e=>$("message").textContent=e.message)};
(async()=>{try{const data=await loadCatalog();source=data.dataset;initialAlpha=data.alpha;$("source").textContent=source==="synthetic_demo"?"Synthetic demo":"Research dataset";$("catalog-count").textContent=data.total.toLocaleString()+" catalog films";$("alpha").value=initialAlpha;$("alpha").oninput();for(const u of data.example_users){const option=el("option","Example user "+u);option.value=u;$("user").append(option)}await recommend();await benchmark();await realBenchmark()}catch(e){$("message").textContent=e.message;$("source").textContent="Offline"}})();
