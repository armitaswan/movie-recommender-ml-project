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
const ARCH={
 ingest:{title:"From raw ratings to a clean catalog",description:"The original MovieLens archive is checksum-verified. IDs and timestamps are normalized, ratings are validated, and repeated interactions keep their earliest event.",bullets:["100,000 rating events; 1,682 items; 943 users","Title and genre metadata in MovieLens; richer metadata supported by the engine","No demographics or individual real-user records published"],files:["src/movielens.py","src/datasets.py"]},
 split:{title:"Separate the future before fitting",description:"Global time cutoffs partition train, validation and test. The test period is never used to fit ranking parameters or tune alpha.",bullets:["69,997 training; 15,003 validation; 15,000 test events","Validation chooses hybrid alpha on NDCG@20","All methods use unseen candidates and rating ≥4 as relevance"],files:["src/experiment.py","src/train.py"]},
 models:{title:"Five ranking signals, one shared catalog",description:"Popularity shrinks item means; content uses TF-IDF cosine; SVD reconstructs centered rating residuals; item-neighborhood uses sparse cosine. Hybrid blends relative score percentiles.",bullets:["Sparse feature and interaction matrices","History-derived taste vectors; seen items excluded","Missing taste signals fall back to popularity"],files:["src/engine.py"]},
 evaluate:{title:"Frozen evaluation and independent serving",description:"Test ranking metrics and user-level uncertainty are aggregated, while a separate synthetic model powers the public browser demo. A FastAPI service can run the real model locally.",bullets:["Metrics at K=5, 10, 20; warm and cold cohorts","Sensitivity to cutoffs; paired intervals","Browser export avoids redistribution of licensed raw data"],files:["src/experiment.py","src/research.py","app/app.py","src/export_demo.py"]}
};
function architecture(stage){
 const data=ARCH[stage],node=$("arch-detail"),left=el("div"),right=el("div");
 document.querySelectorAll(".arch-node").forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.stage===stage)));
 left.append(el("h3",data.title),el("p",data.description));
 const links=el("div",undefined,"arch-code");for(const file of data.files){const a=el("a",file);a.href="https://github.com/armitaswan/movie-recommender-ml-project/blob/portfolio/recommender-pro/"+file;a.target="_blank";a.rel="noopener";links.append(a)}left.append(links);
 const ul=el("ul");for(const line of data.bullets)ul.append(el("li",line));right.append(ul);node.replaceChildren(left,right);
}
async function robustness(){
 const node=$("robustness");
 try{
  const b=await request("/api/benchmark/robustness");
  if(!b.available){node.replaceChildren(el("h3","Robustness & uncertainty"),el("p","Run python -m src.research to generate sensitivity and paired analysis.","muted"));return}
  const title=el("h3","Robustness & uncertainty");
  node.replaceChildren(title,el("p","Each chronological split refits all models and retunes the hybrid weight. Select the cohort to compare NDCG@10 across cutoff choices.","muted"));
  const ctl=el("div",undefined,"bench-controls"),lab=el("label","Sensitivity cohort"),select=el("select");
  for(const [v,t] of [["all","All eligible users"],["warm","Warm users"],["cold_user","Cold users"]]){const o=el("option",t);o.value=v;select.append(o)}lab.append(select);ctl.append(lab);node.append(ctl);
  const wrap=el("div",undefined,"table-wrap"),table=el("table",undefined,"results-table");wrap.append(table);node.append(wrap);
  const methods=["popular","content","latent","knn","hybrid"],labels={popular:"Popularity",content:"Content",latent:"Latent factors",knn:"Item-KNN",hybrid:"Hybrid"};
  const names=b.provenance.split_protocols.map(p=>p.protocol);
  function draw(){table.replaceChildren();
    const hr=el("tr");for(const label of ["Method",...names])hr.append(el("th",label));const head=el("thead");head.append(hr);table.append(head);
    const body=el("tbody"),rows=b.sensitivity.filter(x=>x.cohort===select.value);
    for(const m of methods){const tr=el("tr");tr.append(el("td",labels[m]));for(const n of names){const values=rows.filter(x=>x.protocol===n),r=values.find(x=>x.method===m);const td=el("td",r.ndcg.toFixed(3));if(r.ndcg===Math.max(...values.map(x=>x.ndcg)))td.className="best";tr.append(td)}body.append(tr)}table.append(body);
    const counts=el("tr");counts.append(el("td","Eligible users"));for(const n of names){counts.append(el("td",String(rows.find(x=>x.protocol===n).users)))}body.append(counts);
  }
  select.onchange=draw;draw();
  node.append(el("p","Alpha = 0.75 in all three protocols. Item-KNN leads the overall and warm NDCG@10 descriptively at each cutoff. Cohorts overlap and change, so these are not independent replications.","research-note"));
  const h=el("h3","Paired user-level differences");h.style.marginTop="24px";node.append(h,el("p","Main 70/15/15 protocol · ΔNDCG@10 · 2,000 paired bootstrap resamples","muted"));
  const rowControl=el("div",undefined,"bench-controls"),label=el("label","Paired comparison cohort"),pairSelect=el("select");for(const [v,t] of [["all","All eligible · 212"],["warm","Warm · 57"],["cold_user","Cold · 155"]]){const o=el("option",t);o.value=v;pairSelect.append(o)}label.append(pairSelect);rowControl.append(label);node.append(rowControl);
  const intervals=el("div");node.append(intervals);const f=n=>(n>0?"+":"")+n.toFixed(4);
  function showPairs(){intervals.replaceChildren();for(const p of b.paired.filter(q=>q.cohort===pairSelect.value)){const row=el("div",undefined,"interval-row"),left=el("span",p.comparison.replace("knn","Item-KNN").replace("popular","popularity").replace("hybrid","Hybrid"));left.append(el("small",p.users+" paired users"));const right=el("span",f(p.mean_delta));right.append(el("small","95% interval ["+f(p.ci95_low)+", "+f(p.ci95_high)+"]"));row.append(left,right);intervals.append(row)}}
  pairSelect.onchange=showPairs;showPairs();
  node.append(el("p","All non-degenerate intervals include zero. No statistically reliable advantage or causal effect is established; comparisons are exploratory and not corrected for multiplicity.","research-note"));
 }catch(e){node.replaceChildren(el("h3","Robustness & uncertainty"),el("p",e.message,"muted"))}
}
document.querySelectorAll(".arch-node").forEach(b=>b.addEventListener("click",()=>architecture(b.dataset.stage)));architecture("ingest");
$("copy-command").onclick=async()=>{const v=$("copy-command").parentElement.querySelector("code").textContent;try{await navigator.clipboard.writeText(v);$("copy-status").textContent="Copied"}catch{$("copy-status").textContent="Select the commands to copy."}};
$("search").addEventListener("input",()=>{clearTimeout(timer);timer=setTimeout(()=>loadCatalog($("search").value).catch(e=>$("message").textContent=e.message),180)});
$("alpha").oninput=()=>{$("alpha-value").textContent=Math.round($("alpha").value*100)+"%"};
$("method").onchange=()=>{$("alpha").disabled=$("method").value!=="hybrid"};
$("recommend").onclick=recommend;
$("reset").onclick=()=>{chosen.clear();$("search").value="";$("user").value="";$("method").value="hybrid";$("alpha").value=initialAlpha;$("alpha").disabled=false;$("alpha").oninput();drawSelected();loadCatalog().then(recommend).catch(e=>$("message").textContent=e.message)};
(async()=>{try{const data=await loadCatalog();source=data.dataset;initialAlpha=data.alpha;$("source").textContent=source==="synthetic_demo"?"Synthetic demo":"Research dataset";$("catalog-count").textContent=data.total.toLocaleString()+" catalog films";$("alpha").value=initialAlpha;$("alpha").oninput();for(const u of data.example_users){const option=el("option","Example user "+u);option.value=u;$("user").append(option)}await recommend();await benchmark();await realBenchmark();await robustness()}catch(e){$("message").textContent=e.message;$("source").textContent="Offline"}})();
