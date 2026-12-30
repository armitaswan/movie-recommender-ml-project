"""Export a network-free single HTML demo using the fitted synthetic model."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .datasets import ROOT,demo_dataset
from .engine import Recommender
from .experiment import temporal_split,tune_alpha

def main():
    movies,ratings=demo_dataset()
    train,val,_=temporal_split(ratings)
    model=Recommender().fit(movies,train)
    alpha,_=tune_alpha(model,val)
    m=model.movies[["movieId","title","year","genres","overview","keywords"]].to_dict("records")
    U=sorted(model.users)[:8]
    histories={u:model.history(u) for u in U}
    latent={}
    for u in U:
        scores=model.user_factors[model.users[u]]@model.item_factors+model.popularity
        latent[u]=[round(float(x),12) if np.isfinite(x) else None for x in scores]
    payload={"movies":m,"alpha":alpha,"histories":histories,"latent":latent,
      "content":(model.features@model.features.T).toarray().round(12).tolist(),
      "knn":(model.item_users@model.item_users.T).toarray().round(12).tolist(),
      "popularity":[float(x) if np.isfinite(x) else None for x in model.popularity],
      "counts":model.counts.tolist(),"benchmark":{"available":False,"dataset":"synthetic_demo"}}
    folder=ROOT/"artifacts"/"demo"
    if (folder/"metrics.csv").exists():
        metrics=pd.read_csv(folder/"metrics.csv")
        payload["benchmark"]={"available":True,"dataset":"synthetic_demo",
          "report":json.loads((folder/"run.json").read_text()),
          "metrics":metrics[(metrics.k==10)&(metrics.metric.isin(["ndcg","recall","coverage"]))].fillna("").to_dict("records")}
    real_folder=ROOT/"docs"/"results"
    if (real_folder/"metrics.csv").exists():
        metrics=pd.read_csv(real_folder/"metrics.csv")
        segments=pd.read_csv(real_folder/"segments.csv")
        payload["real_benchmark"]={"available":True,"dataset":"movielens_100k",
            "report":json.loads((real_folder/"run.json").read_text()),
            "metrics":metrics.fillna("").to_dict("records"),"segments":segments.to_dict("records")}
    if (real_folder/"robustness.json").exists():
        payload["robustness"]={"available":True,
            "provenance":json.loads((real_folder/"robustness.json").read_text()),
            "sensitivity":pd.read_csv(real_folder/"sensitivity.csv").to_dict("records"),
            "paired":pd.read_csv(real_folder/"paired.csv").to_dict("records")}
    static=ROOT/"app"/"static"
    html=(static/"index.html").read_text().replace('<link rel="stylesheet" href="/static/style.css">',"<style>"+(static/"style.css").read_text()+"</style>")
    html=html.replace('href="/"','href="#"').replace('<a href="/docs">API</a>','<a href="https://github.com/armitaswan/movie-recommender-ml-project/tree/portfolio/recommender-pro">Source</a>')
    javascript=(static/"app.js").read_text()
    stub=(static/"offline.js").read_text()
    html=html.replace('<script src="/static/app.js"></script>',"<script>const OFFLINE_DATA="+json.dumps(payload,ensure_ascii=False,allow_nan=False).replace("</","<\\/")+";\n"+stub+"\n"+javascript+"</script>")
    (ROOT/"demo").mkdir(exist_ok=True)
    (ROOT/"demo"/"index.html").write_text(html)
    print("Exported demo/index.html")

if __name__=="__main__":main()
