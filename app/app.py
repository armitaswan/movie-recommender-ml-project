"""Run: python -m app.app. Demo works without downloads or credentials."""
from pathlib import Path
from functools import lru_cache
import os
import json
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from src.datasets import demo_dataset,ROOT
from src.engine import Recommender, METHODS
from src.experiment import temporal_split,tune_alpha

STATIC=Path(__file__).parent/"static"
app=FastAPI(title="CineScope",version="2.0",description="Content and collaborative movie recommendation research demo")
app.mount("/static",StaticFiles(directory=STATIC),name="static")

@lru_cache(maxsize=1)
def state():
    path=os.getenv("CINESCOPE_MODEL")
    if path:
        bundle=joblib.load(path) # Only load model artifacts you created yourself.
        return bundle["model"],bundle["alpha"],bundle["dataset"]
    movies,ratings=demo_dataset()
    train,val,_=temporal_split(ratings)
    model=Recommender().fit(movies,train)
    alpha,_=tune_alpha(model,val)
    return model,alpha,"synthetic_demo"

class Request(BaseModel):
    favorites:list[int]=Field(default_factory=list,max_length=30)
    user_id:int|None=None
    method:str="hybrid"
    k:int=Field(default=8,ge=1,le=30)
    alpha:float|None=Field(default=None,ge=0,le=1)

@app.get("/")
def root():
    return FileResponse(STATIC/"index.html")

@app.get("/api/catalog")
def catalog(q:str="",limit:int=80):
    model,alpha,source=state()
    selected=model.movies
    if q.strip():
        selected=selected[selected.title.str.contains(q.strip(),case=False,regex=False)]
    return {"movies":selected[["movieId","title","year","genres"]].head(min(max(1,limit),100)).to_dict("records"),
            "total":len(model.ids),"dataset":source,"alpha":alpha,"methods":METHODS,
            "example_users":sorted(model.users)[:8]}

@app.post("/api/recommend")
def recommendations(request:Request):
    model,alpha,source=state()
    if request.method not in METHODS:
        raise HTTPException(status_code=400,detail="Unknown recommendation method")
    if any(i not in model.index for i in request.favorites):
        raise HTTPException(status_code=400,detail="Favorite movie ID not in catalog")
    if request.user_id is not None and request.user_id not in model.users:
        raise HTTPException(status_code=400,detail="Unknown training user")
    actual_alpha=alpha if request.alpha is None else request.alpha
    results=model.recommend(request.user_id,request.favorites,request.k,request.method,actual_alpha)
    return {"results":results,"method":request.method,"alpha":actual_alpha,"dataset":source}

@app.get("/api/benchmark")
def benchmark():
    _,_,source=state()
    configured=os.getenv("CINESCOPE_MODEL")
    folder=Path(configured).parent if configured else ROOT/"artifacts"/"demo"
    if not (folder/"metrics.csv").exists() or not (folder/"run.json").exists():
        return {"available":False,"dataset":source}
    import pandas as pd
    metrics=pd.read_csv(folder/"metrics.csv")
    report=json.loads((folder/"run.json").read_text())
    if report["dataset"]!=source:
        return {"available":False,"dataset":source}
    values=metrics[(metrics.k==10)&(metrics.metric.isin(["ndcg","recall","coverage"]))].fillna("")
    return {"available":True,"dataset":source,"report":report,"metrics":values.to_dict("records")}

@app.get("/api/benchmark/real")
def real_benchmark():
    folder=ROOT/"docs"/"results"
    if not (folder/"metrics.csv").exists():
        return {"available":False}
    import pandas as pd
    return {"available":True,"dataset":"movielens_100k",
        "report":json.loads((folder/"run.json").read_text()),
        "metrics":pd.read_csv(folder/"metrics.csv").fillna("").to_dict("records"),
        "segments":pd.read_csv(folder/"segments.csv").to_dict("records")}

@app.get("/api/benchmark/robustness")
def robustness():
    folder=ROOT/"docs"/"results"
    if not (folder/"robustness.json").exists():
        return {"available":False}
    import pandas as pd
    return {"available":True,
        "provenance":json.loads((folder/"robustness.json").read_text()),
        "sensitivity":pd.read_csv(folder/"sensitivity.csv").to_dict("records"),
        "paired":pd.read_csv(folder/"paired.csv").to_dict("records")}

if __name__=="__main__":
    import uvicorn
    uvicorn.run(app,host="0.0.0.0",port=int(os.getenv("PORT","8000")))
