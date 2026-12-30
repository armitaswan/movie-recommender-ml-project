"""Leakage-safe chronological evaluation and uncertainty estimates."""
import math
import json
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import combinations
from .engine import Recommender, Config, METHODS

def temporal_split(ratings, train_fraction=.70, validation_fraction=.15):
    if not 0 < train_fraction < train_fraction + validation_fraction < 1:
        raise ValueError("Invalid split fractions")
    times = ratings.timestamp.sort_values().reset_index(drop=True)
    if len(times)<3:
        raise ValueError("At least three interactions required")
    first=times.iloc[int(len(times)*train_fraction)]
    second=times.iloc[int(len(times)*(train_fraction+validation_fraction))]
    train=ratings[ratings.timestamp<first].copy()
    val=ratings[(ratings.timestamp>=first)&(ratings.timestamp<second)].copy()
    test=ratings[ratings.timestamp>=second].copy()
    if any(x.empty for x in (train,val,test)):
        raise ValueError("Not enough distinct timestamps for temporal split")
    assert train.timestamp.max()<val.timestamp.min() and val.timestamp.max()<test.timestamp.min()
    return train,val,test

def ranking_metrics(ranked, relevant, k):
    relevant=set(relevant)
    ranked=list(dict.fromkeys(ranked))[:k]
    hits=np.array([item in relevant for item in ranked],dtype=float)
    hit_count=hits.sum()
    dcg=sum(h/math.log2(i+2) for i,h in enumerate(hits))
    ideal=sum(1/math.log2(i+2) for i in range(min(k,len(relevant))))
    ap=sum(h*hits[:i+1].sum()/(i+1) for i,h in enumerate(hits))
    return {"precision":float(hit_count/k),"recall":float(hit_count/max(1,len(relevant))),
            "hit_rate":float(hit_count>0),"ndcg":float(dcg/ideal if ideal else 0),
            "map":float(ap/min(k,len(relevant)) if relevant else 0)}

def targets(model, holdout, threshold=4.0):
    eligible={}
    for uid,group in holdout[holdout.rating>=threshold].groupby("userId"):
        seen=model.history(int(uid))
        relevant=set(group.movieId.astype(int))-set(seen)
        relevant &= set(model.index)
        if relevant:
            eligible[int(uid)]=relevant
    return eligible

def tune_alpha(model, validation, k=10):
    users=targets(model,validation)
    grid=[0,.25,.5,.75,1.]
    if not users:
        return .5, {}
    results={}
    for a in grid:
        results[str(a)]=float(np.mean([ranking_metrics(
            [m["movieId"] for m in model.recommend(uid,k=k,alpha=a)],truth,k)["ndcg"]
            for uid,truth in users.items()]))
    return float(max(results,key=lambda v:(results[v],-abs(float(v)-.5)))),results

def evaluate(model, holdout, k_values=(5,10), alpha=.5, bootstrap=300, seed=42):
    users=targets(model,holdout)
    if not users:
        raise ValueError("No eligible users with relevant holdout ratings")
    rng=np.random.default_rng(seed)
    maximum=max(k_values)
    rows=[]
    coverage={(m,k):set() for m in METHODS for k in k_values}
    segments={}
    for uid,truth in users.items():
        segments[uid]="warm" if uid in model.users else "cold_user"
        for method in METHODS:
            ranked=[m["movieId"] for m in model.recommend(uid,k=maximum,method=method,alpha=alpha)]
            for k in k_values:
                rec=ranked[:k]
                metrics=ranking_metrics(rec,truth,k)
                idx=[model.index[x] for x in rec]
                counts=model.counts[idx]
                # Laplace smoothing gives finite values for items with no training support.
                metrics["novelty"]=float(np.mean(-np.log2((counts+1)/(len(model.users)+1)))) if idx else 0.
                if len(idx)>1:
                    f=model.features[idx]
                    sim=(f@f.T).toarray()
                    metrics["diversity"]=float(np.mean([1-sim[i,j] for i,j in combinations(range(len(idx)),2)]))
                else:
                    metrics["diversity"]=0.
                coverage[method,k].update(rec)
                rows.append(dict(userId=uid,segment=segments[uid],method=method,k=k,**metrics))
    df=pd.DataFrame(rows)
    summary=[]
    for (method,k),group in df.groupby(["method","k"]):
        for metric in ["precision","recall","hit_rate","ndcg","map","novelty","diversity"]:
            vals=group[metric].to_numpy()
            draws=np.array([rng.choice(vals,size=len(vals),replace=True).mean() for _ in range(bootstrap)])
            lo,hi=np.quantile(draws,[.025,.975])
            summary.append(dict(method=method,k=int(k),metric=metric,mean=float(vals.mean()),ci95_low=float(lo),ci95_high=float(hi),users=len(vals)))
        summary.append(dict(method=method,k=int(k),metric="coverage",mean=len(coverage[method,k])/len(model.ids),ci95_low=None,ci95_high=None,users=len(group)))
    segment_summary=df.groupby(["segment","method","k"])[["precision","recall","ndcg","map"]].mean().reset_index()
    return df, pd.DataFrame(summary), segment_summary

def run(movies,ratings,out_dir,source="real",k_values=(5,10),bootstrap=300):
    import joblib
    out_dir=Path(out_dir)
    out_dir.mkdir(parents=True,exist_ok=True)
    train,val,test=temporal_split(ratings)
    model=Recommender(Config()).fit(movies,train)
    alpha,scores=tune_alpha(model,val,k=max(k_values))
    frame,summary,segments=evaluate(model,test,k_values,alpha,bootstrap)
    frame.to_csv(out_dir/"per_user.csv",index=False)
    summary.to_csv(out_dir/"metrics.csv",index=False)
    segments.to_csv(out_dir/"segments.csv",index=False)
    report={"dataset":source,"catalog_items":len(movies),"interactions":len(ratings),"total_users":int(ratings.userId.nunique()),
        "split":{name:{"interactions":len(d),"start":str(d.timestamp.min()),"end":str(d.timestamp.max())}
                 for name,d in [("train",train),("validation",val),("test",test)]},
        "eligible_validation_users":len(targets(model,val)),
        "eligible_test_users":int(frame.userId.nunique()),"alpha":alpha,
        "validation_ndcg":scores,"tuning_k":max(k_values),"relevance_threshold":4,"seed":42,"bootstrap_resamples":bootstrap,
        "test_cold_users":int(frame[frame.segment=="cold_user"].userId.nunique()),
        "note":"Model fit on training only; validation selects alpha; test never used for training or selection."}
    (out_dir/"run.json").write_text(json.dumps(report,indent=2))
    return model,report,summary
