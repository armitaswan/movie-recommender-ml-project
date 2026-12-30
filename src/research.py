"""Exploratory robustness and paired-user analysis of MovieLens 100K.

Only aggregate outputs are written to the shareable output directory. The
individual ranking records remain in memory. All split-specific models are
trained and tuned anew, without inspecting their test partition.
"""
import argparse
import json
import platform
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from .datasets import ROOT
from .movielens import load_movielens, SHA256
from .engine import Recommender, Config
from .experiment import temporal_split, tune_alpha, evaluate

PROTOCOLS=[("60/20/20",.60,.20),("70/15/15",.70,.15),("80/10/10",.80,.10)]
COMPARISONS=[("knn","popular"),("hybrid","popular"),("hybrid","knn")]
SEED=42

def paired_intervals(frame, k=10, repeats=2000, seed=SEED):
    """Paired percentile intervals over the same users and NDCG@K differences."""
    rng=np.random.default_rng(seed)
    rows=[]
    frame=frame[frame.k==k]
    for cohort in ["all","warm","cold_user"]:
        sel=frame if cohort=="all" else frame[frame.segment==cohort]
        if sel.empty: continue
        wide=sel.pivot(index="userId",columns="method",values="ndcg")
        for a,b in COMPARISONS:
            if a not in wide or b not in wide: continue
            delta=(wide[a]-wide[b]).dropna().to_numpy()
            if not len(delta): continue
            means=np.array([rng.choice(delta,size=len(delta),replace=True).mean() for _ in range(repeats)])
            low,high=np.quantile(means,[.025,.975])
            rows.append(dict(cohort=cohort,k=k,metric="ndcg",comparison=f"{a} - {b}",
                users=len(delta),mean_delta=float(delta.mean()),ci95_low=float(low),ci95_high=float(high),
                repeats=repeats))
    return rows

def run(out, archive, repeats=2000):
    movies,ratings=load_movielens(archive)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    sensitivity=[];paired=[];splits=[]
    for label,tr,va in PROTOCOLS:
        train,val,test=temporal_split(ratings,tr,va)
        model=Recommender(Config()).fit(movies,train)
        alpha,grid=tune_alpha(model,val,k=20)
        frame,summary,segments=evaluate(model,test,(10,),alpha,bootstrap=500,seed=SEED)
        total=int(frame.userId.nunique())
        cold=int(frame[frame.segment=="cold_user"].userId.nunique())
        splits.append(dict(protocol=label,train=len(train),validation=len(val),test=len(test),
            eligible=total,warm=total-cold,cold=cold,alpha=alpha,
            train_cutoff=str(train.timestamp.max()),test_start=str(test.timestamp.min()),
            validation_ndcg_at_20=grid))
        for method in sorted(frame.method.unique()):
            subset=frame[frame.method==method]
            for cohort in ["all","warm","cold_user"]:
                seg=subset if cohort=="all" else subset[subset.segment==cohort]
                if seg.empty: continue
                sensitivity.append(dict(protocol=label,cohort=cohort,method=method,k=10,
                    users=int(seg.userId.nunique()),ndcg=float(seg.ndcg.mean()),recall=float(seg.recall.mean())))
        if label=="70/15/15": paired=paired_intervals(frame,10,repeats)
        print(f"{label}: {total} eligible / {total-cold} warm / {cold} cold; alpha={alpha}",flush=True)
    pd.DataFrame(sensitivity).to_csv(out/"sensitivity.csv",index=False)
    pd.DataFrame(paired).to_csv(out/"paired.csv",index=False)
    provenance={"dataset":"movielens_100k","archive_sha256":SHA256,"seed":SEED,
        "split_protocols":splits,"paired_bootstrap_repeats":repeats,
        "versions":{"python":platform.python_version(),**{p:version(p) for p in ("numpy","pandas","scipy","scikit-learn","joblib")}},
        "warning":"Exploratory sensitivity and paired intervals; no multiplicity correction or independent claim of superiority."}
    (out/"robustness.json").write_text(json.dumps(provenance,indent=2)+"\n")
    return provenance

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,default=ROOT/"data"/"ml-100k.zip")
    p.add_argument("--output-dir",type=Path,default=ROOT/"artifacts"/"robustness")
    p.add_argument("--bootstrap",type=int,default=2000)
    args=p.parse_args()
    if args.bootstrap<1:p.error("positive bootstrap required")
    run(args.output_dir,args.archive,args.bootstrap)
