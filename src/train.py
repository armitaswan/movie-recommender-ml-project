"""Train and evaluate using the same immutable chronological split."""
import argparse
import json
from pathlib import Path
import joblib
from .datasets import ROOT, load_dataset
from .experiment import run

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--demo",action="store_true",help="Run against the fictional bundled dataset")
    group.add_argument("--movielens",action="store_true",help="Download and evaluate the fixed MovieLens 100K research dataset")
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data")
    parser.add_argument("--output-dir",type=Path,default=None)
    parser.add_argument("--k",nargs="+",type=int,default=[5,10])
    parser.add_argument("--bootstrap",type=int,default=300)
    args=parser.parse_args()
    if min(args.k)<1 or args.bootstrap<1: parser.error("positive k and bootstrap required")
    out=args.output_dir or ROOT/"artifacts"/("demo" if args.demo else "movielens100k" if args.movielens else "real")
    if args.movielens:
        from .movielens import load_movielens,SHA256
        movies,ratings=load_movielens(args.data_dir/"ml-100k.zip")
    else:
        movies,ratings=load_dataset(args.data_dir,args.demo)
    source="synthetic_demo" if args.demo else "movielens_100k" if args.movielens else "user_supplied_dataset"
    model,report,summary=run(movies,ratings,out,source,tuple(sorted(set(args.k))),args.bootstrap)
    if args.movielens:
        report["archive_sha256"]=SHA256
        (out/"run.json").write_text(json.dumps(report,indent=2)+"\n")
    joblib.dump({"model":model,"alpha":report["alpha"],"dataset":report["dataset"]},out/"model.joblib")
    print(summary[summary.metric=="ndcg"].to_string(index=False))
    print("Artifacts:",out)

if __name__=="__main__":
    main()
