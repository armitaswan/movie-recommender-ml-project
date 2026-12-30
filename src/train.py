"""Train and evaluate using the same immutable chronological split."""
import argparse
from pathlib import Path
import joblib
from .datasets import ROOT, load_dataset
from .experiment import run

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo",action="store_true",help="Run against the fictional bundled dataset")
    parser.add_argument("--data-dir",type=Path,default=ROOT/"data")
    parser.add_argument("--output-dir",type=Path,default=None)
    parser.add_argument("--k",nargs="+",type=int,default=[5,10])
    parser.add_argument("--bootstrap",type=int,default=300)
    args=parser.parse_args()
    if min(args.k)<1 or args.bootstrap<1: parser.error("positive k and bootstrap required")
    out=args.output_dir or ROOT/"artifacts"/("demo" if args.demo else "real")
    movies,ratings=load_dataset(args.data_dir,args.demo)
    model,report,summary=run(movies,ratings,out,"synthetic_demo" if args.demo else "user_supplied_dataset",tuple(sorted(set(args.k))),args.bootstrap)
    joblib.dump({"model":model,"alpha":report["alpha"],"dataset":report["dataset"]},out/"model.joblib")
    print(summary[summary.metric=="ndcg"].to_string(index=False))
    print("Artifacts:",out)

if __name__=="__main__":
    main()
