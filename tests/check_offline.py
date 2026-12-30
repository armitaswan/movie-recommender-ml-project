"""Optional parity check for the static demo (requires Node.js)."""
import json
import re
import subprocess
from src.datasets import ROOT,demo_dataset
from src.engine import Recommender,METHODS
from src.experiment import temporal_split,tune_alpha

def main():
    movies,ratings=demo_dataset(); train,val,_=temporal_split(ratings)
    model=Recommender().fit(movies,train)
    alpha,_=tune_alpha(model,val)
    html=(ROOT/"demo"/"index.html").read_text()
    payload=re.search(r"const OFFLINE_DATA=(.*?);\n",html).group(1)
    stub=(ROOT/"app"/"static"/"offline.js").read_text()
    requests=[dict(favorites=f,user_id=u,method=m,k=8,alpha=a)
              for f,u in [([],None),([1,2],None),([7,13],1),([],8)]
              for m in METHODS for a in [0,.5,1]]
    python=[ [x["movieId"] for x in model.recommend(r["user_id"],r["favorites"],r["k"],r["method"],r["alpha"])] for r in requests]
    code="const OFFLINE_DATA="+payload+";\n"+stub+"\nconsole.log(JSON.stringify("+json.dumps(requests)+".map(r=>offlineRequest('/api/recommend',{body:JSON.stringify(r)}).results.map(m=>m.movieId))));"
    actual=json.loads(subprocess.check_output(["node","-"],input=code,text=True))
    mismatches=[(r,a,b) for r,a,b in zip(requests,python,actual) if a!=b]
    if mismatches:
        raise AssertionError(str(mismatches[:3]))
    print(f"{len(requests)} browser-model ranking parity checks passed.")
if __name__=="__main__":main()
