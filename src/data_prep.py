"""Convert original Movies Dataset CSV inputs into a deduplicated parquet catalog."""
import argparse
from pathlib import Path
import pandas as pd
from .datasets import ROOT,names,normalize

def prepare(folder):
    folder=Path(folder)
    movies=pd.read_csv(folder/"movies_metadata.csv",low_memory=False)
    credits=pd.read_csv(folder/"credits.csv")
    keywords=pd.read_csv(folder/"keywords.csv")
    links_file=folder/"links.csv"
    ratings_file=folder/"ratings.csv"
    if not ratings_file.exists():
        ratings_file=folder/"ratings_small.csv"
        if (folder/"links_small.csv").exists(): links_file=folder/"links_small.csv"
    links=pd.read_csv(links_file)
    ratings=pd.read_csv(ratings_file)
    for frame in (movies,credits,keywords):
        frame["id"]=pd.to_numeric(frame["id"],errors="coerce")
        frame.dropna(subset=["id"],inplace=True)
        frame.drop_duplicates("id",inplace=True)
    movies["year"]=pd.to_datetime(movies["release_date"],errors="coerce").dt.year.astype("Int64").astype(str).replace("<NA>","")
    movies=movies.merge(credits[["id","cast","crew"]],on="id",how="left").merge(keywords[["id","keywords"]],on="id",how="left")
    links["tmdbId"]=pd.to_numeric(links["tmdbId"],errors="coerce")
    joined=links[["movieId","tmdbId"]].merge(movies,left_on="tmdbId",right_on="id",how="inner")
    joined,ratings=normalize(joined,ratings)
    cols=["movieId","title","overview","tagline","poster_path","genres","keywords","cast","crew","year"]
    joined[cols].to_parquet(folder/"movies_joined.parquet",index=False)
    ratings.to_parquet(folder/"ratings.parquet",index=False)
    print(f"Prepared {len(joined):,} films and {len(ratings):,} interactions")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=ROOT/"data")
    prepare(p.parse_args().data_dir)
