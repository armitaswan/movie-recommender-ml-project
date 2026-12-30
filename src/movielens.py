"""Download and load the fixed MovieLens 100K research benchmark.

The source archive is never committed or redistributed. Review the license inside
the official archive before use. No demographic files are loaded.
"""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from hashlib import sha256
import re
import pandas as pd
from .datasets import ROOT,normalize

URL="https://files.grouplens.org/datasets/movielens/ml-100k.zip"
SHA256="50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
GENRES=["Unknown","Action","Adventure","Animation","Children's","Comedy","Crime",
        "Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery",
        "Romance","Sci-Fi","Thriller","War","Western"]

def load_movielens(archive=ROOT/"data"/"ml-100k.zip"):
    archive=Path(archive)
    if not archive.exists():
        archive.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(URL,timeout=60) as response:
            data=response.read()
        if sha256(data).hexdigest()!=SHA256:
            raise ValueError("Unexpected MovieLens archive checksum")
        archive.write_bytes(data)
    if sha256(archive.read_bytes()).hexdigest()!=SHA256:
        raise ValueError("Unexpected MovieLens archive checksum")
    with ZipFile(archive) as z:
        with z.open("ml-100k/u.data") as f:
            ratings=pd.read_csv(f,sep="\t",header=None,names=["userId","movieId","rating","timestamp"])
        with z.open("ml-100k/u.item") as f:
            item=pd.read_csv(f,sep="|",header=None,encoding="latin-1",
                             names=["movieId","title","release_date","video_date","imdb_url",*GENRES])
    movie_rows=[]
    for row in item.to_dict("records"):
        title=str(row["title"])
        match=re.search(r"\((\d{4})\)\s*$",title)
        year=match.group(1) if match else ""
        if match: title=title[:match.start()].strip()
        movie_rows.append({"movieId":row["movieId"],"title":title,"year":year,
            "genres":[g for g in GENRES if row[g]==1 and g!="Unknown"]})
    return normalize(pd.DataFrame(movie_rows),ratings)
