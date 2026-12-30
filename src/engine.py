"""Shared recommendation engine for experiments and the interactive demo."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize as l2_normalize

METHODS = ("popular", "content", "latent", "knn", "hybrid")

@dataclass(frozen=True)
class Config:
    factors: int = 48
    seed: int = 42
    alpha: float = 0.5
    shrinkage: float = 10.0

class Recommender:
    def __init__(self, config=Config()):
        self.config = config

    def fit(self, movies, train):
        if len(movies) < 2 or train.empty:
            raise ValueError("Need at least two catalog items and nonempty training interactions.")
        self.movies = movies.reset_index(drop=True).copy()
        self.ids = self.movies.movieId.to_numpy(dtype=int)
        self.index = {int(mid): i for i,mid in enumerate(self.ids)}
        self.train = train.copy()
        self.histories = {int(uid): group for uid,group in train.groupby("userId")}
        text = []
        for m in self.movies.itertuples():
            tags = [g.replace(" ","_") for g in m.genres]
            text.append(" ".join([m.title, m.overview, m.tagline, " ".join(tags*3),
                " ".join(m.keywords*2), " ".join(m.cast[:5]), " ".join(m.crew[:3])]))
        self.vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words="english",
                                         max_features=50000, sublinear_tf=True)
        try:
            self.features = self.vectorizer.fit_transform(text).tocsr()
        except ValueError:
            self.features = csr_matrix((len(self.ids),1))
        self.users = {uid:i for i,uid in enumerate(sorted(self.histories))}
        agg = train.groupby("movieId").rating.agg(["mean","count"])
        self.global_mean = float(train.rating.mean())
        self.counts = np.array([agg.loc[mid,"count"] if mid in agg.index else 0 for mid in self.ids])
        means = np.array([agg.loc[mid,"mean"] if mid in agg.index else self.global_mean for mid in self.ids])
        self.popularity = (self.counts*means+self.config.shrinkage*self.global_mean)/(self.counts+self.config.shrinkage)
        self.popularity[self.counts == 0] = -np.inf
        r = train.userId.map(self.users).to_numpy()
        c = train.movieId.map(self.index).to_numpy()
        # Raw positive affinity for cosine neighborhoods; residuals for latent factors.
        v = np.clip(train.rating.to_numpy()-3.0,0,None)
        self.item_users = l2_normalize(csr_matrix((v,(c,r)),shape=(len(self.ids),len(self.users))),axis=1)
        residuals = train.rating.to_numpy() - means[c]
        mat = csr_matrix((residuals,(r,c)), shape=(len(self.users),len(self.ids)))
        n = min(self.config.factors, len(self.users)-1,len(self.ids)-1)
        self.user_factors = self.item_factors = None
        if n >= 1 and mat.nnz:
            svd = TruncatedSVD(n_components=n, random_state=self.config.seed)
            self.user_factors = svd.fit_transform(mat)
            self.item_factors = svd.components_
        return self

    def history(self, user_id=None, favorites=()):
        if user_id in self.histories:
            hist = self.histories[user_id]
            h = dict(zip(hist.movieId.astype(int),hist.rating.astype(float)))
        else:
            h = {}
        h.update({int(mid):5.0 for mid in favorites if int(mid) in self.index})
        return h

    @staticmethod
    def _percentiles(scores):
        valid=np.isfinite(scores)
        result=np.zeros(len(scores))
        if valid.any():
            result[valid]=rankdata(np.round(scores[valid],10),method="average")/valid.sum()
        return result

    def _profiles(self, history):
        liked = [(self.index[mid],max(0,rating-3)) for mid,rating in history.items()
                 if mid in self.index and rating>3]
        if not liked:
            return [], np.array([])
        return [p[0] for p in liked],np.array([p[1] for p in liked])

    def scores(self, user_id=None, favorites=(), alpha=None):
        history=self.history(user_id,favorites)
        rows,weights=self._profiles(history)
        n=len(self.ids)
        raw={"popular":self.popularity.copy()}
        cb=np.full(n,-np.inf)
        kn=np.full(n,-np.inf)
        latent=np.full(n,-np.inf)
        if rows:
            profile=csr_matrix(weights.reshape(1,-1)) @ self.features[rows]
            profile=l2_normalize(profile)
            cb=np.asarray((self.features @ profile.T).toarray()).ravel()
            # Weighted mean cosine similarity over positively rated seeds.
            # Sparse weighted profile avoids materializing item-by-item similarity matrix.
            taste=csr_matrix((weights/weights.sum()).reshape(1,-1)) @ self.item_users[rows]
            kn=np.asarray((self.item_users @ taste.T).toarray()).ravel()
            kn[self.counts==0]=-np.inf
        if user_id in self.users and self.user_factors is not None:
            latent=self.user_factors[self.users[user_id]] @ self.item_factors + np.where(np.isfinite(self.popularity),self.popularity,self.global_mean)
            latent[self.counts==0]=-np.inf
        raw.update(content=cb,latent=latent,knn=kn)
        # Ranking on the same candidate set, excluding all known/favorite items.
        excluded=[self.index[mid] for mid in history if mid in self.index]
        for s in raw.values():
            s[excluded]=-np.inf
        calibrated={k:self._percentiles(s) for k,s in raw.items()}
        a=self.config.alpha if alpha is None else float(alpha)
        if not 0<=a<=1:
            raise ValueError("alpha must be within [0, 1]")
        active=[m for m in ("latent","knn") if np.isfinite(raw[m]).any()]
        collaborative=np.mean([calibrated[m] for m in active],axis=0) if active else np.zeros(n)
        has_content=np.isfinite(cb).any()
        if has_content and active:
            hybrid=(1-a)*calibrated["content"]+a*collaborative
        elif has_content:
            hybrid=calibrated["content"]
        elif active:
            hybrid=collaborative
        else:
            hybrid=calibrated["popular"]
        # Sparse or cold-start cases use popularity as a deterministic fallback.
        raw["hybrid"]=hybrid
        raw["hybrid"][excluded]=-np.inf
        return history,raw,calibrated

    def recommend(self, user_id=None, favorites=(), k=10, method="hybrid", alpha=None):
        if method not in METHODS or k<1:
            raise ValueError("Unknown method or nonpositive k")
        history,raw,calibrated=self.scores(user_id,favorites,alpha)
        score=raw[method].copy()
        # Fallback ranks only if the chosen method has no signal at all.
        if not np.isfinite(score).any():
            score=raw["popular"].copy()
        candidates=np.where(np.isfinite(score))[0]
        order=candidates[np.lexsort((self.ids[candidates],-np.round(score[candidates],10)))][:k]
        favored=[self.movies.iloc[self.index[mid]] for mid,r in history.items() if r>3 and mid in self.index]
        genres={g for m in favored for g in m.genres}
        words={g for m in favored for g in m.keywords}
        out=[]
        for i in order:
            m=self.movies.iloc[i]
            shared=sorted(genres.intersection(m.genres))
            common=sorted(words.intersection(m.keywords))
            reason=[]
            if shared: reason.append("Shared genres: "+", ".join(shared))
            if common: reason.append("Shared themes: "+", ".join(common[:3]))
            if not reason and self.counts[i]>0: reason.append("Supported by training ratings")
            if not reason: reason.append("Catalog content match")
            out.append(dict(movieId=int(m.movieId),title=m.title,year=m.year,
                genres=m.genres,overview=m.overview,poster_path=m.poster_path,
                score=float(score[i]),reason=" · ".join(reason),
                signals={key:float(calibrated[key][i]) for key in ("content","latent","knn","popular")}))
        return out
