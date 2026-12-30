"""Dataset normalization and deterministic synthetic demo data."""
from pathlib import Path
import ast
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def names(value):
    """Accept parquet arrays, lists and CSV Python/JSON literals."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return [part.strip() for part in value.split("|") if part.strip()]
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(v.get("name", "") if isinstance(v, dict) else v).strip()
                for v in value if v is not None and str(v).strip()]
    return []

def normalize(movies, ratings):
    movies = movies.copy()
    ratings = ratings.copy()
    movies["movieId"] = pd.to_numeric(movies["movieId"], errors="coerce")
    movies = movies.dropna(subset=["movieId"]).drop_duplicates("movieId")
    movies["movieId"] = movies["movieId"].astype(int)
    for col in ("title", "overview", "tagline", "poster_path"):
        if col not in movies:
            movies[col] = ""
        movies[col] = movies[col].fillna("").astype(str)
    for col in ("genres", "keywords", "cast", "crew"):
        movies[col] = movies[col].map(names) if col in movies else [[] for _ in range(len(movies))]
    if "year" not in movies:
        movies["year"] = ""
    movies["year"] = movies["year"].fillna("").astype(str)
    for col in ("userId", "movieId", "rating"):
        ratings[col] = pd.to_numeric(ratings[col], errors="coerce")
    if pd.api.types.is_numeric_dtype(ratings["timestamp"]):
        ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s", utc=True, errors="coerce")
    else:
        ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], utc=True, errors="coerce")
    ratings = ratings.dropna(subset=["userId", "movieId", "rating", "timestamp"])
    ratings = ratings[ratings["rating"].between(0.5, 5) & ratings["movieId"].isin(movies["movieId"])]
    ratings[["userId", "movieId"]] = ratings[["userId", "movieId"]].astype(int)
    ratings = ratings.sort_values(["timestamp", "userId", "movieId"], kind="stable")
    # Retain first interaction per user-item; later updates must not rewrite earlier history.
    ratings = ratings.drop_duplicates(["userId", "movieId"], keep="first").reset_index(drop=True)
    return movies.reset_index(drop=True), ratings

def load_dataset(data_dir=ROOT / "data", demo=False):
    if demo:
        return demo_dataset()
    data_dir = Path(data_dir)
    return normalize(pd.read_parquet(data_dir / "movies_joined.parquet"),
                     pd.read_parquet(data_dir / "ratings.parquet"))

# Entirely fictional titles, descriptions and interaction histories; no real user data.
GROUPS = [
 ("Science Fiction", "Thriller", "space, discovery, isolation", [
 ("Signal from Europa", "A radio astronomer detects a pattern beneath an icy moon."),
 ("The Quiet Orbit", "A lone engineer repairs a failing station during an eclipse."),
 ("Gravity Garden", "Botanists cultivate a fragile habitat on a wandering asteroid."),
 ("Echo Chamber", "A pilot receives messages from a possible future."),
 ("Last Transmission", "A crew follows a mysterious beacon beyond known space."),
 ("A Sky Without Stars", "Two researchers investigate a region where light disappears.")]),
 ("Mystery", "Drama", "secrets, investigation, memory", [
 ("The Seventh Letter", "An archivist follows a trail of letters through a fogbound city."),
 ("Glass Harbour", "A detective uncovers conflicting stories at a coastal town."),
 ("Room 19", "A hotel clerk reconstructs the movements of a missing guest."),
 ("The Silent Witness", "A photographer notices a clue hidden in old negatives."),
 ("Paper Moons", "A librarian discovers a code in donated books."),
 ("Midnight Ledger", "An accountant traces an unusual transaction to a deeper mystery.")]),
 ("Drama", "Romance", "relationships, art, family", [
 ("Apricot Season", "Two childhood friends reunite during a summer harvest."),
 ("Letters to November", "A musician and a translator exchange letters across continents."),
 ("A Map of Small Things", "A cartographer returns home to reconnect with her family."),
 ("The Blue Apartment", "Neighbors share a staircase and unexpected new friendships."),
 ("Sunday in Lisbon", "An artist finds a new perspective during a brief city visit."),
 ("The Last Rehearsal", "A pianist and an actor confront a shared past.")]),
 ("Adventure", "Fantasy", "journey, myths, nature", [
 ("Orchard of Winds", "A young explorer follows a trail of mythical wind spirits."),
 ("The Amber Compass", "A sailor travels between floating islands seeking a lost compass."),
 ("Forest of Lanterns", "A village guardian restores light to an enchanted forest."),
 ("River of Giants", "Two travelers navigate a valley shaped by ancient giants."),
 ("The Moon Weaver", "A weaver repairs a magical tapestry that controls the seasons."),
 ("Beyond the Copper Gate", "An unlikely team crosses a gate into an unfamiliar kingdom.")]),
 ("Comedy", "Family", "friendship, community, humor", [
 ("One More Toast", "A chaotic reunion turns into an unexpected neighborhood celebration."),
 ("The Backup Plan", "Three friends launch a business with spectacularly awkward results."),
 ("Half a Sandwich", "A lunch mix-up sends an office into cheerful confusion."),
 ("The Cat Committee", "Neighbors compete to run a surprisingly political pet club."),
 ("Weekend Detour", "A family road trip takes a series of comic wrong turns."),
 ("Please Hold", "A call-center worker helps a stranger through a very strange day.")]),
 ("Documentary", "History", "culture, craft, exploration", [
 ("Cities in Clay", "Artisans reveal how everyday ceramics preserve local history."),
 ("The Listening Earth", "Field recordists explore natural soundscapes and changing habitats."),
 ("Threads of Time", "Weavers demonstrate textile traditions across generations."),
 ("Under the Observatory", "Historians trace the tools astronomers used to chart the sky."),
 ("A Century of Steps", "A community preserves its dance and oral histories."),
 ("The Shape of Waterways", "Researchers follow rivers through centuries of human settlement.")]),
]
def demo_dataset(seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for group, (g1, g2, keywords, entries) in enumerate(GROUPS):
        for j, (title, overview) in enumerate(entries):
            rows.append(dict(movieId=group*6+j+1, title=title, overview=overview,
                genres=[g1,g2], keywords=keywords.split(", "), cast=[], crew=[],
                year=str(2013+(group*3+j)%13), poster_path="", tagline=""))
    movies = pd.DataFrame(rows)
    ratings = []
    for user in range(1, 121):
        affinity = rng.uniform(.1,.9, len(GROUPS))
        affinity[rng.integers(0,len(GROUPS))] += 1.4
        sampling = np.repeat(affinity, 6)
        selected = rng.choice(np.arange(1,37), size=22, replace=False, p=sampling/sampling.sum())
        for i, mid in enumerate(selected):
            group = (mid-1)//6
            score = np.clip(np.round((2.3+affinity[group]+rng.normal(0,.65))*2)/2,.5,5)
            ratings.append(dict(userId=user,movieId=int(mid),rating=float(score),
                timestamp=int(1704067200+i*86400*3+rng.integers(0,86400*2))))
    return normalize(movies,pd.DataFrame(ratings))
