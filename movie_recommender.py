# ============================================================
# PROJECT: Content-Based Movie Recommendation System
# Author  : Pasupula Ruchitha Nevas
# Dataset : MovieLens ml-latest-small (GroupLens)
# Stack   : Pandas, NumPy, Scikit-learn (TF-IDF, Cosine Similarity)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("📥 Loading MovieLens dataset...")

MOVIES_URL  = "https://files.grouplens.org/datasets/movielens/ml-latest-small/movies.csv"
RATINGS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small/ratings.csv"

try:
    movies  = pd.read_csv(MOVIES_URL)
    ratings = pd.read_csv(RATINGS_URL)
    print(f"✅ Movies : {len(movies):,} | Ratings : {len(ratings):,}")
except Exception:
    print("⚠️  Network unavailable — using bundled sample data")
    movies_data = """movieId,title,genres
1,Toy Story (1995),Adventure|Animation|Children|Comedy|Fantasy
2,Jumanji (1995),Adventure|Children|Fantasy
3,Grumpier Old Men (1995),Comedy|Romance
4,Waiting to Exhale (1995),Comedy|Drama|Romance
5,Father of the Bride Part II (1995),Comedy
6,Heat (1995),Action|Crime|Thriller
7,Sabrina (1995),Comedy|Romance
8,Tom and Huck (1995),Adventure|Children
9,Sudden Death (1995),Action
10,GoldenEye (1995),Action|Adventure|Thriller
11,American President The (1995),Comedy|Drama|Romance
12,Dracula Dead and Loving It (1995),Comedy|Horror
13,Balto (1995),Adventure|Animation|Children
14,Nixon (1995),Drama
15,Cutthroat Island (1995),Action|Adventure|Romance
16,Casino (1995),Crime|Drama
17,Sense and Sensibility (1995),Drama|Romance
18,Four Rooms (1995),Comedy|Thriller
19,Ace Ventura When Nature Calls (1995),Comedy
20,Money Train (1995),Action|Comedy|Crime|Drama|Thriller"""
    ratings_data = """userId,movieId,rating,timestamp
1,1,4.0,964982703
1,3,4.0,964981247
1,6,4.0,964982224
1,10,4.0,964982400
2,1,5.0,964981247
2,6,3.0,964982303
2,10,4.5,964983815
3,2,4.0,964982400
3,4,3.0,964981200
3,8,4.5,964983600"""
    from io import StringIO
    movies  = pd.read_csv(StringIO(movies_data))
    ratings = pd.read_csv(StringIO(ratings_data))

# ─────────────────────────────────────────────
# 2. CLEAN & PREPARE
# ─────────────────────────────────────────────
print("\n🔧 Preprocessing...")

# Extract year from title
movies["year"] = movies["title"].str.extract(r'\((\d{4})\)').astype(float)
movies["clean_title"] = movies["title"].str.replace(r'\s*\(\d{4}\)', '', regex=True).str.strip()

# Clean genres — replace pipe with space so TF-IDF treats each as a word
movies["genres_clean"] = movies["genres"].str.replace("|", " ", regex=False)
movies["genres_clean"] = movies["genres_clean"].str.replace("-", "", regex=False)  # Sci-Fi → SciFi

# ─────────────────────────────────────────────
# 3. COMPUTE AVERAGE RATINGS & POPULARITY
# ─────────────────────────────────────────────

# Weighted rating: only include movies with >= 10 ratings
rating_stats = ratings.groupby("movieId").agg(
    avg_rating   = ("rating", "mean"),
    rating_count = ("rating", "count")
).reset_index()

MIN_RATINGS = max(10, int(rating_stats["rating_count"].quantile(0.25)))
popular = rating_stats[rating_stats["rating_count"] >= MIN_RATINGS].copy()

# Merge with movies
movies = movies.merge(popular, on="movieId", how="left")
movies["avg_rating"]   = movies["avg_rating"].fillna(0)
movies["rating_count"] = movies["rating_count"].fillna(0)

# Normalise rating count for scoring
scaler = MinMaxScaler()
movies["norm_count"] = scaler.fit_transform(movies[["rating_count"]])

# Popularity score = 70% avg_rating + 30% normalised count
movies["popularity_score"] = 0.7 * movies["avg_rating"] + 0.3 * movies["norm_count"] * 5

print(f"   Movies with ratings : {(movies['rating_count'] > 0).sum()}")
print(f"   Avg rating overall  : {movies[movies['avg_rating']>0]['avg_rating'].mean():.2f}")

# ─────────────────────────────────────────────
# 4. TF-IDF VECTORISATION ON GENRES
# ─────────────────────────────────────────────
print("\n🔢 Building TF-IDF genre matrix...")

tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
tfidf_matrix = tfidf.fit_transform(movies["genres_clean"])

print(f"   TF-IDF matrix shape : {tfidf_matrix.shape}")
print(f"   Vocabulary size     : {len(tfidf.vocabulary_)}")

# ─────────────────────────────────────────────
# 5. COSINE SIMILARITY MATRIX
# ─────────────────────────────────────────────
print("⚙️  Computing cosine similarity...")

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Map movie title → index for fast lookup
title_to_idx = pd.Series(movies.index, index=movies["clean_title"].str.lower())

print(f"   Similarity matrix   : {cosine_sim.shape}")

# ─────────────────────────────────────────────
# 6. RECOMMENDATION FUNCTION
# ─────────────────────────────────────────────

def get_recommendations(movie_title: str, top_n: int = 10) -> pd.DataFrame:
    """
    Returns top_n movie recommendations based on genre similarity
    combined with popularity score.
    
    Parameters
    ----------
    movie_title : str  — exact or partial movie title (case-insensitive)
    top_n       : int  — number of recommendations to return
    """
    query = movie_title.lower().strip()

    # Fuzzy match: find closest title
    matches = [t for t in title_to_idx.index if query in t]
    if not matches:
        print(f"❌ '{movie_title}' not found. Try a different title.")
        return pd.DataFrame()

    matched_title = matches[0]
    idx = title_to_idx[matched_title]
    if isinstance(idx, pd.Series):
        idx = idx.iloc[0]

    # Get similarity scores for all movies against selected movie
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort by similarity (descending), skip the movie itself
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [(i, s) for i, s in sim_scores if i != idx]

    # Get top candidates (3× top_n to re-rank by popularity)
    top_indices = [i for i, _ in sim_scores[:top_n * 3]]
    top_sims    = {i: s for i, s in sim_scores[:top_n * 3]}

    candidates = movies.iloc[top_indices].copy()
    candidates["similarity"] = candidates.index.map(top_sims)

    # Normalise similarity to 0–1 (already is, but make explicit)
    # Blend: 60% genre similarity + 40% popularity
    candidates["final_score"] = (
        0.6 * candidates["similarity"] +
        0.4 * (candidates["popularity_score"] / 5)  # normalise to 0-1
    )

    result = candidates.sort_values("final_score", ascending=False).head(top_n)

    return result[["clean_title", "year", "genres", "avg_rating",
                   "rating_count", "similarity", "final_score"]].reset_index(drop=True)


# ─────────────────────────────────────────────
# 7. DEMO RECOMMENDATIONS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("🎬  MOVIE RECOMMENDATION SYSTEM — DEMO")
print("=" * 60)

DEMO_MOVIES = ["Toy Story", "Heat", "Jumanji"]

all_results = {}
for movie in DEMO_MOVIES:
    print(f"\n🔍 Movies similar to: '{movie}'")
    print("-" * 55)
    recs = get_recommendations(movie, top_n=5)
    if not recs.empty:
        all_results[movie] = recs
        display = recs[["clean_title", "genres", "avg_rating", "similarity"]].copy()
        display.columns = ["Title", "Genres", "Avg Rating", "Similarity"]
        display["Similarity"] = display["Similarity"].apply(lambda x: f"{x:.3f}")
        display["Avg Rating"] = display["Avg Rating"].apply(lambda x: f"{x:.2f}" if x > 0 else "N/A")
        print(display.to_string(index=False))

# ─────────────────────────────────────────────
# 8. VISUALISATIONS
# ─────────────────────────────────────────────
print("\n\n📊 Generating charts...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Movie Recommendation System — Analysis Dashboard",
             fontsize=15, fontweight="bold")

# ── Chart 1: Genre Distribution in Dataset ───────────────────────────
ax1 = axes[0]
all_genres = movies["genres"].str.split("|").explode()
genre_counts = all_genres.value_counts().head(12)
colors1 = plt.cm.Set3(np.linspace(0, 1, len(genre_counts)))
bars = ax1.barh(genre_counts.index, genre_counts.values, color=colors1)
ax1.set_title("Top 12 Genres in Dataset", fontweight="bold")
ax1.set_xlabel("Number of Movies")
for bar, val in zip(bars, genre_counts.values):
    ax1.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
             str(val), va="center", fontsize=8)
ax1.invert_yaxis()
ax1.grid(axis="x", alpha=0.3)

# ── Chart 2: Rating Distribution ─────────────────────────────────────
ax2 = axes[1]
rated = movies[movies["avg_rating"] > 0]["avg_rating"]
ax2.hist(rated, bins=20, color="#457B9D", edgecolor="white", alpha=0.85)
ax2.axvline(rated.mean(), color="#E63946", linewidth=2, linestyle="--",
            label=f"Mean: {rated.mean():.2f}")
ax2.axvline(rated.median(), color="#2A9D8F", linewidth=2, linestyle="--",
            label=f"Median: {rated.median():.2f}")
ax2.set_title("Distribution of Average Movie Ratings", fontweight="bold")
ax2.set_xlabel("Average Rating")
ax2.set_ylabel("Number of Movies")
ax2.legend()
ax2.grid(alpha=0.3)

# ── Chart 3: Similarity scores for a demo recommendation ─────────────
ax3 = axes[2]
if "Toy Story" in all_results and not all_results["Toy Story"].empty:
    demo_df = all_results["Toy Story"]
    titles  = [t[:20] + "…" if len(t) > 20 else t for t in demo_df["clean_title"]]
    colors3 = plt.cm.Blues(np.linspace(0.4, 0.85, len(demo_df)))
    b = ax3.barh(titles[::-1], demo_df["similarity"].values[::-1], color=colors3)
    ax3.set_title("Genre Similarity Scores\n(Recommendations for 'Toy Story')", fontweight="bold")
    ax3.set_xlabel("Cosine Similarity Score")
    for bar, val in zip(b, demo_df["similarity"].values[::-1]):
        ax3.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
                 f"{val:.3f}", va="center", fontsize=9)
    ax3.set_xlim(0, 1.1)
    ax3.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.savefig("movie_recommender_output.png", dpi=150, bbox_inches="tight")
print("   Saved: movie_recommender_output.png")
plt.close()

# ─────────────────────────────────────────────
# 9. INTERACTIVE INPUT (Run standalone)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("🎬  TRY IT YOURSELF")
print("=" * 60)
user_input = input("Enter a movie title (or press Enter to skip): ").strip()
if user_input:
    recs = get_recommendations(user_input, top_n=8)
    if not recs.empty:
        print(f"\nTop recommendations for '{user_input}':")
        print(recs[["clean_title", "genres", "avg_rating", "similarity"]].to_string(index=False))
else:
    print("Skipped interactive input.")

print("\n✅ Recommendation system complete!")