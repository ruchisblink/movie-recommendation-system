# Content-Based Movie Recommendation System

**Author:** Pasupula Ruchitha Nevas  
**Stack:** Python, Pandas, NumPy, Scikit-learn  
**Dataset:** [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/)

## Overview
A content-based filtering recommendation engine that suggests movies based on
genre similarity using TF-IDF vectorization and cosine similarity, blended with
a popularity-weighted scoring system.

## Features
- TF-IDF vectorization of movie genres (with bigrams)
- Cosine similarity matrix for all movie pairs
- Hybrid scoring: 60% genre similarity + 40% popularity score
- Weighted popularity = 70% avg rating + 30% normalized vote count
- Interactive CLI: enter any movie title to get recommendations
- 3-panel analytics dashboard

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib
python movie_recommender.py
```

## Output
- Console: Top-5 recommendations for 3 demo movies
- Interactive prompt for custom input
- `movie_recommender_output.png`: analytics dashboard

## Key Concepts Used
- TF-IDF Vectorization (Scikit-learn)
- Cosine Similarity (pairwise)
- Hybrid recommendation scoring
- Feature engineering (popularity weighting, MinMaxScaler)