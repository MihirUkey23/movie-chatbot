import streamlit as st
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------- LOAD DATA ----------
movies = pd.read_csv("movies.csv")

movies["combined_text"] = movies["genre"] + " " + movies["description"]


# ---------- TF-IDF ----------
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(movies["combined_text"])


# ---------- RECOMMENDATION LOGIC ----------
def build_user_profile(liked_movies):
    indices = movies[movies["title"].isin(liked_movies)].index
    if len(indices) == 0:
        return None
    return np.mean(tfidf_matrix[indices].toarray(), axis=0)


def recommend_movies(liked_movies, top_n=5):
    user_vector = build_user_profile(liked_movies)
    if user_vector is None:
        return []

    similarity_scores = cosine_similarity(
        [user_vector], tfidf_matrix
    )[0]

    ranked_movies = sorted(
        enumerate(similarity_scores),
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []
    for idx, _ in ranked_movies:
        title = movies.iloc[idx]["title"]
        if title not in liked_movies:
            recommendations.append(title)
        if len(recommendations) == top_n:
            break

    return recommendations


# ---------- STREAMLIT UI ----------
st.title("🎬 AI Movie Recommendation Chatbot")

st.write("Enter movies you liked, separated by commas.")

user_input = st.text_input("Example: Inception, Interstellar")

if st.button("Recommend"):
    liked_movies = [m.strip() for m in user_input.split(",")]
    results = recommend_movies(liked_movies)

    if results:
        st.subheader("Recommended Movies:")
        for movie in results:
            st.write("👉", movie)
    else:
        st.warning("No recommendations found. Try different movies.")
