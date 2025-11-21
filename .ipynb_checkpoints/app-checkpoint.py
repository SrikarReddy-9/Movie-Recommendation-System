import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load data and compute similarity
# -----------------------------
@st.cache_data
def load_data():
    ratings_df = pd.read_csv(
        "data/u.data", 
        sep="\t", 
        names=["user_id","item_id","rating","timestamp"], 
        encoding="latin-1"
    )
    movies = pd.read_csv("data/movie_id_titles.csv", encoding="latin-1")
    data = pd.merge(ratings_df, movies, left_on="item_id", right_on="movie_id")
    
    # User-item matrix
    moviemat = data.pivot_table(index="user_id", columns="title", values="rating")
    user_item_matrix = moviemat.fillna(0)
    
    # Cosine similarity between movies
    cosine_sim = cosine_similarity(user_item_matrix.T)
    cosine_sim_df = pd.DataFrame(cosine_sim, index=user_item_matrix.columns, columns=user_item_matrix.columns)
    
    return ratings_df, movies, data, moviemat, user_item_matrix, cosine_sim_df

# -----------------------------
# Train SVD model
# -----------------------------
@st.cache_resource
def train_svd(user_item_matrix, n_components=50):
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    U = svd.fit_transform(user_item_matrix.values)
    V = svd.components_
    pred_matrix = np.dot(U, V)
    return pred_matrix

# -----------------------------
# Load data and model
# -----------------------------
ratings_df, movies, data_df, moviemat, user_item_matrix, cosine_sim_df = load_data()
pred_matrix = train_svd(user_item_matrix)

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("🎬 Movie Recommender System (No Surprise)")

mode = st.sidebar.selectbox("Choose mode", ["Similar Movies (Cosine)", "Recommend for User (SVD)"])

# -----------------------------
# Similar Movies Mode
# -----------------------------
if mode == "Similar Movies (Cosine)":
    movie = st.sidebar.selectbox("Choose a movie", sorted(moviemat.columns.tolist()))
    topn = st.sidebar.slider("Top N", 5, 20, 10)
    if st.sidebar.button("Show similar"):
        if movie in cosine_sim_df.columns:
            res = cosine_sim_df[movie].sort_values(ascending=False)[1:topn+1]
            st.write(f"Top {topn} movies similar to **{movie}**:")
            for title, score in res.items():
                st.write(f"- {title} (score: {score:.3f})")
        else:
            st.write("Movie not found.")

# -----------------------------
# Recommend for User Mode
# -----------------------------
elif mode == "Recommend for User (SVD)":
    user_id = st.sidebar.number_input(
        "User ID", 
        min_value=int(ratings_df.user_id.min()), 
        max_value=int(ratings_df.user_id.max()), 
        value=1
    )
    topn = st.sidebar.slider("Top N", 5, 20, 10)
    
    if st.sidebar.button("Recommend"):
        # Movies already rated by user
        rated = set(ratings_df[ratings_df.user_id==user_id]["item_id"])
        
        preds = []
        for idx, title in enumerate(user_item_matrix.columns):
            # Map title back to movie_id
            movie_row = movies[movies["title"]==title]
            if movie_row.empty:
                continue
            iid = movie_row["movie_id"].values[0]
            if iid not in rated:
                preds.append((title, pred_matrix[user_id-1, idx]))
        
        preds.sort(key=lambda x: x[1], reverse=True)
        
        st.write(f"Top {topn} recommendations for user **{user_id}**:")
        for title, score in preds[:topn]:
            st.write(f"- {title} (predicted score: {score:.2f})")
