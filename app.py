import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Shopper Spectrum", layout="wide")

# ---------- Load models ----------
@st.cache_resource
def load_models():
    kmeans = joblib.load("rfm_kmeans.pkl")
    scaler = joblib.load("rfm_scaler.pkl")
    return kmeans, scaler

kmeans, scaler = load_models()

# ---------- Build similarity inside app ----------
@st.cache_resource
def build_similarity(data_path="online_retail.csv"):
    df = pd.read_csv(data_path)

    # Keep only what we need
    df = df[["CustomerID", "Description", "Quantity"]].dropna()

    # Customer–Product Matrix
    pivot = df.pivot_table(
        index="CustomerID",
        columns="Description",
        values="Quantity",
        fill_value=0
    )

    # Cosine similarity between products
    sim = cosine_similarity(pivot.T)
    sim_df = pd.DataFrame(sim, index=pivot.columns, columns=pivot.columns)

    # Normalize case once
    sim_df.index = sim_df.index.str.upper()
    sim_df.columns = sim_df.columns.str.upper()

    return sim_df

sim_df = build_similarity()

# ---------- Sidebar ----------
st.sidebar.title("Menu")
page = st.sidebar.radio("Navigate", ["Recommendation", "Clustering"])

# ---------- Recommendation Page ----------
if page == "Recommendation":
    st.title("Product Recommender")
    product = st.text_input("Enter Product Name")

    def recommend(product, sim_df, n=5):
        product = product.strip().upper()
        if product not in sim_df:
            return []
        scores = sim_df[product].sort_values(ascending=False)
        return list(scores[1:n+1].index)

    if st.button("Get Recommendations"):
        recs = recommend(product, sim_df)
        if not recs:
            st.warning("Product not found. Try copying the exact name from the dataset.")
        else:
            st.subheader("Recommended Products")
            cols = st.columns(5)
            for i, rec in enumerate(recs):
                with cols[i]:
                    st.success(rec)

# ---------- Clustering Page ----------
if page == "Clustering":
    st.title("Customer Segmentation")

    rec = st.number_input("Recency (days since last purchase)", min_value=0)
    freq = st.number_input("Frequency (number of purchases)", min_value=0)
    mon = st.number_input("Monetary (total spend)", min_value=0.0)

    if st.button("Predict Cluster"):
        X = scaler.transform([[rec, freq, mon]])
        cluster = int(kmeans.predict(X)[0])

        # You are using 5 clusters (confirmed earlier)
        label_map = {
            0: "Occasional",
            1: "At-Risk",
            2: "High-Value",
            3: "Regular",
            4: "New / Emerging"
        }
        st.success(f"This customer belongs to: {label_map.get(cluster, 'Unknown')}")
