import os
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Semantic Search Kutipan Motivasi", page_icon="🔎", layout="wide")
st.title("🔎 Semantic Search – Kutipan Motivasi")
st.caption("Pencarian kutipan motivasi dan kehidupan berdasarkan kedekatan representasi vektor.")

DATA_PATH = os.getenv("DATA_PATH", "dataset_kutipan_motivasi_final.csv")
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_NAME)

@st.cache_data
def load_data(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    for col in ["doc_id","title","content","author","tags","url"]:
        if col not in df.columns:
            df[col] = ""
    df = df.fillna("")
    return df

@st.cache_resource
def encode_documents(texts_tuple):
    model = load_model()
    return model.encode(list(texts_tuple), convert_to_numpy=True, normalize_embeddings=True)

if not os.path.exists(DATA_PATH):
    st.error(f"Dataset tidak ditemukan: {DATA_PATH}. Letakkan CSV final di folder yang sama dengan app.py.")
    st.stop()

df = load_data(DATA_PATH)
if df.empty:
    st.error("Dataset kosong.")
    st.stop()

model = load_model()
texts = tuple(df["content"].astype(str).tolist())
embeddings = encode_documents(texts)

st.sidebar.header("Informasi koleksi")
st.sidebar.metric("Jumlah dokumen", len(df))
st.sidebar.write("Model:", MODEL_NAME)
st.sidebar.write("Metode: Sentence Transformers + Cosine Similarity")

query = st.text_input("Masukkan kata, kalimat, atau maksud pencarian", placeholder="Contoh: kutipan tentang kegagalan yang mengajarkan kita untuk terus mencoba")
top_k = st.slider("Jumlah hasil", min_value=5, max_value=min(20, len(df)), value=min(5, len(df)))

if st.button("Cari", type="primary") and query.strip():
    q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores = (q_emb @ embeddings.T).ravel()
    order = np.argsort(scores)[::-1][:top_k]
    st.subheader(f"{len(order)} hasil teratas")
    for rank, idx in enumerate(order, start=1):
        row = df.iloc[int(idx)]
        with st.container(border=True):
            st.markdown(f"**{rank}. {row['title']}**")
            st.caption(f"ID: {row['doc_id']} · Penulis: {row['author']} · Cosine similarity: {scores[idx]:.4f}")
            st.write(row["content"])
            if row["tags"]:
                st.caption("Tag: " + str(row["tags"]))
            if row["url"]:
                st.markdown(f"[Sumber]({row['url']})")
elif not query.strip():
    st.info("Masukkan query untuk memulai pencarian.")
