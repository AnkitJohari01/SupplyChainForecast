# import os
# import json
# import traceback
# import numpy as np
# import faiss
# import requests
# from tqdm import tqdm
# from sentence_transformers import SentenceTransformer
# import hashlib
# import pickle

# # ----------------------------------------------------------------------
# # Configurations
# # ----------------------------------------------------------------------
# API_KEY = os.getenv("OPENROUTER_API_KEY")
# BASE_URL = "https://openrouter.ai/api/v1/embeddings"
# HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

# # Local fallback
# _local_embedder = SentenceTransformer("all-MiniLM-L6-v2")
# EMBED_DIM = 384
# CACHE_DIR = "faiss_cache"
# os.makedirs(CACHE_DIR, exist_ok=True)


# # ----------------------------------------------------------------------
# # Embedding Fetcher (Hybrid: OpenRouter + Local fallback)
# # ----------------------------------------------------------------------
# def get_embeddings(texts, model="thenlper/gte-large"):
#     if isinstance(texts, str):
#         texts = [texts]

#     try:
#         payload = {"model": model, "input": texts}
#         response = requests.post(BASE_URL, headers=HEADERS, json=payload, timeout=40)

#         # Some OpenRouter models respond with HTML (bad key or rate limit)
#         if not response.ok or not response.text.startswith("{"):
#             raise ValueError(f"Invalid or empty response: {response.status_code} {response.text[:100]}")

#         data = response.json()
#         if "data" not in data:
#             raise ValueError("Unexpected response format from OpenRouter")

#         embeddings = [item["embedding"] for item in data["data"]]
#         arr = np.array(embeddings, dtype="float32")
#         if arr.ndim == 1:
#             arr = arr.reshape(1, -1)
#         print("✅ Using OpenRouter embeddings (fast GPU).")
#         return arr

#     except Exception as e:
#         print("⚠️ OpenRouter embedding fetch failed — switching to local fallback.")
#         print("Reason:", e)
#         traceback.print_exc()

#         # Local fallback
#         vectors = _local_embedder.encode(list(texts), show_progress_bar=False)
#         arr = np.array(vectors, dtype="float32")
#         if arr.ndim == 1:
#             arr = arr.reshape(1, -1)
#         print("✅ Local fallback embeddings used successfully.")
#         return arr


# # ----------------------------------------------------------------------
# # Helper: Hash the DataFrame
# # ----------------------------------------------------------------------
# def _hash_dataframe(df):
#     import pandas as pd
#     df_copy = df.copy().fillna("").astype(str)
#     data_bytes = df_copy.to_csv(index=False).encode("utf-8")
#     return hashlib.md5(data_bytes).hexdigest()


# # ----------------------------------------------------------------------
# # FAISS Builder with Smart Caching
# # ----------------------------------------------------------------------
# def build_faiss_index(df, text_cols=None):
#     data_hash = _hash_dataframe(df)
#     faiss_path = os.path.join(CACHE_DIR, f"{data_hash}.faiss")
#     text_path = os.path.join(CACHE_DIR, f"{data_hash}_texts.pkl")

#     # Try loading cached index
#     if os.path.exists(faiss_path) and os.path.exists(text_path):
#         try:
#             index = faiss.read_index(faiss_path)
#             with open(text_path, "rb") as f:
#                 texts = pickle.load(f)
#             print(f"✅ Loaded cached FAISS index ({len(texts)} entries)")
#             return index, texts
#         except:
#             print("⚠️ Cache load failed — rebuilding index...")

#     # Build new index
#     if text_cols:
#         texts = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
#     else:
#         text_cols = df.select_dtypes(include=["object"]).columns.tolist()
#         texts = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()

#     print(f"🔹 Building FAISS index for {len(texts)} entries...")

#     vectors = []
#     batch_size = 64
#     for i in tqdm(range(0, len(texts), batch_size), desc="Embedding texts"):
#         batch = texts[i:i + batch_size]
#         vecs = get_embeddings(batch)
#         vectors.append(vecs)

#     vectors = np.vstack(vectors).astype("float32")
#     index = faiss.IndexFlatL2(vectors.shape[1])
#     index.add(vectors)

#     # Cache results
#     faiss.write_index(index, faiss_path)
#     with open(text_path, "wb") as f:
#         pickle.dump(texts, f)

#     print(f"✅ FAISS index built and cached ({vectors.shape[0]} vectors)")
#     return index, texts


# # ----------------------------------------------------------------------
# # Similarity Search
# # ----------------------------------------------------------------------
# def retrieve_similar(query, index, texts, top_k=3):
#     if index is None or texts is None:
#         return []
#     qvec = get_embeddings([query]).astype("float32")
#     D, I = index.search(qvec, top_k)
#     hits = [texts[i] for i in I[0] if 0 <= i < len(texts)]
#     return hits






















import os
import json
import re
import traceback
import numpy as np
import faiss
import requests
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import hashlib
import pickle
import pandas as pd

# ----------------------------------------------------------------------
# Configurations
# ----------------------------------------------------------------------
API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1/embeddings"
HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

# Local fallback embedder
_local_embedder = SentenceTransformer("all-MiniLM-L6-v2")
EMBED_DIM = 384
CACHE_DIR = "faiss_cache"
os.makedirs(CACHE_DIR, exist_ok=True)


# ----------------------------------------------------------------------
# Embedding Fetcher (Hybrid)
# ----------------------------------------------------------------------
def get_embeddings(texts, model="thenlper/gte-large"):
    if isinstance(texts, str):
        texts = [texts]

    try:
        payload = {"model": model, "input": texts}
        response = requests.post(BASE_URL, headers=HEADERS, json=payload, timeout=40)
        if not response.ok or not response.text.startswith("{"):
            raise ValueError(f"Invalid response: {response.status_code}")

        data = response.json()
        embeddings = [item["embedding"] for item in data.get("data", [])]
        arr = np.array(embeddings, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        print("✅ Using OpenRouter embeddings (GPU).")
        return arr

    except Exception as e:
        print("⚠️ OpenRouter failed — using local embeddings.")
        vectors = _local_embedder.encode(list(texts), show_progress_bar=False)
        arr = np.array(vectors, dtype="float32")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        print("✅ Local embeddings used successfully.")
        return arr


# ----------------------------------------------------------------------
# Hash helper for caching
# ----------------------------------------------------------------------
def _hash_dataframe(df):
    df_copy = df.copy().fillna("").astype(str)
    data_bytes = df_copy.to_csv(index=False).encode("utf-8")
    return hashlib.md5(data_bytes).hexdigest()


# ----------------------------------------------------------------------
# FAISS Index Builder
# ----------------------------------------------------------------------
def build_faiss_index(df, text_cols=None):
    data_hash = _hash_dataframe(df)
    faiss_path = os.path.join(CACHE_DIR, f"{data_hash}.faiss")
    text_path = os.path.join(CACHE_DIR, f"{data_hash}_texts.pkl")

    if os.path.exists(faiss_path) and os.path.exists(text_path):
        try:
            index = faiss.read_index(faiss_path)
            with open(text_path, "rb") as f:
                texts = pickle.load(f)
            print(f"✅ Loaded cached FAISS index ({len(texts)} entries)")
            return index, texts
        except:
            print("⚠️ Cache load failed — rebuilding...")

    # Build new index
    if text_cols:
        texts = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
    else:
        text_cols = df.select_dtypes(include=["object"]).columns.tolist()
        texts = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()

    print(f"🔹 Building FAISS index for {len(texts)} entries...")

    vectors = []
    batch_size = 64
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding texts"):
        batch = texts[i:i + batch_size]
        vecs = get_embeddings(batch)
        vectors.append(vecs)

    vectors = np.vstack(vectors).astype("float32")
    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, faiss_path)
    with open(text_path, "wb") as f:
        pickle.dump(texts, f)

    print(f"✅ FAISS index built and cached ({vectors.shape[0]} vectors)")
    return index, texts


# ----------------------------------------------------------------------
# Similarity Search
# ----------------------------------------------------------------------
def retrieve_similar(query, index, texts, top_k=3):
    if index is None or texts is None:
        return []
    qvec = get_embeddings([query]).astype("float32")
    D, I = index.search(qvec, top_k)
    hits = [texts[i] for i in I[0] if 0 <= i < len(texts)]
    return hits


# ----------------------------------------------------------------------
# 🔍 Query Parser (Dynamic Filter Extraction)
# ----------------------------------------------------------------------
def parse_query(question, df_columns):
    filters = {}
    metric = None

    # Detect store
    store_match = re.search(r"store\s*(\d+)", question, re.I)
    if store_match:
        filters["store_nbr"] = int(store_match.group(1))

    # Detect department
    dept_match = re.search(r"dept(?:artment)?\s*(\d+)", question, re.I)
    if dept_match:
        filters["dept_nbr"] = int(dept_match.group(1))

    # Detect date
    date_match = re.search(r"\d{4}-\d{2}-\d{2}", question)
    if date_match:
        filters["date"] = date_match.group(0)

    # Detect metric (sales / revenue / demand)
    if any(word in question.lower() for word in ["sales", "revenue", "amount", "total"]):
        metric = "sales"
    elif "demand" in question.lower():
        metric = "demand"

    # Filter only existing columns
    filters = {k: v for k, v in filters.items() if k in df_columns}

    return filters, metric


# ----------------------------------------------------------------------
# 💡 Local Data Answering Logic
# ----------------------------------------------------------------------
def answer_from_dataframe(df, question):
    filters, metric = parse_query(question, df.columns)
    query_df = df.copy()

    # Apply filters dynamically
    for col, val in filters.items():
        query_df = query_df[query_df[col].astype(str) == str(val)]

    # Decide what to answer
    if metric and metric in df.columns:
        total = query_df[metric].sum()
        details = ", ".join([f"{k}={v}" for k, v in filters.items()]) or "All records"
        return f"📊 For {details}, total {metric} = {total:,.2f} (Records: {len(query_df)})"

    elif len(filters) > 0 and len(query_df) > 0:
        return f"✅ Found {len(query_df)} matching records for filters: {filters}"

    else:
        return None  # Let RAG handle contextual queries


# ----------------------------------------------------------------------
# 🧠 Smart Query Router (AutoGen-friendly)
# ----------------------------------------------------------------------
def handle_query_autogen(question, df, index=None, texts=None):
    """
    Smart router: first tries to answer directly from dataframe.
    If not relevant or filters not found, falls back to FAISS (RAG).
    """

    try:
        direct_answer = answer_from_dataframe(df, question)
        if direct_answer:
            return direct_answer

        # fallback to RAG
        if index and texts:
            related = retrieve_similar(question, index, texts)
            context = "\n".join(related)
            return f"🤖 Context-based insight:\n{context[:1000]}"

        return "❌ I couldn't find relevant data for that query."

    except Exception as e:
        print("❌ Error handling query:", e)
        traceback.print_exc()
        return f"⚠️ Error: {e}"





