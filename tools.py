"""
tools.py

Agent Tools Library for AutoGen + Streamlit app.

Provides callable functions that can be registered in AutoGen agents or used directly
in orchestration pipelines.

Key features:
- Dynamic data querying (BigQuery, DataFrame)
- Forecast generation helper
- Notification simulation (email/slack alerts)
- File utilities (upload, save, etc.)
"""

import os
import pandas as pd
from datetime import datetime
import logging

# import existing helpers
from rag_helper import build_faiss_index, retrieve_similar, answer_from_dataframe
from llm_helper import call_openrouter_llm

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Optional imports (don’t break if missing)
try:
    from google.cloud import bigquery
    BQ_AVAILABLE = True
except Exception:
    BQ_AVAILABLE = False
    logger.warning("BigQuery client not available; using pandas fallback.")


# ---------------- TOOL 1: Query BigQuery ----------------
def query_bigquery(sql: str, project: str = None) -> pd.DataFrame:
    """
    Run a SQL query on BigQuery and return a DataFrame.
    Example:
        df = query_bigquery("SELECT * FROM sales_data.daily_sales LIMIT 10")
    """
    if not BQ_AVAILABLE:
        raise RuntimeError("BigQuery not available in this environment.")
    project = project or os.getenv("GCP_PROJECT_ID")
    client = bigquery.Client(project=project)
    logger.info(f"Running BigQuery: {sql[:80]}...")
    return client.query(sql).to_dataframe()


# ---------------- TOOL 2: Retrieve from DataFrame ----------------
def query_dataframe(df: pd.DataFrame, question: str) -> str:
    """
    Use rag_helper.answer_from_dataframe to get quick, deterministic answers
    from the loaded dataset.
    """
    try:
        return answer_from_dataframe(df, question)
    except Exception as e:
        logger.error(f"DataFrame query failed: {e}")
        return "❌ Could not retrieve from dataset."


# ---------------- TOOL 3: Forecast helper ----------------
def generate_forecast(df: pd.DataFrame, date_col: str = "date", target_col: str = "sales", periods: int = 30):
    """
    Run a quick forecast using Prophet or simple linear trend fallback.
    Returns forecast DataFrame.
    """
    try:
        from prophet import Prophet
        model = Prophet()
        model.fit(df.rename(columns={date_col: "ds", target_col: "y"}))
        future = model.make_future_dataframe(periods=periods)
        forecast = model.predict(future)
        logger.info("Forecast generated successfully.")
        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    except Exception as e:
        logger.warning(f"Forecast fallback: {e}")
        # fallback simple trend
        df = df.sort_values(date_col)
        df["trend"] = df[target_col].rolling(window=5, min_periods=1).mean()
        df["forecast"] = df["trend"] + (df["trend"].diff().fillna(0) * periods / len(df))
        return df[[date_col, target_col, "forecast"]]


# ---------------- TOOL 4: RAG context retrieval ----------------
def get_rag_context(df: pd.DataFrame, query: str, top_k: int = 4):
    """
    Build FAISS index and return relevant text chunks for the query.
    """
    try:
        index, texts = build_faiss_index(df)
        hits = retrieve_similar(query, index, texts, top_k)
        return hits
    except Exception as e:
        logger.error(f"FAISS retrieval failed: {e}")
        return []


# ---------------- TOOL 5: Alert/Notification simulation ----------------
def send_notification(to: str, message: str, channel: str = "email") -> str:
    """
    Simulate sending an alert via email/slack etc.
    """
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    note = f"📩 [{ts}] {channel.upper()} sent to {to}: {message}"
    logger.info(note)
    return note


# ---------------- TOOL 6: LLM reasoning helper ----------------
def llm_reason(query: str, context: str = "") -> str:
    """
    Use OpenRouter LLM to reason or summarize.
    """
    try:
        resp = call_openrouter_llm(query, context)
        return resp if isinstance(resp, str) else str(resp)
    except Exception as e:
        logger.error(f"LLM reasoning failed: {e}")
        return "⚠️ LLM reasoning failed."


# ---------------- TOOL 7: Data upload/save utility ----------------
def save_uploaded_file(uploaded_file, folder: str = "uploaded_data") -> str:
    """
    Save Streamlit-uploaded file to disk and return path.
    """
    if not os.path.exists(folder):
        os.makedirs(folder)
    save_path = os.path.join(folder, uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    logger.info(f"File saved: {save_path}")
    return save_path


# ---------------- TOOL 8: Quick context summary ----------------
def summarize_dataset(df: pd.DataFrame) -> str:
    """
    Give a human-friendly dataset summary.
    """
    summary = f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\nColumns: {', '.join(df.columns[:10])}"
    logger.info("Dataset summary generated.")
    return summary


# ---------------- Registry: export all callable tools ----------------
TOOLS = {
    "query_bigquery": query_bigquery,
    "query_dataframe": query_dataframe,
    "generate_forecast": generate_forecast,
    "get_rag_context": get_rag_context,
    "send_notification": send_notification,
    "llm_reason": llm_reason,
    "save_uploaded_file": save_uploaded_file,
    "summarize_dataset": summarize_dataset,
}
