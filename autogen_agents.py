"""
autogen_agents.py - Smart intent-aware AutoGen integration

✅ Detects query intent (list, aggregation, filter)
✅ Handles simple pandas queries locally
✅ Falls back to RAG + LLM when reasoning is required
"""

import os
import json
import re
import logging
import traceback
from typing import Any, Dict, List, Tuple, Optional
import pandas as pd

from data_query_agent import perform_direct_lookup, ensure_faiss_for_df
from rag_helper import build_faiss_index, retrieve_similar
from llm_helper import call_openrouter_llm

# logging setup
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# --- Optional AutoGen setup ---
AUTOGEN_AVAILABLE = False
try:
    import autogen
    from autogen import AssistantAgent, UserProxyAgent
    try:
        from autogen.agentchat.contrib.retrieve_user_proxy_agent import RetrieveUserProxyAgent
    except Exception:
        RetrieveUserProxyAgent = None
    AUTOGEN_AVAILABLE = True
    logger.info("✅ AutoGen detected.")
except Exception:
    logger.warning("⚠️ AutoGen not available — using fallback pipeline only.")

try:
    from tools import TOOLS
except Exception:
    TOOLS = {}

# --- Config ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
OPENROUTER_BASE = os.getenv("OPENROUTER_BASE") or "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL") or "meta-llama/llama-3.1-8b-instruct"

_AGENT_CTX = {"assistant": None, "user_proxy": None, "is_ready": False}


# ---------------- Utility ----------------
def extract_text(obj: Any) -> str:
    """Normalize any agent or LLM output into text."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, dict):
        return json.dumps(obj, indent=2)
    if isinstance(obj, (list, tuple)):
        return " ".join(map(str, obj))
    return str(obj)


# ---------------- Intent Detection ----------------
def detect_intent(query: str) -> str:
    """Detect if the query is about listing, aggregation, or filtering."""
    q = query.lower()

    if any(k in q for k in ["list of", "show all", "unique", "distinct", "names of", "stores in"]):
        return "list"

    if any(k in q for k in ["total", "sum", "average", "mean", "by store", "by region", "group by", "top", "highest", "lowest"]):
        return "aggregate"

    if any(k in q for k in ["where", "for store", "on date", "sales for", "sales of", "sales in", "between", "from", "to"]):
        return "filter"

    return "reasoning"


# ---------------- Direct Data Query Logic ----------------
def handle_dataframe_query(df: pd.DataFrame, query: str) -> Optional[str]:
    intent = detect_intent(query)

    if df is None or df.empty:
        return None

    # --- 1️⃣ List of distinct values ---
    if intent == "list":
        for col in df.columns:
            if re.search(rf"{col.lower()}|{col.replace('_', ' ').lower()}", query.lower()):
                values = df[col].dropna().unique().tolist()
                preview = ", ".join(map(str, values[:50]))
                return f"🧾 Found {len(values)} unique {col} values:\n{preview}"
        # fallback: first categorical column
        cat_cols = df.select_dtypes(include=["object"]).columns
        if len(cat_cols):
            col = cat_cols[0]
            values = df[col].dropna().unique().tolist()
            preview = ", ".join(map(str, values[:50]))
            return f"🧾 Found {len(values)} unique {col} values:\n{preview}"

    # --- 2️⃣ Aggregation queries ---
    elif intent == "aggregate":
        agg_cols = [c for c in df.columns if re.search(r"sale|amount|revenue|qty|quantity", c, re.I)]
        group_cols = [c for c in df.columns if re.search(r"store|region|category|product", c, re.I)]
        if agg_cols and group_cols:
            res = df.groupby(group_cols)[agg_cols[0]].sum().reset_index()
            res = res.sort_values(agg_cols[0], ascending=False)
            top_n = min(10, len(res))
            return f"📊 Top {top_n} {group_cols[0]} by {agg_cols[0]}:\n{res.head(top_n).to_string(index=False)}"

    # --- 3️⃣ Filter queries ---
    elif intent == "filter":
        filtered = df.copy()
        for col in df.columns:
            # detect store or region filter
            match = re.search(rf"{col.lower()}[_\s]*([:=]?\s*[A-Za-z0-9_]+)", query.lower())
            if match:
                val = match.group(1).replace("=", "").strip()
                if val in map(str.lower, map(str, df[col].unique())):
                    filtered = filtered[df[col].astype(str).str.lower() == val]
            # detect date filter
            date_match = re.search(r"(\d{4}-\d{2}-\d{2})", query)
            if date_match and "date" in col.lower():
                val = date_match.group(1)
                filtered = filtered[filtered[col].astype(str).str.contains(val)]
        if not filtered.empty:
            sample = filtered.head(10)
            return f"📅 Found {len(filtered)} matching rows:\n{sample.to_string(index=False)}"

    return None


# ---------------- FAISS Context ----------------
def build_agent_context_from_faiss(query, index, texts, top_k=4):
    try:
        hits = retrieve_similar(query, index, texts, top_k)
    except Exception:
        hits = []
    ctx = []
    for i, h in enumerate(hits):
        s = str(h)
        if len(s) > 1000:
            s = s[:1000] + " ..."
        ctx.append(f"[chunk {i+1}]\n{s}")
    return ctx


# ---------------- Main Agent Query ----------------
def run_agent_query(query: str, df=None, index=None, texts=None, top_k=4, timeout_seconds=30):
    meta = {"path": None, "chunks": [], "error": None}

    try:
        # 1️⃣ Smart direct dataframe query (fast path)
        try:
            direct_ans = handle_dataframe_query(df, query)
            if direct_ans:
                meta["path"] = "pandas_direct"
                return direct_ans, meta
        except Exception as e:
            logger.warning(f"Direct query failed: {e}")

        # 2️⃣ Dataframe semantic search
        try:
            ans = perform_direct_lookup(df, query)
            if ans.get("found"):
                meta["path"] = "direct"
                return ans["answer"], meta
        except Exception:
            pass

        # 3️⃣ FAISS context + LLM fallback
        context_text = "\n\n".join(build_agent_context_from_faiss(query, index, texts, top_k))
        llm_resp = call_openrouter_llm(query, context_text, api_key=OPENROUTER_API_KEY)
        meta["path"] = "llm_fallback"
        return extract_text(llm_resp), meta

    except Exception as e:
        meta["error"] = traceback.format_exc()
        return f"❌ Agent pipeline failed: {e}", meta
