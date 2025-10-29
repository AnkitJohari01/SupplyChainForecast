# chat_interface.py

import re
import pandas as pd
import numpy as np
import json
import traceback
import os
from openai import OpenAI
from rag_helper import build_faiss_index, retrieve_similar

# ------------------------------------------------------------------
# Optional AutoGen import
# ------------------------------------------------------------------
autogen_available = False
AssistantAgent = None
try:
    import autogen
    from autogen import AssistantAgent
    autogen_available = True
except Exception:
    autogen_available = False

# ------------------------------------------------------------------
# API Key setup
# ------------------------------------------------------------------
API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")

# ------------------------------------------------------------------
# Utility: extract clean text from any response (AutoGen / OpenAI)
# ------------------------------------------------------------------
def extract_autogen_text(resp):
    """Extract meaningful text from AutoGen or OpenAI responses."""
    try:
        if resp is None:
            return ""
        if isinstance(resp, str):
            return resp.strip()

        # AutoGen RunResponse
        if hasattr(resp, "output_text") and resp.output_text:
            return resp.output_text.strip()
        if hasattr(resp, "content") and isinstance(resp.content, str):
            return resp.content.strip()
        if hasattr(resp, "message") and isinstance(resp.message, dict):
            msg = resp.message
            for k in ("content", "text"):
                if k in msg and isinstance(msg[k], str):
                    return msg[k].strip()

        # Dictionaries
        if isinstance(resp, dict):
            for k in ("output", "content", "text", "message"):
                if k in resp and isinstance(resp[k], str):
                    return resp[k].strip()

        # Lists
        if isinstance(resp, list):
            return " ".join([str(x) for x in resp])

        # Fallback
        return str(resp).strip()
    except Exception:
        return str(resp)

# ------------------------------------------------------------------
# Try direct lookup for simple date-store queries
# ------------------------------------------------------------------
def try_direct_lookup(df, query):
    """Handle direct store/date/sales queries without LLM."""
    try:
        store_match = re.search(r"store[_\s-]*([0-9a-zA-Z]+)", query, re.IGNORECASE)
        dept_match = re.search(r"depart(?:ment)?[_\s-]*([a-zA-Z0-9]+)", query, re.IGNORECASE)
        date_match = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2})", query)
        if not date_match:
            return None

        date_val = pd.to_datetime(date_match.group(1), errors="coerce")
        if date_val is pd.NaT:
            return None

        df_copy = df.copy()
        store_col = next((c for c in df_copy.columns if "store" in c.lower()), None)
        dept_col = next((c for c in df_copy.columns if "dept" in c.lower() or "category" in c.lower()), None)
        date_col = next((c for c in df_copy.columns if "date" in c.lower() or "ds" in c.lower()), None)
        sales_col = next((c for c in df_copy.columns if any(x in c.lower() for x in ["sales", "revenue", "amount"])), None)

        if not all([store_col, date_col, sales_col]):
            return None

        df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors="coerce")
        df_copy = df_copy.dropna(subset=[date_col])

        store_query = store_match.group(1).lower().replace("_", "").replace("-", "") if store_match else None
        dept_query = dept_match.group(1).lower().replace("_", "").replace("-", "") if dept_match else None

        filtered = df_copy[df_copy[date_col] == date_val]

        if store_query:
            filtered = filtered[df_copy[store_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True).str.contains(store_query, na=False)]
        if dept_query and dept_col:
            filtered = filtered[df_copy[dept_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True).str.contains(dept_query, na=False)]

        if not filtered.empty:
            total_sales = filtered[sales_col].sum()
            store_name = store_match.group(1).upper() if store_match else "All Stores"
            dept_name = dept_match.group(1).capitalize() if dept_match else "All Departments"
            return f"📊 On {date_val.date()}, total {sales_col} for **{dept_name}** in **{store_name}** was **{total_sales:.2f}** ({len(filtered)} records)."
    except Exception:
        pass
    return None

# ------------------------------------------------------------------
# Main chat function
# ------------------------------------------------------------------
def chat_with_data(df, query, index=None, texts=None):
    """Main chat handler for dataset-based Q&A."""

    # Step 1️⃣ Direct lookup (fast path)
    try:
        ans = try_direct_lookup(df, query)
        if ans:
            return ans
    except Exception:
        pass

    # Step 2️⃣ Prepare RAG context
    summary = f"The dataset contains {df.shape[0]} rows and {df.shape[1]} columns. Columns: {', '.join(df.columns)}"
    context_chunks = []
    if index is not None and texts is not None:
        try:
            context_chunks = retrieve_similar(query, index, texts)
        except Exception:
            context_chunks = []
    context = summary + "\n\n" + "\n\n".join(context_chunks[:5])

    # Step 3️⃣ AutoGen Integration
    if autogen_available:
        try:
            system_prompt = (
                "You are a professional business data analyst. Use only the dataset context provided. "
                "If the requested information cannot be derived from the dataset, respond exactly with: NOT_IN_DATASET."
            )
            user_prompt = f"Dataset context:\n{context}\n\nUser question:\n{query}"

            if AssistantAgent:
                agent = AssistantAgent(name="smart-data-agent", system_message=system_prompt)
                resp = agent.run(user_prompt)
            else:
                resp = autogen.run(system_prompt + "\n\n" + user_prompt)

            # 🧹 Force clean the response
            text = extract_autogen_text(resp)
            if not isinstance(text, str) or "RunResponse" in str(text) or str(text).startswith("<autogen"):
                for attr in ["output_text", "content", "output", "message"]:
                    val = getattr(resp, attr, None)
                    if val:
                        text = json.dumps(val, indent=2) if isinstance(val, (list, dict)) else str(val)
                        break
                else:
                    text = json.dumps(getattr(resp, "__dict__", str(resp)), indent=2)

            text = re.sub(r"<autogen\.io\.run_response\.RunResponse object at .*?>", "", str(text)).strip()
            return text or "❌ No valid answer generated."
        except Exception as e:
            print("⚠️ AutoGen failed, falling back to LLM:", e)

    # Step 4️⃣ OpenRouter / LLM fallback
    if API_KEY:
        try:
            client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=API_KEY)
            system_prompt = (
                "You are a professional business data analyst. Use only the dataset context. "
                "If the requested information cannot be derived from the dataset, respond exactly with: NOT_IN_DATASET."
            )
            user_prompt = f"Dataset context:\n{context}\n\nUser question:\n{query}"

            resp = client.chat.completions.create(
                model="meta-llama/llama-3.1-8b-instruct",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=400,
                temperature=0.0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f"❌ LLM fallback failed: {e}"

    # Step 5️⃣ Nothing worked
    return "❌ No valid method to answer the question."
