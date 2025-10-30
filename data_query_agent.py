# data_query_agent.py
"""
Robust Data Query Agent for deterministic pandas lookups.

Functions:
- normalize_columns(df)
- detect_key_columns(df)
- parse_query_filters(query, df)
- perform_direct_lookup(df, query)
- rebuild_faiss_index_for_df(df)  # thin wrapper to ensure embeddings are created row-wise
- ensure_faiss_for_df(df, force_rebuild=False)
"""

import re
from typing import Dict, Any, Optional, Tuple, List
import pandas as pd
import numpy as np
from dateutil import parser as dateparser
from dateutil.relativedelta import relativedelta
from difflib import get_close_matches
import os

# Import your rag helper to (re)build faiss
try:
    from rag_helper import build_faiss_index
except Exception:
    build_faiss_index = None

# ---------------- utils ----------------
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    col_map = {c: c.strip() for c in df.columns}
    df.rename(columns=col_map, inplace=True)
    return df

def detect_key_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Auto-detect common columns: date, store, dept, sales/revenue/amount."""
    cols = [c for c in df.columns]
    lower = {c: c.lower() for c in cols}
    def find(terms):
        for c, lc in lower.items():
            if any(t in lc for t in terms):
                return c
        return None

    date_col = find(["date", "day", "ds", "timestamp", "time"])
    store_col = find(["store", "shop", "location", "outlet", "branch"])
    dept_col = find(["dept", "department", "category", "cat", "segment"])
    sales_col = find(["sales", "revenue", "amount", "total", "y", "qty", "quantity"])

    return {"date": date_col, "store": store_col, "dept": dept_col, "sales": sales_col}

# ---------------- parsing filters ----------------
def _parse_dates_from_query(q: str) -> Tuple[Optional[pd.Timestamp], Optional[pd.Timestamp]]:
    """
    Return (start, end). If single date found, start=end=date.
    Also supports simple relative phrases: 'last month', 'last week'.
    """
    q_lower = q.lower()
    # explicit yyyy-mm-dd or yyyy/mm/dd or dd-mm-yy
    date_re = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2})", q)
    if date_re:
        d = dateparser.parse(date_re.group(1))
        return pd.Timestamp(d.date()), pd.Timestamp(d.date())

    # look for dd-mm-yy style like 23-01-01
    date_re2 = re.search(r"(\d{2}-\d{2}-\d{2,4})", q)
    if date_re2:
        try:
            d = dateparser.parse(date_re2.group(1))
            return pd.Timestamp(d.date()), pd.Timestamp(d.date())
        except Exception:
            pass

    # relative phrases
    today = pd.Timestamp.now().normalize()
    if "last month" in q_lower:
        start = (today - relativedelta(months=1)).replace(day=1)
        end = (start + relativedelta(months=1)) - pd.Timedelta(days=1)
        return start, end
    if "last week" in q_lower:
        start = today - pd.Timedelta(days=today.weekday() + 7)
        end = start + pd.Timedelta(days=6)
        return start, end

    return None, None

def _fuzzy_match_value(series: pd.Series, target: str, cutoff: float = 0.6) -> Optional[str]:
    """Try to match user value to actual values in a column using difflib."""
    if series.dropna().empty:
        return None
    candidates = [str(x) for x in series.dropna().unique()]
    target = str(target).strip().lower()
    # exact containment first
    for c in candidates:
        if target == c.lower():
            return c
    for c in candidates:
        if target in c.lower():
            return c
    matches = get_close_matches(target, candidates, n=1, cutoff=cutoff)
    return matches[0] if matches else None

def parse_query_filters(query: str, df: pd.DataFrame) -> Dict[str, Any]:
    """
    Returns filters dict and an 'operation' (distinct/aggregate/filter) helpful hints.
    Example output:
      {"filters": {"store": "Store_02", "dept": "Clothing", "date_from":..., "date_to":...},
       "op": "aggregate", "agg": "sum"}
    """
    q = query.lower()
    keys = detect_key_columns(df)
    flt = {}
    # dates
    start, end = _parse_dates_from_query(query)
    if start is not None:
        flt["date_from"] = start
        flt["date_to"] = end

    # detect store-like tokens
    if keys["store"]:
        # find tokens like store_02 or store 02 or store 2 etc.
        m = re.search(r"store[_\s-]*([0-9a-zA-Z]+)", q)
        if m:
            candidate = m.group(1)
            matched = _fuzzy_match_value(df[keys["store"]], candidate)
            if matched:
                flt["store"] = matched

    # department
    if keys["dept"]:
        m2 = re.search(r"(dept|department|category|cat)[_\s-]*([0-9a-zA-Z]+)", q)
        if m2:
            candidate = m2.group(2)
            matched = _fuzzy_match_value(df[keys["dept"]], candidate)
            if matched:
                flt["dept"] = matched
        else:
            # try to detect department words like 'clothing', 'electronics'
            for val in df[keys["dept"]].dropna().astype(str).unique():
                if val.lower() in q:
                    flt["dept"] = val
                    break

    # distinct/list detection
    if any(k in q for k in ["list of", "distinct", "unique", "show all", "names of", "which stores"]):
        return {"filters": flt, "op": "list"}

    # aggregation detection
    if any(k in q for k in ["total", "sum", "average", "mean", "by store", "group by", "top", "highest", "lowest"]):
        # detect aggregation target (sales column ideally)
        agg = None
        if keys["sales"]:
            agg = keys["sales"]
        return {"filters": flt, "op": "aggregate", "agg": agg}

    # filter default
    return {"filters": flt, "op": "filter"}

# ---------------- perform the direct lookup ----------------
def perform_direct_lookup(df: pd.DataFrame, query: str) -> Dict[str, Any]:
    """
    Try robust deterministic answers using pandas.
    Returns dict: {"found": bool, "answer": str, "meta": {...}}
    """
    if df is None or df.empty:
        return {"found": False, "answer": None, "meta": {"reason": "empty_df"}}

    df = normalize_columns(df)
    keys = detect_key_columns(df)
    parsed = parse_query_filters(query, df)
    op = parsed.get("op")
    filters = parsed.get("filters", {})

    # Apply date filter if present
    working = df.copy()
    if keys["date"] and "date_from" in filters:
        try:
            working[keys["date"]] = pd.to_datetime(working[keys["date"]], errors="coerce")
            dfmask = (working[keys["date"]] >= pd.to_datetime(filters["date_from"])) & (working[keys["date"]] <= pd.to_datetime(filters["date_to"]))
            working = working[dfmask]
        except Exception:
            pass

    # Apply store/dept filters
    if keys["store"] and "store" in filters:
        working = working[working[keys["store"]].astype(str).str.lower() == str(filters["store"]).lower()]
    if keys["dept"] and "dept" in filters:
        working = working[working[keys["dept"]].astype(str).str.lower() == str(filters["dept"]).lower()]

    # handle op: list
    if op == "list":
        # find which categorical the user likely asked for
        if "store" in query.lower() and keys["store"]:
            vals = sorted(working[keys["store"]].dropna().astype(str).unique().tolist())
            return {"found": True, "answer": f"🧾 Unique stores ({len(vals)}): {', '.join(vals[:200])}", "meta": {"op": "list", "col": keys["store"]}}
        if "dept" in query.lower() or "category" in query.lower() and keys["dept"]:
            vals = sorted(working[keys["dept"]].dropna().astype(str).unique().tolist())
            return {"found": True, "answer": f"🧾 Unique departments ({len(vals)}): {', '.join(vals[:200])}", "meta": {"op": "list", "col": keys["dept"]}}
        # fallback to top categorical
        cats = working.select_dtypes(include=["object"]).columns.tolist()
        if cats:
            vals = sorted(working[cats[0]].dropna().astype(str).unique().tolist())
            return {"found": True, "answer": f"🧾 Unique {cats[0]} ({len(vals)}): {', '.join(vals[:200])}", "meta": {"op": "list", "col": cats[0]}}

    # handle op: aggregate
    if op == "aggregate":
        aggcol = parsed.get("agg") or keys["sales"]
        if aggcol and aggcol in working.columns:
            # group by store if present, else dept, else overall
            group = keys["store"] or keys["dept"]
            if group and group in working.columns:
                out = working.groupby(group)[aggcol].sum().reset_index().sort_values(aggcol, ascending=False)
                preview = out.head(10).to_string(index=False)
                return {"found": True, "answer": f"📊 Aggregation result (top rows):\n{preview}", "meta": {"op": "aggregate", "agg": aggcol, "group": group}}
            else:
                total = working[aggcol].sum()
                return {"found": True, "answer": f"📊 Total {aggcol}: {total:.2f} (rows: {len(working)})", "meta": {"op": "aggregate", "agg": aggcol}}

    # handle op: filter (specific lookup)
    if op == "filter":
        if len(working) > 0:
            # if sales column present, give sum & count; else give sample rows
            if keys["sales"] and keys["sales"] in working.columns:
                total = working[keys["sales"]].sum()
                cnt = len(working)
                return {"found": True, "answer": f"📊 Found {cnt} rows. Sum({keys['sales']}) = {total:.2f}", "meta": {"op": "filter", "rows": cnt}}
            else:
                sample = working.head(10).to_string(index=False)
                return {"found": True, "answer": f"✅ Found {len(working)} rows. Sample:\n{sample}", "meta": {"op": "filter", "rows": len(working)}}

    # No deterministic answer
    return {"found": False, "answer": None, "meta": {"op": op}}

# ---------------- FAISS helpers ----------------
def rebuild_faiss_index_for_df(df: pd.DataFrame, text_cols: Optional[List[str]] = None):
    """
    Create a FAISS index using row-wise text (all text columns concatenated).
    Returns index, texts (list of strings).
    """
    if build_faiss_index is None:
        raise RuntimeError("rag_helper.build_faiss_index not available")
    # make a copy and build a textual row representation
    df2 = df.copy()
    if text_cols:
        df_text = df2[text_cols].fillna("").astype(str).agg(" | ".join, axis=1).tolist()
    else:
        # prefer object/string columns
        tcols = df2.select_dtypes(include=["object"]).columns.tolist()
        if not tcols:
            tcols = df2.columns.tolist()
        df_text = df2[tcols].fillna("").astype(str).agg(" | ".join, axis=1).tolist()

    # Build DF-like object for the legacy build_faiss_index
    # If your build_faiss_index accepts a dataframe, prefer to modify its logic to take row-wise texts.
    return build_faiss_index(df2, text_cols=None)

def ensure_faiss_for_df(df: pd.DataFrame, force_rebuild: bool = False):
    """
    Wrapper to (re)build and return index, texts. Call on upload.
    """
    idx, texts = rebuild_faiss_index_for_df(df)
    return idx, texts


# ---------------- Quick test ----------------
if __name__ == "__main__":
    # Basic local sanity test (dev only)
    df = pd.DataFrame({
        "date": ["2023-10-10", "2023-10-10", "2023-09-01"],
        "store": ["Store_02", "Store_02", "Store_03"],
        "dept": ["Clothing", "Clothing", "Groceries"],
        "sales": [100, 150, 200],
    })
    q = "What was the sales for store_02 and department clothing on 2023-10-10?"
    print(perform_direct_lookup(df, q))
