# import re
# import os
# import warnings
# warnings.filterwarnings("ignore", category=FutureWarning)
# warnings.filterwarnings("ignore", category=UserWarning)

# import io, zipfile, gzip, json, chardet, base64
# from io import BytesIO
# from datetime import datetime

# import streamlit as st
# import pandas as pd
# import numpy as np
# from prophet import Prophet
# import plotly.graph_objects as go
# import plotly.io as pio
# from dotenv import load_dotenv
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# # PDF generation
# from reportlab.lib.pagesizes import letter
# from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
# from reportlab.lib.styles import getSampleStyleSheet
# from reportlab.lib import colors

# # PDF/OCR helpers
# import pdfplumber
# from PIL import Image
# import pytesseract

# # --- RAG Helper (FAISS + OpenRouter Embeddings) ---
# from rag_helper import build_faiss_index, retrieve_similar
# from openai import OpenAI

# # Load environment variables
# load_dotenv()
# pio.templates.default = "plotly_white"
# os.environ["AUTOGEN_USE_DOCKER"] = "False"

# # Try importing Autogen
# autogen_available = False
# try:
#     import autogen
#     from autogen import AssistantAgent, UserProxyAgent
#     autogen_available = True
# except Exception:
#     autogen_available = False


# # ---------------- PDF CREATION FUNCTION ----------------
# def create_pdf(store_name, dept_name, forecast_tail, bullets, filename):
#     """Generate a polished PDF forecast summary report."""
#     from datetime import datetime
#     from reportlab.lib.pagesizes import letter
#     from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
#     from reportlab.lib.styles import getSampleStyleSheet
#     from reportlab.lib import colors
#     import pandas as pd

#     styles = getSampleStyleSheet()
#     doc = SimpleDocTemplate(filename, pagesize=letter)
#     content = []

#     # ----- Report Title -----
#     content.append(Paragraph("<b>Sales Forecast Report</b>", styles["Title"]))
#     content.append(Spacer(1, 12))

#     # ----- Timestamp -----
#     content.append(Paragraph(f"<b>Generated on:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
#     content.append(Spacer(1, 12))

#     # ----- Store & Dept -----
#     content.append(Paragraph(f"<b>Store:</b> {store_name}", styles["Normal"]))
#     content.append(Paragraph(f"<b>Department:</b> {dept_name}", styles["Normal"]))
#     content.append(Spacer(1, 12))

#     # ----- Clean Forecast Data -----
#     # Remove time from Date, round off values, rename columns
#     forecast_tail["Date"] = pd.to_datetime(forecast_tail["Date"]).dt.date
#     forecast_tail = forecast_tail.round(0)
#     forecast_tail.columns = ["Date", "Forecast", "Lower Bound", "Upper Bound"]

#     # ----- Forecast Table -----
#     table_data = [forecast_tail.columns.tolist()] + forecast_tail.values.tolist()
#     table = Table(table_data)
#     table.setStyle(TableStyle([
#         ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
#         ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
#         ("ALIGN", (0, 0), (-1, -1), "CENTER"),
#         ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
#     ]))
#     content.append(table)
#     content.append(Spacer(1, 12))

#     # ----- Insights & Alerts -----
#     content.append(Paragraph("<b>Insights & Alerts:</b>", styles["Heading2"]))
#     for b in bullets:
#         content.append(Paragraph(f"• {b}", styles["Normal"]))

#     # ----- Build PDF -----
#     doc.build(content)
#     return filename



# # ---------------- STREAMLIT UI ----------------
# st.set_page_config(page_title="📦 Supply Chain Forecasting + Smart Analyst Bot", layout="wide")
# st.title("📦 Supply Chain Forecasting Dashboard")

# st.markdown("""
# Upload your data to predict demand, spot performance trends, and get clear, actionable insights. With FAISS, RAG, and Llama 3 powering your Smart Analyst Bot, you’ll get smart, real-time recommendations to boost sales and keep your supply chain running smoothly.
# """)


# # ---------- Utility Functions ----------
# def read_any_file(uploaded_file):
#     """Reads multiple file types flexibly."""
#     try:
#         name = uploaded_file.name.lower()
#         if name.endswith(".gz"):
#             with gzip.open(uploaded_file, "rb") as f:
#                 raw = f.read()
#             enc = chardet.detect(raw).get("encoding") or "utf-8"
#             return pd.read_csv(BytesIO(raw), encoding=enc)

#         if name.endswith(".zip"):
#             with zipfile.ZipFile(uploaded_file, "r") as z:
#                 first_file = z.namelist()[0]
#                 with z.open(first_file) as f:
#                     raw = f.read()
#                 enc = chardet.detect(raw).get("encoding") or "utf-8"
#                 return pd.read_csv(BytesIO(raw), encoding=enc)

#         raw = uploaded_file.read()
#         enc = chardet.detect(raw).get("encoding") or "utf-8"
#         uploaded_file.seek(0)

#         if name.endswith(".csv"):
#             return pd.read_csv(uploaded_file, encoding=enc)
#         elif name.endswith((".xls", ".xlsx")):
#             return pd.read_excel(uploaded_file)
#         elif name.endswith(".txt"):
#             return pd.read_csv(uploaded_file, sep=None, engine="python", encoding=enc)
#         elif name.endswith(".json"):
#             uploaded_file.seek(0)
#             return pd.json_normalize(json.load(uploaded_file))
#         elif name.endswith(".pdf"):
#             with pdfplumber.open(uploaded_file) as pdf:
#                 all_tables = []
#                 for page in pdf.pages:
#                     tables = page.extract_tables()
#                     if tables:
#                         for tbl in tables:
#                             df_page = pd.DataFrame(tbl[1:], columns=tbl[0])
#                             all_tables.append(df_page)
#                 if all_tables:
#                     return pd.concat(all_tables, ignore_index=True)
#         else:
#             uploaded_file.seek(0)
#             return pd.read_csv(uploaded_file, encoding=enc)
#     except Exception as e:
#         st.error(f"Error reading file: {e}")
#         return None


# def prepare_data_for_prophet(df):
#     """Automatically detect date and target columns for Prophet and return cleaned ds/y DataFrame."""
#     df = df.copy()
#     df.columns = [c.strip().lower() for c in df.columns]

#     # find a date column
#     date_col = None
#     for col in df.columns:
#         if any(x in col for x in ["date", "time", "ds", "day"]):
#             date_col = col
#             break

#     # find target column (sales)
#     target_col = None
#     for col in df.columns:
#         if any(x in col for x in ["sales", "revenue", "amount", "y", "target", "demand"]):
#             target_col = col
#             break

#     if not date_col or not target_col:
#         return None  # caller will handle error message

#     df = df[[date_col, target_col]].rename(columns={date_col: "ds", target_col: "y"})
#     df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
#     df["y"] = pd.to_numeric(df["y"], errors="coerce")
#     df = df.dropna(subset=["ds"])
#     df["y"] = df["y"].fillna(0)
#     return df


# def generate_forecast(df, periods, freq,):
#     """Train Prophet and generate forecast."""
#     m = Prophet(
#         # changepoint_prior_scale=changepoint_scale,
#         # seasonality_mode=seasonality_mode,
#         daily_seasonality=True,
#         weekly_seasonality=True,
#         yearly_seasonality=True,
#     )
#     m.fit(df)
#     future = m.make_future_dataframe(periods=periods, freq=freq)
#     forecast = m.predict(future)
#     return m, forecast


# def compute_metrics(actual, predicted):
#     """Compute MAE, RMSE, and MAPE."""
#     mae = mean_absolute_error(actual, predicted)
#     rmse = np.sqrt(mean_squared_error(actual, predicted))
#     actual_safe = np.where(actual == 0, np.nan, actual)
#     mape = np.nanmean(np.abs((actual - predicted) / actual_safe)) * 100
#     return mae, rmse, mape


# def generate_summary_alerts(filtered, forecast_tail):
#     """Create smart alerts based on forecast growth."""
#     bullets = []
#     avg_sales = filtered["y"].mean() if len(filtered) > 0 else 0
#     forecast_avg = forecast_tail["Forecast"].mean() if len(forecast_tail) > 0 else 0
#     growth = ((forecast_avg - avg_sales) / avg_sales * 100) if avg_sales else 0
#     if growth > 10:
#         bullets.append("📈 Stock UP: Demand rising significantly.")
#     elif growth > 5:
#         bullets.append("📊 Slight increase in demand; adjust inventory.")
#     elif growth < -10:
#         bullets.append("📉 Reduce stock: Demand dropping sharply.")
#     else:
#         bullets.append("✅ Maintain steady stock levels.")
#     return bullets, growth


# # ---------- Tabs ----------
# tabs = st.tabs(["📂 Upload Data", "📈 Forecast", "💬 Smart Analyst Bot"])

# # --- Upload Data Tab ---
# with tabs[0]:
#     st.markdown("### Step 1: Upload Your Data File")
#     uploaded_file = st.file_uploader("📂 Upload your dataset", type=None)

#     if uploaded_file:
#         df = read_any_file(uploaded_file)
#         if df is not None:
#             # show complete dataset (not just preview)
#             st.subheader("📘 Complete Dataset")
#             st.dataframe(df, height=600)
#             st.session_state.df_raw = df

#             with st.spinner("🔍 Building FAISS vector index for Smart Analyst Bot..."):
#                 try:
#                     index, chunks = build_faiss_index(df)
#                     st.session_state.index = index
#                     st.session_state.chunks = chunks
#                     st.success("✅ FAISS index successfully rebuilt. Bot is now trained on your dataset!")
#                 except Exception as e:
#                     st.error(f"Failed to build FAISS index: {e}")


# # --- Forecast Tab ---
# with tabs[1]:
#     if "df_raw" in st.session_state:
#         df_raw = st.session_state.df_raw.copy()
#         st.markdown("### Step 2: Forecast Settings & Results")

#         # detect candidate store/department columns
#         store_candidates = [c for c in df_raw.columns if any(k in c.lower() for k in ["store", "shop", "location", "branch", "outlet", "zone"])]
#         dept_candidates = [c for c in df_raw.columns if any(k in c.lower() for k in ["dept", "department", "category", "cat", "segment"])]

#         if store_candidates:
#             store_col = store_candidates[0]
#             stores = sorted(df_raw[store_col].astype(str).unique())
#             selected_store = st.selectbox("Select Store (or All)", ["All"] + stores, index=0)
#         else:
#             store_col = None
#             selected_store = "All"

#         if dept_candidates:
#             dept_col = dept_candidates[0]
#             depts = sorted(df_raw[dept_col].astype(str).unique())
#             selected_dept = st.selectbox("Select Department (or All)", ["All"] + depts, index=0)
#         else:
#             dept_col = None
#             selected_dept = "All"

#         filtered = df_raw.copy()
#         if store_col and selected_store != "All":
#             filtered = filtered[filtered[store_col].astype(str) == selected_store]
#         if dept_col and selected_dept != "All":
#             filtered = filtered[filtered[dept_col].astype(str) == selected_dept]

#         st.subheader("🔎 Filtered Dataset")
#         st.dataframe(filtered, height=400)

#         prepared = prepare_data_for_prophet(filtered)
#         if prepared is None:
#             st.error("Could not autodetect date/target columns in the filtered dataset. Make sure date & sales columns exist.")
#         else:
#             with st.expander("⚙️ Prophet Parameters", expanded=False):
#                 freq = st.selectbox("Resample Frequency", ["D", "W", "M"], index=0)
#                 periods = st.slider("Forecast Horizon (days)", 7, 90, 30)
#                 # changepoint_scale = st.slider("Changepoint Scale", 0.01, 0.5, 0.05)
#                 # seasonality_mode = st.selectbox("Seasonality Mode", ["additive", "multiplicative"])

#             df_resampled = prepared.resample(freq, on="ds").sum(numeric_only=True).reset_index()
#             m, forecast = generate_forecast(df_resampled, periods, freq,)
#             forecast_tail = forecast.tail(periods)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
#             forecast_tail.columns = ["Date", "Forecast", "Lower", "Upper"]

#             st.subheader("🔮 Forecast Results")
#             st.dataframe(forecast_tail)

#             try:
#                 recent_actual = df_resampled["y"].iloc[-periods:].values
#                 recent_pred = forecast.tail(periods)["yhat"].values
#                 mae, rmse, mape = compute_metrics(recent_actual, recent_pred)
#             except Exception:
#                 mae = rmse = mape = np.nan

#             st.write("### 📊 Model Performance")
#             c1, c2, c3 = st.columns(3)
#             c1.metric("MAE", f"{mae:.2f}" if not np.isnan(mae) else "N/A")
#             c2.metric("RMSE", f"{rmse:.2f}" if not np.isnan(rmse) else "N/A")
#             c3.metric("MAPE", f"{mape:.2f}%" if not np.isnan(mape) else "N/A")


#             st.markdown("### 📉 Forecast Visualization")
#             fig = go.Figure()
#             fig.add_trace(go.Scatter(x=df_resampled["ds"], y=df_resampled["y"], mode="lines+markers", name="Actual"))
#             fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], mode="lines", name="Forecast"))
#             st.plotly_chart(fig, use_container_width=True)

#             st.write("### 🔍 Prophet Components (Trend, Weekly, Yearly)")
#             try:
#                 comps = m.plot_components(forecast)
#                 st.pyplot(comps)
#             except Exception as e:
#                 st.info(f"Could not display components: {e}")

#             bullets, growth = generate_summary_alerts(df_resampled, forecast_tail)
#             st.metric("Forecast Growth (%)", f"{growth:+.1f}")
#             for b in bullets:
#                 st.info(b)

#             # ✅ PDF Download
#             if st.button("📄 Download Forecast PDF Report"):
#                 store_name = str(selected_store or "Store")
#                 dept_name = str(selected_dept or "Dept")
#                 filename = create_pdf(store_name, dept_name, forecast_tail, bullets, f"{store_name}_{dept_name}_Forecast.pdf")
#                 with open(filename, "rb") as f:
#                     b64 = base64.b64encode(f.read()).decode()
#                 st.markdown(f'<a href="data:application/pdf;base64,{b64}" download="{filename}">📥 Click to Download PDF</a>', unsafe_allow_html=True)

#     else:
#         st.info("Please upload a dataset first in the 'Upload Data' tab.")


# # --- Smart Analyst Bot ---
# with tabs[2]:
#     st.markdown("### 💬 Smart Analyst Bot (RAG + Llama3)")
#     api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")

#     if not api_key:
#         st.error("❌ Please set OPENROUTER_API_KEY or OPENAI_API_KEY in your environment.")
#     else:
#         if "chat_history" not in st.session_state:
#             st.session_state.chat_history = []

#         user_query = st.text_input("Ask anything about your dataset or forecast:")

#         # --- ✅ Helper: Dataset summarizer ---
# def summarize_dataset(df):
#     """Summarize dataset for contextual awareness."""
#     if df is None or df.empty:
#         return "No dataset uploaded."

#     summary_lines = []
#     summary_lines.append(f"The dataset contains **{df.shape[0]} rows** and **{df.shape[1]} columns**.")

#     # List columns with types
#     summary_lines.append("\n**Columns and data types:**")
#     for col in df.columns:
#         summary_lines.append(f"- {col} ({df[col].dtype})")

#     # Detect key columns
#     if any("date" in c.lower() for c in df.columns):
#         date_col = next(c for c in df.columns if "date" in c.lower())
#         try:
#             summary_lines.append(
#                 f"\n**Date range:** {df[date_col].min()} → {df[date_col].max()}"
#             )
#         except Exception:
#             pass

#     # Add top stores/departments if present
#     try:
#         if any("store" in c.lower() for c in df.columns):
#             store_col = next(c for c in df.columns if "store" in c.lower())
#             top_stores = df[store_col].astype(str).value_counts().head(3).index.tolist()
#             summary_lines.append(f"\n**Top Stores:** {', '.join(top_stores)}")

#         if any("dept" in c.lower() or "category" in c.lower() for c in df.columns):
#             dept_col = next(c for c in df.columns if "dept" in c.lower() or "category" in c.lower())
#             top_depts = df[dept_col].astype(str).value_counts().head(3).index.tolist()
#             summary_lines.append(f"**Top Departments/Categories:** {', '.join(top_depts)}")
#     except Exception:
#         pass

#     # Mention if there’s sales or revenue
#     if any("sales" in c.lower() or "revenue" in c.lower() for c in df.columns):
#         summary_lines.append("\nIt appears to track **sales or revenue** across stores and departments over time.")

#     return "\n".join(summary_lines)


# # --- ✅ Smart direct lookup for exact queries ---
# def try_direct_lookup(df, query):
#     store_match = re.search(r"store[_\s-]*([0-9a-zA-Z]+)", query, re.IGNORECASE)
#     dept_match = re.search(r"depart(?:ment)?[_\s-]*([a-zA-Z0-9]+)", query, re.IGNORECASE)
#     date_match = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2})", query)

#     if not date_match:
#         return None

#     date_val = pd.to_datetime(date_match.group(1), errors="coerce")
#     if date_val is pd.NaT:
#         return None

#     df_copy = df.copy()
#     store_col = next((c for c in df_copy.columns if "store" in c.lower()), None)
#     dept_col = next((c for c in df_copy.columns if "dept" in c.lower() or "department" in c.lower()), None)
#     date_col = next((c for c in df_copy.columns if "date" in c.lower() or "ds" in c.lower()), None)
#     sales_col = next((c for c in df_copy.columns if "sales" in c.lower() or "amount" in c.lower() or "revenue" in c.lower()), None)

#     if not (store_col and dept_col and date_col and sales_col):
#         return None

#     df_copy[store_col] = df_copy[store_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True)
#     df_copy[dept_col] = df_copy[dept_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True)
#     df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors="coerce")

#     store_query = store_match.group(1).lower().replace("_", "").replace("-", "") if store_match else None
#     dept_query = dept_match.group(1).lower().replace("_", "").replace("-", "") if dept_match else None

#     filtered = df_copy[df_copy[date_col] == date_val]

#     if store_query:
#         filtered = filtered[filtered[store_col].str.contains(store_query, na=False)]
#     if dept_query:
#         filtered = filtered[filtered[dept_col].str.contains(dept_query, na=False)]

#     if not filtered.empty:
#         val = filtered[sales_col].sum()
#         store_name = store_match.group(1).upper() if store_match else "All Stores"
#         dept_name = dept_match.group(1).capitalize() if dept_match else "All Departments"
#         return f"📊 On {date_val.date()}, total sales for **{dept_name}** in **{store_name}** was **{val:.2f}** ({len(filtered)} records)."

#     return None


# # --- ✅ Main logic ---
# if user_query:
#     df_context = st.session_state.get("df_raw")

#     # Step 1: Direct lookup
#     direct_answer = try_direct_lookup(df_context, user_query) if df_context is not None else None

#     if direct_answer:
#         st.success(f"💡 Found exact match!\n\n{direct_answer}")
#         st.session_state.chat_history.append((user_query, direct_answer))

#     else:
#         client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

#         # ✅ Step 2: Generate dataset summary for context
#         dataset_summary = summarize_dataset(df_context) if df_context is not None else "No dataset loaded."

#         # ✅ Step 3: If query looks like a “summary” question, skip FAISS (for better clarity)
#         summary_keywords = ["summary", "overview", "about", "describe", "columns", "structure"]
#         if any(word in user_query.lower() for word in summary_keywords):
#             context_text = dataset_summary
#         else:
#             if "index" in st.session_state and "chunks" in st.session_state:
#                 context_chunks = retrieve_similar(user_query, st.session_state.index, st.session_state.chunks)
#             elif df_context is not None:
#                 idx, ch = build_faiss_index(df_context)
#                 st.session_state.index = idx
#                 st.session_state.chunks = ch
#                 context_chunks = retrieve_similar(user_query, idx, ch)
#             else:
#                 context_chunks = []
#             context_text = dataset_summary + "\n\n" + "\n\n".join(context_chunks[:5])

#         # ✅ Step 4: Build prompt
#         system_prompt = (
#             "You are a professional business data analyst. "
#             "Use the dataset context provided. "
#             "If unsure, reply 'NOT_IN_DATASET'. "
#             "Give clear, factual, business-oriented answers."
#         )

#         user_prompt = f"""
# Dataset context:
# {context_text}

# User question:
# {user_query}
# """

#         messages = [
#             {"role": "system", "content": system_prompt},
#             {"role": "user", "content": user_prompt},
#         ]

#         try:
#             response = client.chat.completions.create(
#                 model="meta-llama/llama-3.1-8b-instruct",
#                 messages=messages,
#                 max_tokens=400,
#                 temperature=0.0,
#             )
#             answer = response.choices[0].message.content.strip()
#             if "NOT_IN_DATASET" in answer:
#                 answer = "❌ The requested information is not available in the uploaded dataset."
#         except Exception as e:
#             answer = f"❌ Failed to get model response: {e}"

#         st.session_state.chat_history.append((user_query, answer))
#         st.info(f"🤖 Smart Analyst:\n\n{answer}")

#         # Show chat history
#         if st.session_state.chat_history:
#             st.markdown("### 🗨️ Chat History")
#             for q, a in reversed(st.session_state.chat_history):
#                 st.markdown(f"**🧑 You:** {q}")
#                 st.markdown(f"**🤖 Smart Analyst:** {a}")
#                 st.markdown("---")
























































<<<<<<< HEAD
# # app.py - Fully updated: preserves original logic + uses chat_with_data as primary SmartBot backend
# import re
# import os
# import warnings
# warnings.filterwarnings("ignore", category=FutureWarning)
# warnings.filterwarnings("ignore", category=UserWarning)

# import io, zipfile, gzip, json, chardet, base64, traceback, inspect
# from io import BytesIO
# from datetime import datetime, timedelta
# import dateutil.parser

# import streamlit as st
# import pandas as pd
# import numpy as np
# from prophet import Prophet
# import plotly.graph_objects as go
# import plotly.io as pio
# from dotenv import load_dotenv
# from sklearn.metrics import mean_absolute_error, mean_squared_error

# # PDF generation
# from reportlab.lib.pagesizes import letter
# from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
# from reportlab.lib.styles import getSampleStyleSheet
# from reportlab.lib import colors

# # PDF/OCR helpers
# import pdfplumber
# from PIL import Image
# import pytesseract

# # RAG helper - your module (assumes it's in same folder)
# from rag_helper import build_faiss_index, retrieve_similar

# # OpenAI client for fallback LLM usage (kept as fallback)
# from openai import OpenAI

# # Try to import your chat helper (chat_interface.py)
# chat_with_data = None
# _chat_module_name = None
# try:
#     from chat_interface import chat_with_data as _cw
#     chat_with_data = _cw
#     _chat_module_name = "chat_interface"
# except Exception:
#     chat_with_data = None
#     _chat_module_name = None

# # Try autogen detection (we won't use it as primary if chat_with_data exists)
# autogen_available = False
# try:
#     import autogen
#     autogen_available = True
# except Exception:
#     autogen_available = False

# # Load .env and plotting defaults
# load_dotenv()
# pio.templates.default = "plotly_white"
# os.environ["AUTOGEN_USE_DOCKER"] = "False"

# # ---------------- small helpers ----------------
# def clean_response_text(text):
#     """Ensure final output is a plain readable string; remove RunResponse artifacts and balanced quotes."""
#     try:
#         if text is None:
#             return ""
#         if not isinstance(text, str):
#             try:
#                 text = str(text)
#             except Exception:
#                 try:
#                     text = json.dumps(text)
#                 except Exception:
#                     text = "<unserializable response>"
#         # Remove common autogen RunResponse textual residues
#         text = re.sub(r"<autogen\.io\.run_response\.RunResponse object at 0x[0-9a-fA-F]+>", "", text)
#         text = text.strip()
#         # Remove balanced wrapping quotes accidentally added
#         if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
#             # only strip when looks like program output
#             text = text[1:-1].strip()
#         return text
#     except Exception:
#         try:
#             return str(text)
#         except Exception:
#             return "<error cleaning response>"

# # ---------------- Extract readable text from AutoGen / RunResponse-like objects ----------------
# def extract_autogen_text(resp):
#     """
#     Convert AutoGen RunResponse-like objects to plain string.
#     Handles attributes like: output_text, output, content, message, choices, messages, etc.
#     """
#     try:
#         if resp is None:
#             return ""
#         if isinstance(resp, str):
#             return resp

#         # Common: resp.output_text
#         if hasattr(resp, "output_text") and getattr(resp, "output_text"):
#             return str(getattr(resp, "output_text")).strip()

#         # Common: resp.output
#         if hasattr(resp, "output") and getattr(resp, "output"):
#             out = getattr(resp, "output")
#             if isinstance(out, str):
#                 return out.strip()
#             if isinstance(out, dict):
#                 for k in ("text", "content", "answer", "message"):
#                     if k in out and isinstance(out[k], str):
#                         return out[k].strip()
#                 return json.dumps(out)
#             if isinstance(out, (list, tuple)):
#                 return " ".join([str(x) for x in out])

#         # message or content
#         if hasattr(resp, "message") and getattr(resp, "message"):
#             msg = getattr(resp, "message")
#             if isinstance(msg, str):
#                 return msg.strip()
#             if isinstance(msg, dict):
#                 for k in ("content", "text"):
#                     if k in msg and isinstance(msg[k], str):
#                         return msg[k].strip()
#                 return json.dumps(msg)

#         if hasattr(resp, "content") and getattr(resp, "content"):
#             c = getattr(resp, "content")
#             if isinstance(c, str):
#                 return c.strip()
#             if isinstance(c, (list, tuple)):
#                 parts = []
#                 for item in c:
#                     if isinstance(item, dict):
#                         for k in ("content", "text"):
#                             if k in item and isinstance(item[k], str):
#                                 parts.append(item[k])
#                     elif isinstance(item, str):
#                         parts.append(item)
#                     else:
#                         parts.append(str(item))
#                 return " ".join(parts)
#             return json.dumps(c)

#         # messages list
#         if hasattr(resp, "messages"):
#             msgs = getattr(resp, "messages")
#             if isinstance(msgs, (list, tuple)) and len(msgs) > 0:
#                 last = msgs[-1]
#                 if isinstance(last, dict):
#                     for k in ("content", "text", "message"):
#                         if k in last and isinstance(last[k], str):
#                             return last[k].strip()
#                 return str(last)

#         # choices like OpenAI
#         if hasattr(resp, "choices"):
#             try:
#                 ch = getattr(resp, "choices")
#                 if isinstance(ch, (list, tuple)) and len(ch) > 0:
#                     first = ch[0]
#                     if isinstance(first, dict):
#                         if "message" in first and isinstance(first["message"], dict) and "content" in first["message"]:
#                             return first["message"]["content"].strip()
#                         if "text" in first:
#                             return first["text"].strip()
#                     elif hasattr(first, "message") and hasattr(first.message, "content"):
#                         return first.message.content.strip()
#             except Exception:
#                 pass

#         # dict fallback
#         if isinstance(resp, dict):
#             for k in ("output", "content", "text", "message"):
#                 if k in resp and isinstance(resp[k], str):
#                     return resp[k].strip()
#             return json.dumps(resp)

#         # fallback to str()
#         return str(resp)
#     except Exception:
#         try:
#             return str(resp)
#         except Exception:
#             return "ERROR: Could not extract agent response."

# # ---------------- PDF Creation (unchanged) ----------------
# def create_pdf(store_name, dept_name, forecast_tail, bullets, filename):
#     styles = getSampleStyleSheet()
#     doc = SimpleDocTemplate(filename, pagesize=letter)
#     content = []

#     content.append(Paragraph("<b>Sales Forecast Report</b>", styles["Title"]))
#     content.append(Spacer(1, 12))
#     content.append(Paragraph(f"<b>Generated on:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
#     content.append(Spacer(1, 12))
#     content.append(Paragraph(f"<b>Store:</b> {store_name}", styles["Normal"]))
#     content.append(Paragraph(f"<b>Department:</b> {dept_name}", styles["Normal"]))
#     content.append(Spacer(1, 12))

#     try:
#         forecast_tail["Date"] = pd.to_datetime(forecast_tail["Date"]).dt.date
#         forecast_tail = forecast_tail.round(0)
#         forecast_tail.columns = ["Date", "Forecast", "Lower Bound", "Upper Bound"]
#     except Exception:
#         pass

#     try:
#         table_data = [forecast_tail.columns.tolist()] + forecast_tail.values.tolist()
#         table = Table(table_data)
#         table.setStyle(TableStyle([
#             ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
#             ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
#             ("ALIGN", (0, 0), (-1, -1), "CENTER"),
#             ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
#         ]))
#         content.append(table)
#         content.append(Spacer(1, 12))
#     except Exception:
#         content.append(Paragraph("Forecast table could not be rendered.", styles["Normal"]))

#     content.append(Paragraph("<b>Insights & Alerts:</b>", styles["Heading2"]))
#     for b in bullets:
#         content.append(Paragraph(f"• {b}", styles["Normal"]))

#     doc.build(content)
#     return filename

# # ---------------- File reading & flexible parsing (unchanged) ----------------
# def read_any_file(uploaded_file):
#     """Reads multiple file types flexibly."""
#     try:
#         name = uploaded_file.name.lower()
#         if name.endswith(".gz"):
#             with gzip.open(uploaded_file, "rb") as f:
#                 raw = f.read()
#             enc = chardet.detect(raw).get("encoding") or "utf-8"
#             return pd.read_csv(BytesIO(raw), encoding=enc)

#         if name.endswith(".zip"):
#             with zipfile.ZipFile(uploaded_file, "r") as z:
#                 first_file = z.namelist()[0]
#                 with z.open(first_file) as f:
#                     raw = f.read()
#                 enc = chardet.detect(raw).get("encoding") or "utf-8"
#                 return pd.read_csv(BytesIO(raw), encoding=enc)

#         raw = uploaded_file.read()
#         enc = chardet.detect(raw).get("encoding") or "utf-8"
#         uploaded_file.seek(0)

#         if name.endswith(".csv"):
#             return pd.read_csv(uploaded_file, encoding=enc)
#         elif name.endswith((".xls", ".xlsx")):
#             return pd.read_excel(uploaded_file)
#         elif name.endswith(".txt"):
#             return pd.read_csv(uploaded_file, sep=None, engine="python", encoding=enc)
#         elif name.endswith(".json"):
#             uploaded_file.seek(0)
#             return pd.json_normalize(json.load(uploaded_file))
#         elif name.endswith(".pdf"):
#             with pdfplumber.open(uploaded_file) as pdf:
#                 all_tables = []
#                 for page in pdf.pages:
#                     tables = page.extract_tables()
#                     if tables:
#                         for tbl in tables:
#                             df_page = pd.DataFrame(tbl[1:], columns=tbl[0])
#                             all_tables.append(df_page)
#                 if all_tables:
#                     return pd.concat(all_tables, ignore_index=True)
#         else:
#             uploaded_file.seek(0)
#             return pd.read_csv(uploaded_file, encoding=enc)
#     except Exception as e:
#         st.error(f"Error reading file: {e}")
#         return None

# # ---------------- Prophet helpers (unchanged) ----------------
# def prepare_data_for_prophet(df):
#     df = df.copy()
#     df.columns = [c.strip().lower() for c in df.columns]

#     date_col = None
#     for col in df.columns:
#         if any(x in col for x in ["date", "time", "ds", "day"]):
#             date_col = col
#             break

#     target_col = None
#     for col in df.columns:
#         if any(x in col for x in ["sales", "revenue", "amount", "y", "target", "demand"]):
#             target_col = col
#             break

#     if not date_col or not target_col:
#         return None

#     df = df[[date_col, target_col]].rename(columns={date_col: "ds", target_col: "y"})
#     df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
#     df["y"] = pd.to_numeric(df["y"], errors="coerce")
#     df = df.dropna(subset=["ds"])
#     df["y"] = df["y"].fillna(0)
#     return df

# def generate_forecast(df, periods, freq,):
#     m = Prophet(
#         daily_seasonality=True,
#         weekly_seasonality=True,
#         yearly_seasonality=True,
#     )
#     m.fit(df)
#     future = m.make_future_dataframe(periods=periods, freq=freq)
#     forecast = m.predict(future)
#     return m, forecast

# def compute_metrics(actual, predicted):
#     mae = mean_absolute_error(actual, predicted)
#     rmse = np.sqrt(mean_squared_error(actual, predicted))
#     actual_safe = np.where(actual == 0, np.nan, actual)
#     mape = np.nanmean(np.abs((actual - predicted) / actual_safe)) * 100
#     return mae, rmse, mape

# def generate_summary_alerts(filtered, forecast_tail):
#     bullets = []
#     avg_sales = filtered["y"].mean() if len(filtered) > 0 else 0
#     forecast_avg = forecast_tail["Forecast"].mean() if len(forecast_tail) > 0 else 0
#     growth = ((forecast_avg - avg_sales) / avg_sales * 100) if avg_sales else 0
#     if growth > 10:
#         bullets.append("📈 Stock UP: Demand rising significantly.")
#     elif growth > 5:
#         bullets.append("📊 Slight increase in demand; adjust inventory.")
#     elif growth < -10:
#         bullets.append("📉 Reduce stock: Demand dropping sharply.")
#     else:
#         bullets.append("✅ Maintain steady stock levels.")
#     return bullets, growth

# # ---------------- Advanced direct-lookup & summarizer (preserved) ----------------
# def summarize_dataset(df):
#     """Summarize dataset for contextual awareness."""
#     if df is None or df.empty:
#         return "No dataset uploaded."

#     summary_lines = []
#     summary_lines.append(f"The dataset contains **{df.shape[0]} rows** and **{df.shape[1]} columns**.")

#     # List columns with types
#     summary_lines.append("\n**Columns and data types:**")
#     for col in df.columns:
#         summary_lines.append(f"- {col} ({df[col].dtype})")

#     # Detect key columns
#     try:
#         if any("date" in c.lower() for c in df.columns):
#             date_col = next(c for c in df.columns if "date" in c.lower())
#             try:
#                 minv = pd.to_datetime(df[date_col], errors="coerce").min()
#                 maxv = pd.to_datetime(df[date_col], errors="coerce").max()
#                 if not pd.isna(minv) and not pd.isna(maxv):
#                     summary_lines.append(f"\n**Date range:** {minv.date()} → {maxv.date()}")
#             except Exception:
#                 pass
#     except Exception:
#         pass

#     # Add top stores/departments if present
#     try:
#         if any("store" in c.lower() for c in df.columns):
#             store_col = next(c for c in df.columns if "store" in c.lower())
#             top_stores = df[store_col].astype(str).value_counts().head(3).index.tolist()
#             summary_lines.append(f"\n**Top Stores:** {', '.join(top_stores)}")

#         if any("dept" in c.lower() or "category" in c.lower() for c in df.columns):
#             dept_col = next(c for c in df.columns if "dept" in c.lower() or "category" in c.lower())
#             top_depts = df[dept_col].astype(str).value_counts().head(3).index.tolist()
#             summary_lines.append(f"**Top Departments/Categories:** {', '.join(top_depts)}")
#     except Exception:
#         pass

#     # Mention if there’s sales or revenue
#     if any("sales" in c.lower() or "revenue" in c.lower() for c in df.columns):
#         summary_lines.append("\nIt appears to track **sales or revenue** across stores and departments over time.")

#     return "\n".join(summary_lines)

# def try_direct_lookup(df, query):
#     """
#     Advanced programmatic lookup returning a direct answer string if possible.
#     """
#     store_match = re.search(r"store[_\s-]*([0-9a-zA-Z]+)", query, re.IGNORECASE)
#     dept_match = re.search(r"depart(?:ment)?[_\s-]*([a-zA-Z0-9]+)", query, re.IGNORECASE)
#     date_match = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2})", query)

#     if not date_match:
#         return None

#     date_val = pd.to_datetime(date_match.group(1), errors="coerce")
#     if date_val is pd.NaT:
#         return None

#     df_copy = df.copy()
#     store_col = next((c for c in df_copy.columns if "store" in c.lower()), None)
#     dept_col = next((c for c in df_copy.columns if "dept" in c.lower() or "department" in c.lower()), None)
#     date_col = next((c for c in df_copy.columns if "date" in c.lower() or "ds" in c.lower()), None)
#     sales_col = next((c for c in df_copy.columns if "sales" in c.lower() or "amount" in c.lower() or "revenue" in c.lower()), None)

#     # If we cannot detect these, give up to LLM (we want dynamic detection but still need basic columns)
#     if not (date_col and sales_col):
#         return None

#     # Normalize and filter
#     try:
#         df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors="coerce")
#     except Exception:
#         pass

#     if store_col:
#         df_copy[store_col] = df_copy[store_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True)
#     if dept_col:
#         df_copy[dept_col] = df_copy[dept_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True)

#     store_query = store_match.group(1).lower().replace("_", "").replace("-", "") if store_match else None
#     dept_query = dept_match.group(1).lower().replace("_", "").replace("-", "") if dept_match else None

#     filtered = df_copy[df_copy[date_col] == date_val]

#     if store_query and store_col:
#         filtered = filtered[filtered[store_col].str.contains(store_query, na=False)]
#     if dept_query and dept_col:
#         filtered = filtered[filtered[dept_col].str.contains(dept_query, na=False)]

#     if not filtered.empty:
#         try:
#             val = filtered[sales_col].sum()
#             store_name = store_match.group(1).upper() if store_match else "All Stores"
#             dept_name = dept_match.group(1).capitalize() if dept_match else "All Departments"
#             return f"📊 On {date_val.date()}, total sales for **{dept_name}** in **{store_name}** was **{val:.2f}** ({len(filtered)} records)."
#         except Exception:
#             return None

#     return None

# # ---------------- OpenRouter/OpenAI fallback wrapper (kept) ----------------
# API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")

# def call_openrouter_llm(question, context_text, api_key=API_KEY):
#     """
#     Fallback to OpenRouter/OpenAI compatible client. Returns plain string.
#     """
#     if not api_key:
#         raise RuntimeError("No API key set for OpenRouter/OpenAI fallback")

#     client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

#     system_prompt = (
#         "You are a professional business data analyst. Use only the dataset context provided. "
#         "If the requested information cannot be derived from the dataset context, respond exactly with: NOT_IN_DATASET. "
#         "Provide concise, factual, business-oriented answers, include units for numeric outputs."
#     )
#     user_prompt = f"Dataset context:\n{context_text}\n\nUser question:\n{question}"

#     messages = [
#         {"role": "system", "content": system_prompt},
#         {"role": "user", "content": user_prompt},
#     ]

#     response = client.chat.completions.create(
#         model="meta-llama/llama-3.1-8b-instruct",
#         messages=messages,
#         max_tokens=700,
#         temperature=0.0,
#     )
#     try:
#         answer = response.choices[0].message.content.strip()
#         return answer
#     except Exception:
#         return extract_autogen_text(response)

# # ---------------- Main Streamlit UI (preserving all previous logic) ----------------
# st.set_page_config(page_title="📦 Supply Chain Forecasting + Smart Analyst Bot", layout="wide")
# st.title("📦 Supply Chain Forecasting Dashboard")

# st.markdown("""
# Upload your data to predict demand, spot performance trends, and get clear, actionable insights. 
# The Smart Analyst Bot uses FAISS (RAG) and a chat helper for data-specific answers.
# """)

# # Tabs as before
# tabs = st.tabs(["📂 Upload Data", "📈 Forecast", "💬 Smart Analyst Bot"])

# # --- Upload Data Tab ---
# with tabs[0]:
#     st.markdown("### Step 1: Upload Your Data File")
#     uploaded_file = st.file_uploader("📂 Upload your dataset", type=None)

#     if uploaded_file:
#         df = read_any_file(uploaded_file)
#         if df is not None:
#             # show complete dataset (not just preview)
#             st.subheader("📘 Complete Dataset")
#             st.dataframe(df, height=600)
#             st.session_state.df_raw = df

#             with st.spinner("🔍 Building FAISS vector index for Smart Analyst Bot..."):
#                 try:
#                     index, chunks = build_faiss_index(df)
#                     st.session_state.index = index
#                     st.session_state.chunks = chunks
#                     st.success("✅ FAISS index successfully rebuilt. Bot is now trained on your dataset!")
#                 except Exception as e:
#                     st.error(f"Failed to build FAISS index: {e}")

# # --- Forecast Tab ---
# with tabs[1]:
#     if "df_raw" in st.session_state:
#         df_raw = st.session_state.df_raw.copy()
#         st.markdown("### Step 2: Forecast Settings & Results")

#         # detect candidate store/department columns
#         store_candidates = [c for c in df_raw.columns if any(k in c.lower() for k in ["store", "shop", "location", "branch", "outlet", "zone"])]
#         dept_candidates = [c for c in df_raw.columns if any(k in c.lower() for k in ["dept", "department", "category", "cat", "segment"])]

#         if store_candidates:
#             store_col = store_candidates[0]
#             stores = sorted(df_raw[store_col].astype(str).unique())
#             selected_store = st.selectbox("Select Store (or All)", ["All"] + stores, index=0)
#         else:
#             store_col = None
#             selected_store = "All"

#         if dept_candidates:
#             dept_col = dept_candidates[0]
#             depts = sorted(df_raw[dept_col].astype(str).unique())
#             selected_dept = st.selectbox("Select Department (or All)", ["All"] + depts, index=0)
#         else:
#             dept_col = None
#             selected_dept = "All"

#         filtered = df_raw.copy()
#         if store_col and selected_store != "All":
#             filtered = filtered[filtered[store_col].astype(str) == selected_store]
#         if dept_col and selected_dept != "All":
#             filtered = filtered[filtered[dept_col].astype(str) == selected_dept]

#         st.subheader("🔎 Filtered Dataset")
#         st.dataframe(filtered, height=400)

#         prepared = prepare_data_for_prophet(filtered)
#         if prepared is None:
#             st.error("Could not autodetect date/target columns in the filtered dataset. Make sure date & sales columns exist.")
#         else:
#             with st.expander("⚙️ Prophet Parameters", expanded=False):
#                 freq = st.selectbox("Resample Frequency", ["D", "W", "M"], index=0)
#                 periods = st.slider("Forecast Horizon (days)", 7, 90, 30)

#             df_resampled = prepared.resample(freq, on="ds").sum(numeric_only=True).reset_index()
#             m, forecast = generate_forecast(df_resampled, periods, freq,)
#             forecast_tail = forecast.tail(periods)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
#             forecast_tail.columns = ["Date", "Forecast", "Lower", "Upper"]

#             st.subheader("🔮 Forecast Results")
#             st.dataframe(forecast_tail)

#             try:
#                 recent_actual = df_resampled["y"].iloc[-periods:].values
#                 recent_pred = forecast.tail(periods)["yhat"].values
#                 mae, rmse, mape = compute_metrics(recent_actual, recent_pred)
#             except Exception:
#                 mae = rmse = mape = np.nan

#             st.write("### 📊 Model Performance")
#             c1, c2, c3 = st.columns(3)
#             c1.metric("MAE", f"{mae:.2f}" if not np.isnan(mae) else "N/A")
#             c2.metric("RMSE", f"{rmse:.2f}" if not np.isnan(rmse) else "N/A")
#             c3.metric("MAPE", f"{mape:.2f}%" if not np.isnan(mape) else "N/A")

#             st.markdown("### 📉 Forecast Visualization")
#             fig = go.Figure()
#             fig.add_trace(go.Scatter(x=df_resampled["ds"], y=df_resampled["y"], mode="lines+markers", name="Actual"))
#             fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], mode="lines", name="Forecast"))
#             st.plotly_chart(fig, use_container_width=True)

#             st.write("### 🔍 Prophet Components (Trend, Weekly, Yearly)")
#             try:
#                 comps = m.plot_components(forecast)
#                 st.pyplot(comps)
#             except Exception as e:
#                 st.info(f"Could not display components: {e}")

#             bullets, growth = generate_summary_alerts(df_resampled, forecast_tail.rename(columns={"Lower": "Lower Bound", "Upper": "Upper Bound"}))
#             st.metric("Forecast Growth (%)", f"{growth:+.1f}")
#             for b in bullets:
#                 st.info(b)

#             # ✅ PDF Download
#             if st.button("📄 Download Forecast PDF Report"):
#                 store_name = str(selected_store or "Store")
#                 dept_name = str(selected_dept or "Dept")
#                 filename = create_pdf(store_name, dept_name, forecast_tail, bullets, f"{store_name}_{dept_name}_Forecast.pdf")
#                 with open(filename, "rb") as f:
#                     b64 = base64.b64encode(f.read()).decode()
#                 st.markdown(f'<a href="data:application/pdf;base64,{b64}" download="{filename}">📥 Click to Download PDF</a>', unsafe_allow_html=True)

#     else:
#         st.info("Please upload a dataset first in the 'Upload Data' tab.")

# # --- Smart Analyst Bot ---
# with tabs[2]:
#     st.markdown("### 💬 Smart Analyst Bot (RAG + FAISS + chat_with_data)")

#     if "df_raw" not in st.session_state:
#         st.warning("⚠️ Please upload a dataset first.")
#     else:
#         import inspect
#         from chat_interface import chat_with_data, extract_autogen_text
#         from rag_helper import build_faiss_index, retrieve_similar
#         from llm_helper import call_openrouter_llm
#         import json

#         if "chat_history" not in st.session_state:
#             st.session_state.chat_history = []

#         user_query = st.text_input("Ask anything about your dataset or forecast:")
#         ask_button = st.button("Ask")

#         if user_query and (ask_button or user_query):
#             df_context = st.session_state.get("df_raw")
#             index = st.session_state.get("index")
#             chunks = st.session_state.get("chunks")

#             with st.spinner("🤔 Thinking..."):
#                 response_text = None

#                 # Try using chat_with_data (preferred)
#                 try:
#                     sig = inspect.signature(chat_with_data)
#                     params = list(sig.parameters.keys())
#                     if len(params) >= 2 and params[0].lower() in ("df", "data", "dataset"):
#                         raw_resp = chat_with_data(df_context, user_query, index=index, texts=chunks)
#                     elif len(params) >= 2 and params[0].lower() in ("query", "question"):
#                         raw_resp = chat_with_data(user_query, df_context, index=index, texts=chunks)
#                     else:
#                         raw_resp = chat_with_data(df_context, user_query)
#                     response_text = extract_autogen_text(raw_resp)
#                 except Exception as e:
#                     response_text = f"⚠️ chat_with_data failed: {e}"
#                     try:
#                         # fallback RAG + LLM
#                         dataset_summary = (
#                             f"The dataset has {df_context.shape[0]} rows and {df_context.shape[1]} columns: "
#                             + ", ".join(df_context.columns)
#                         )
#                         context_chunks = []
#                         if index is not None and chunks is not None:
#                             try:
#                                 context_chunks = retrieve_similar(user_query, index, chunks)
#                             except Exception:
#                                 pass
#                         else:
#                             try:
#                                 idx, ch = build_faiss_index(df_context)
#                                 st.session_state.index = idx
#                                 st.session_state.chunks = ch
#                                 context_chunks = retrieve_similar(user_query, idx, ch)
#                             except Exception:
#                                 pass

#                         context_text = dataset_summary + "\n\n" + "\n\n".join(context_chunks[:5])
#                         llm_resp = call_openrouter_llm(user_query, context_text)
#                         response_text = extract_autogen_text(llm_resp)
#                     except Exception as e2:
#                         response_text = f"❌ Smart Analyst internal error: {e2}"

#             # Ensure text (no object leakage)
#             try:
#                 if isinstance(response_text, (dict, list)):
#                     response_text = json.dumps(response_text, indent=2)
#                 elif not isinstance(response_text, str):
#                     response_text = extract_autogen_text(response_text)
#                 if response_text.startswith("<autogen") or "RunResponse" in response_text:
#                     response_text = extract_autogen_text(response_text)
#             except Exception:
#                 pass

#             # Handle NOT_IN_DATASET signal
#             if "NOT_IN_DATASET" in str(response_text):
#                 response_text = (
#                     "❌ The requested information is not available in the uploaded dataset.\n\n"
#                     "Suggestions:\n"
#                     "- Ensure your dataset has date/store/sales columns named clearly.\n"
#                     "- Ask a direct data question like 'sales on 2024-01-01'.\n"
#                     "- Upload a dataset with the required fields and try again."
#                 )

#             # Record & Display
#             st.session_state.chat_history.append((user_query, response_text))
#             st.info(f"🤖 Smart Analyst:\n\n{response_text}")

#         # Display chat history
#         if st.session_state.chat_history:
#             st.markdown("### 🗨️ Chat History")
#             for q, a in reversed(st.session_state.chat_history):
#                 st.markdown(f"**🧑 You:** {q}**")
#                 st.markdown(f"**🤖 Smart Analyst:** {a}**")
#                 st.markdown("---")











































# app.py - Fully integrated, resilient version
# Preserves original upload + forecast logic and integrates Data Query Agent + AutoGen agents + FAISS/RAG.
=======
# app.py - Fully updated: preserves original logic + uses chat_with_data as primary SmartBot backend
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e
import re
import os
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import io, zipfile, gzip, json, chardet, base64, traceback, inspect
from io import BytesIO
from datetime import datetime, timedelta
<<<<<<< HEAD
=======
import dateutil.parser
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e

import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
import plotly.io as pio
from dotenv import load_dotenv
from sklearn.metrics import mean_absolute_error, mean_squared_error

# PDF generation
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

# PDF/OCR helpers
import pdfplumber
from PIL import Image
import pytesseract

<<<<<<< HEAD
# --- Try to import rag_helper functions (support multiple naming variants) ---
# We'll try to import common functions used across versions and provide fallbacks if missing.
try:
    from rag_helper import (
        build_faiss_index,
        rebuild_faiss_index_for_df,
        search_faiss_index,
        retrieve_similar,
    )
except Exception:
    # Try alternate names or define small wrappers that call what's available
    try:
        from rag_helper import build_faiss_index as build_faiss_index
    except Exception:
        build_faiss_index = None

    try:
        from rag_helper import rebuild_faiss_index_for_df as rebuild_faiss_index_for_df
    except Exception:
        rebuild_faiss_index_for_df = None

    try:
        from rag_helper import search_faiss_index as search_faiss_index
    except Exception:
        search_faiss_index = None

    try:
        from rag_helper import retrieve_similar as retrieve_similar
    except Exception:
        retrieve_similar = None

# --- Try to import autogen agent runner ---
try:
    from autogen_agents import run_agent_query, setup_agents
except Exception:
    run_agent_query = None
    setup_agents = None

# --- Try to import data_query_agent main entrypoint(s) ---
# Different versions may export different function names; try to import common ones.
try:
    # preferred name used in many of the files we've built
    from data_query_agent import run_data_query_agent
except Exception:
    run_data_query_agent = None

try:
    from data_query_agent import query_dataframe, ensure_faiss_for_df, detect_key_columns
except Exception:
    query_dataframe = None
    ensure_faiss_for_df = None
    detect_key_columns = None

# --- Try to import llm helper(s) and provide compatibility aliases ---
try:
    from llm_helper import call_openrouter_llm, ask_llm
except Exception:
    # try ask_llm only
    try:
        from llm_helper import ask_llm
        call_openrouter_llm = ask_llm
    except Exception:
        ask_llm = None
        call_openrouter_llm = None

# As a last resort, try the openai OpenAI client directly (used earlier in your code)
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# If run_data_query_agent not present, provide a robust fallback query runner that does structured lookup
def _fallback_run_data_query_agent(user_query: str, df=None, index=None, texts=None):
    """
    Fallback deterministic Data Query Agent:
    - attempts to detect store/department/date/sales columns automatically
    - performs direct filtering for exact-match queries (fast and deterministic)
    - if no direct matches, returns None so agent/LLM fallback can be used
    """
    meta = {"path": "fallback_data_agent", "matched_rows": 0}
    try:
        if df is None or df.empty:
            return None, meta

        # normalize column names mapping
        col_map = {}
        for c in df.columns:
            lc = c.lower()
            if any(k in lc for k in ["store", "shop", "location", "branch", "outlet"]):
                col_map["store"] = c
            if any(k in lc for k in ["dept", "department", "category", "cat", "segment"]):
                col_map["department"] = c
            if any(k in lc for k in ["date", "day", "ds", "timestamp"]):
                col_map["date"] = c
            if any(k in lc for k in ["sales", "revenue", "amount", "y", "target"]):
                col_map["sales"] = c

        # helper extractors for date/store/department
        def extract_date(text):
            # look for yyyy-mm-dd or dd-mm-yyyy or dd/mm/yyyy
            m = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2})", text)
            if m:
                return pd.to_datetime(m.group(1), errors="coerce")
            m2 = re.search(r"(\d{2}[-/]\d{2}[-/]\d{4})", text)
            if m2:
                try:
                    return pd.to_datetime(m2.group(1), dayfirst=True, errors="coerce")
                except Exception:
                    return None
            return None

        def extract_store(text):
            # common patterns: store_02, store 02, store 2, store02
            m = re.search(r"store[_\s-]*([0-9a-zA-Z]+)", text, re.I)
            return m.group(1) if m else None

        def extract_dept(text):
            m = re.search(r"depart(?:ment)?[_\s-]*([A-Za-z0-9 &]+)", text, re.I)
            if m:
                return m.group(1).strip()
            # also try "for the clothing dept" style
            m2 = re.search(r"for the ([A-Za-z &]+) (department|dept|category|cat)", text, re.I)
            if m2:
                return m2.group(1).strip()
            return None

        q = user_query.lower()
        date_val = extract_date(user_query)
        store_val = extract_store(user_query)
        dept_val = extract_dept(user_query)

        tmp = df.copy()
        if "date" in col_map and date_val is not None:
            try:
                tmp[col_map["date"]] = pd.to_datetime(tmp[col_map["date"]], errors="coerce")
                tmp = tmp[tmp[col_map["date"]].dt.normalize() == pd.to_datetime(date_val).normalize()]
            except Exception:
                pass

        if "store" in col_map and store_val:
            try:
                tmp = tmp[tmp[col_map["store"]].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True).str.contains(str(store_val).lower(), na=False)]
            except Exception:
                pass

        if "department" in col_map and dept_val:
            try:
                tmp = tmp[tmp[col_map["department"]].astype(str).str.lower().str.contains(str(dept_val).lower(), na=False)]
            except Exception:
                pass

        if tmp is None or tmp.empty:
            # If no exact matches, return None so fallback can run
            meta["matched_rows"] = 0
            return None, meta

        # compute aggregate sales if sales column detected
        sales_total = None
        if "sales" in col_map and col_map["sales"] in tmp.columns:
            try:
                tmp[col_map["sales"]] = pd.to_numeric(tmp[col_map["sales"]], errors="coerce").fillna(0)
                sales_total = float(tmp[col_map["sales"]].sum())
            except Exception:
                sales_total = None

        meta["matched_rows"] = len(tmp)
        meta["sample_rows"] = tmp.head(5).to_dict(orient="records")
        if sales_total is not None:
            answer = f"📊 Found {len(tmp)} record(s). Total {col_map.get('sales','sales')} = {sales_total:.2f}."
        else:
            answer = f"✅ Found {len(tmp)} matching record(s). Examples: {meta['sample_rows']}"
        return answer, meta

    except Exception as e:
        meta["error"] = traceback.format_exc()
        return None, meta

# If run_data_query_agent exists in imported module, keep it, else alias fallback
if run_data_query_agent is None:
    def run_data_query_agent(user_query: str, df=None, index=None, texts=None):
        return _fallback_run_data_query_agent(user_query, df=df, index=index, texts=texts)
else:
    # If imported run_data_query_agent exists, wrap to ensure signature (df,index,texts)
    _orig_run = run_data_query_agent
    def run_data_query_agent(user_query: str, df=None, index=None, texts=None):
        try:
            return _orig_run(user_query, df=df, index=index, texts=texts)
        except TypeError:
            # try call with older signature (user_query, df)
            try:
                return _orig_run(user_query, df)
            except Exception:
                return _fallback_run_data_query_agent(user_query, df=df, index=index, texts=texts)

# If search_faiss_index missing but retrieve_similar exists, make alias
if search_faiss_index is None and retrieve_similar is not None:
    def search_faiss_index(index, query, texts, top_k=5):
        # return list of (text, score) to be consistent with our usage
        hits = retrieve_similar(query, index, texts, top_k=top_k)
        # retrieve_similar older signature may return texts only; give scores as None
        results = []
        for h in hits[:top_k]:
            results.append((h, None))
        return results

# If build_faiss_index missing, try to provide simple wrapper using sentence-transformers if available
if build_faiss_index is None:
    try:
        # lightweight fallback using sentence-transformers
        from sentence_transformers import SentenceTransformer
        import faiss
        _fallback_embedder = SentenceTransformer("all-MiniLM-L6-v2")
        def build_faiss_index(df, text_cols=None):
            texts = []
            if text_cols:
                texts = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
            else:
                text_cols = df.select_dtypes(include=["object"]).columns.tolist()
                texts = df[text_cols].fillna("").astype(str).agg(" ".join, axis=1).tolist()
            vectors = _fallback_embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
            dim = vectors.shape[1]
            idx = faiss.IndexFlatL2(dim)
            idx.add(vectors.astype("float32"))
            return idx, texts
    except Exception:
        def build_faiss_index(df, text_cols=None):
            raise RuntimeError("No build_faiss_index available: install sentence-transformers or provide rag_helper.py")

# If rebuild_faiss_index_for_df missing, alias to build_faiss_index
if rebuild_faiss_index_for_df is None:
    def rebuild_faiss_index_for_df(df):
        return build_faiss_index(df)

# If call_openrouter_llm missing, try ask_llm, else define simple fallback using OpenAI if available
if call_openrouter_llm is None:
    if ask_llm is not None:
        def call_openrouter_llm(question, context_text, api_key=None):
            prompt = f"Context:\n{context_text}\n\nQuestion:\n{question}"
            return ask_llm(prompt)
    elif OpenAI is not None:
        def call_openrouter_llm(question, context_text, api_key=None):
            # minimal direct OpenAI call if OpenAI client present
            client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url="https://api.openai.com/v1")
            system_prompt = "You are a business data analyst. Use only the context provided. If info is missing, reply NOT_IN_DATASET."
            messages = [
                {"role":"system","content":system_prompt},
                {"role":"user","content": f"Context:\n{context_text}\n\nQuestion:\n{question}"}
            ]
            resp = client.chat.completions.create(model="gpt-4o-mini", messages=messages, max_tokens=400, temperature=0.0)
            try:
                return resp.choices[0].message.content.strip()
            except Exception:
                return str(resp)
    else:
        def call_openrouter_llm(question, context_text, api_key=None):
            return f"❌ No LLM available to answer the question. Missing llm_helper or OpenAI client."
=======
# RAG helper - your module (assumes it's in same folder)
from rag_helper import build_faiss_index, retrieve_similar

# OpenAI client for fallback LLM usage (kept as fallback)
from openai import OpenAI

# Try to import your chat helper (chat_interface.py)
chat_with_data = None
_chat_module_name = None
try:
    from chat_interface import chat_with_data as _cw
    chat_with_data = _cw
    _chat_module_name = "chat_interface"
except Exception:
    chat_with_data = None
    _chat_module_name = None

# Try autogen detection (we won't use it as primary if chat_with_data exists)
autogen_available = False
try:
    import autogen
    autogen_available = True
except Exception:
    autogen_available = False

# Load .env and plotting defaults
load_dotenv()
pio.templates.default = "plotly_white"
os.environ["AUTOGEN_USE_DOCKER"] = "False"
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e

# ---------------- small helpers ----------------
def clean_response_text(text):
    """Ensure final output is a plain readable string; remove RunResponse artifacts and balanced quotes."""
    try:
        if text is None:
            return ""
        if not isinstance(text, str):
            try:
                text = str(text)
            except Exception:
                try:
                    text = json.dumps(text)
                except Exception:
                    text = "<unserializable response>"
<<<<<<< HEAD
        # Remove common autogen residues
        text = re.sub(r"<autogen\.io\.run_response\.RunResponse object at 0x[0-9a-fA-F]+>", "", text)
        text = text.strip()
        if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
=======
        # Remove common autogen RunResponse textual residues
        text = re.sub(r"<autogen\.io\.run_response\.RunResponse object at 0x[0-9a-fA-F]+>", "", text)
        text = text.strip()
        # Remove balanced wrapping quotes accidentally added
        if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
            # only strip when looks like program output
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e
            text = text[1:-1].strip()
        return text
    except Exception:
        try:
            return str(text)
        except Exception:
            return "<error cleaning response>"

<<<<<<< HEAD
def extract_autogen_text(resp):
    # reuse earlier robust extractor logic (slightly simplified)
=======
# ---------------- Extract readable text from AutoGen / RunResponse-like objects ----------------
def extract_autogen_text(resp):
    """
    Convert AutoGen RunResponse-like objects to plain string.
    Handles attributes like: output_text, output, content, message, choices, messages, etc.
    """
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e
    try:
        if resp is None:
            return ""
        if isinstance(resp, str):
            return resp
<<<<<<< HEAD
        if isinstance(resp, dict):
            for k in ("output", "content", "text", "message"):
                if k in resp and isinstance(resp[k], str):
                    return resp[k].strip()
            return json.dumps(resp)
        if hasattr(resp, "output_text"):
            return getattr(resp, "output_text")
=======

        # Common: resp.output_text
        if hasattr(resp, "output_text") and getattr(resp, "output_text"):
            return str(getattr(resp, "output_text")).strip()

        # Common: resp.output
        if hasattr(resp, "output") and getattr(resp, "output"):
            out = getattr(resp, "output")
            if isinstance(out, str):
                return out.strip()
            if isinstance(out, dict):
                for k in ("text", "content", "answer", "message"):
                    if k in out and isinstance(out[k], str):
                        return out[k].strip()
                return json.dumps(out)
            if isinstance(out, (list, tuple)):
                return " ".join([str(x) for x in out])

        # message or content
        if hasattr(resp, "message") and getattr(resp, "message"):
            msg = getattr(resp, "message")
            if isinstance(msg, str):
                return msg.strip()
            if isinstance(msg, dict):
                for k in ("content", "text"):
                    if k in msg and isinstance(msg[k], str):
                        return msg[k].strip()
                return json.dumps(msg)

        if hasattr(resp, "content") and getattr(resp, "content"):
            c = getattr(resp, "content")
            if isinstance(c, str):
                return c.strip()
            if isinstance(c, (list, tuple)):
                parts = []
                for item in c:
                    if isinstance(item, dict):
                        for k in ("content", "text"):
                            if k in item and isinstance(item[k], str):
                                parts.append(item[k])
                    elif isinstance(item, str):
                        parts.append(item)
                    else:
                        parts.append(str(item))
                return " ".join(parts)
            return json.dumps(c)

        # messages list
        if hasattr(resp, "messages"):
            msgs = getattr(resp, "messages")
            if isinstance(msgs, (list, tuple)) and len(msgs) > 0:
                last = msgs[-1]
                if isinstance(last, dict):
                    for k in ("content", "text", "message"):
                        if k in last and isinstance(last[k], str):
                            return last[k].strip()
                return str(last)

        # choices like OpenAI
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e
        if hasattr(resp, "choices"):
            try:
                ch = getattr(resp, "choices")
                if isinstance(ch, (list, tuple)) and len(ch) > 0:
                    first = ch[0]
<<<<<<< HEAD
                    if isinstance(first, dict) and "message" in first and "content" in first["message"]:
                        return first["message"]["content"]
            except Exception:
                pass
        return str(resp)
    except Exception:
        return str(resp)
=======
                    if isinstance(first, dict):
                        if "message" in first and isinstance(first["message"], dict) and "content" in first["message"]:
                            return first["message"]["content"].strip()
                        if "text" in first:
                            return first["text"].strip()
                    elif hasattr(first, "message") and hasattr(first.message, "content"):
                        return first.message.content.strip()
            except Exception:
                pass

        # dict fallback
        if isinstance(resp, dict):
            for k in ("output", "content", "text", "message"):
                if k in resp and isinstance(resp[k], str):
                    return resp[k].strip()
            return json.dumps(resp)

        # fallback to str()
        return str(resp)
    except Exception:
        try:
            return str(resp)
        except Exception:
            return "ERROR: Could not extract agent response."
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e

# ---------------- PDF Creation (unchanged) ----------------
def create_pdf(store_name, dept_name, forecast_tail, bullets, filename):
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(filename, pagesize=letter)
    content = []

    content.append(Paragraph("<b>Sales Forecast Report</b>", styles["Title"]))
    content.append(Spacer(1, 12))
    content.append(Paragraph(f"<b>Generated on:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
    content.append(Spacer(1, 12))
    content.append(Paragraph(f"<b>Store:</b> {store_name}", styles["Normal"]))
    content.append(Paragraph(f"<b>Department:</b> {dept_name}", styles["Normal"]))
    content.append(Spacer(1, 12))

    try:
        forecast_tail["Date"] = pd.to_datetime(forecast_tail["Date"]).dt.date
        forecast_tail = forecast_tail.round(0)
        forecast_tail.columns = ["Date", "Forecast", "Lower Bound", "Upper Bound"]
    except Exception:
        pass

    try:
        table_data = [forecast_tail.columns.tolist()] + forecast_tail.values.tolist()
        table = Table(table_data)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ]))
        content.append(table)
        content.append(Spacer(1, 12))
    except Exception:
        content.append(Paragraph("Forecast table could not be rendered.", styles["Normal"]))

    content.append(Paragraph("<b>Insights & Alerts:</b>", styles["Heading2"]))
    for b in bullets:
        content.append(Paragraph(f"• {b}", styles["Normal"]))

    doc.build(content)
    return filename

# ---------------- File reading & flexible parsing (unchanged) ----------------
def read_any_file(uploaded_file):
    """Reads multiple file types flexibly."""
    try:
        name = uploaded_file.name.lower()
        if name.endswith(".gz"):
            with gzip.open(uploaded_file, "rb") as f:
                raw = f.read()
            enc = chardet.detect(raw).get("encoding") or "utf-8"
            return pd.read_csv(BytesIO(raw), encoding=enc)

        if name.endswith(".zip"):
            with zipfile.ZipFile(uploaded_file, "r") as z:
                first_file = z.namelist()[0]
                with z.open(first_file) as f:
                    raw = f.read()
                enc = chardet.detect(raw).get("encoding") or "utf-8"
                return pd.read_csv(BytesIO(raw), encoding=enc)

        raw = uploaded_file.read()
        enc = chardet.detect(raw).get("encoding") or "utf-8"
        uploaded_file.seek(0)

        if name.endswith(".csv"):
            return pd.read_csv(uploaded_file, encoding=enc)
        elif name.endswith((".xls", ".xlsx")):
            return pd.read_excel(uploaded_file)
        elif name.endswith(".txt"):
            return pd.read_csv(uploaded_file, sep=None, engine="python", encoding=enc)
        elif name.endswith(".json"):
            uploaded_file.seek(0)
            return pd.json_normalize(json.load(uploaded_file))
        elif name.endswith(".pdf"):
            with pdfplumber.open(uploaded_file) as pdf:
                all_tables = []
                for page in pdf.pages:
                    tables = page.extract_tables()
                    if tables:
                        for tbl in tables:
                            df_page = pd.DataFrame(tbl[1:], columns=tbl[0])
                            all_tables.append(df_page)
                if all_tables:
                    return pd.concat(all_tables, ignore_index=True)
        else:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding=enc)
    except Exception as e:
        st.error(f"Error reading file: {e}")
        return None

# ---------------- Prophet helpers (unchanged) ----------------
def prepare_data_for_prophet(df):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    date_col = None
    for col in df.columns:
        if any(x in col for x in ["date", "time", "ds", "day"]):
            date_col = col
            break

    target_col = None
    for col in df.columns:
        if any(x in col for x in ["sales", "revenue", "amount", "y", "target", "demand"]):
            target_col = col
            break

    if not date_col or not target_col:
        return None

    df = df[[date_col, target_col]].rename(columns={date_col: "ds", target_col: "y"})
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    df = df.dropna(subset=["ds"])
    df["y"] = df["y"].fillna(0)
    return df

def generate_forecast(df, periods, freq,):
    m = Prophet(
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=True,
    )
    m.fit(df)
    future = m.make_future_dataframe(periods=periods, freq=freq)
    forecast = m.predict(future)
    return m, forecast

def compute_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    actual_safe = np.where(actual == 0, np.nan, actual)
    mape = np.nanmean(np.abs((actual - predicted) / actual_safe)) * 100
    return mae, rmse, mape

def generate_summary_alerts(filtered, forecast_tail):
    bullets = []
    avg_sales = filtered["y"].mean() if len(filtered) > 0 else 0
    forecast_avg = forecast_tail["Forecast"].mean() if len(forecast_tail) > 0 else 0
    growth = ((forecast_avg - avg_sales) / avg_sales * 100) if avg_sales else 0
    if growth > 10:
        bullets.append("📈 Stock UP: Demand rising significantly.")
    elif growth > 5:
        bullets.append("📊 Slight increase in demand; adjust inventory.")
    elif growth < -10:
        bullets.append("📉 Reduce stock: Demand dropping sharply.")
    else:
        bullets.append("✅ Maintain steady stock levels.")
    return bullets, growth

# ---------------- Advanced direct-lookup & summarizer (preserved) ----------------
def summarize_dataset(df):
    """Summarize dataset for contextual awareness."""
    if df is None or df.empty:
        return "No dataset uploaded."

    summary_lines = []
    summary_lines.append(f"The dataset contains **{df.shape[0]} rows** and **{df.shape[1]} columns**.")

    # List columns with types
    summary_lines.append("\n**Columns and data types:**")
    for col in df.columns:
        summary_lines.append(f"- {col} ({df[col].dtype})")

    # Detect key columns
    try:
        if any("date" in c.lower() for c in df.columns):
            date_col = next(c for c in df.columns if "date" in c.lower())
            try:
                minv = pd.to_datetime(df[date_col], errors="coerce").min()
                maxv = pd.to_datetime(df[date_col], errors="coerce").max()
                if not pd.isna(minv) and not pd.isna(maxv):
                    summary_lines.append(f"\n**Date range:** {minv.date()} → {maxv.date()}")
            except Exception:
                pass
    except Exception:
        pass

    # Add top stores/departments if present
    try:
        if any("store" in c.lower() for c in df.columns):
            store_col = next(c for c in df.columns if "store" in c.lower())
            top_stores = df[store_col].astype(str).value_counts().head(3).index.tolist()
            summary_lines.append(f"\n**Top Stores:** {', '.join(top_stores)}")

        if any("dept" in c.lower() or "category" in c.lower() for c in df.columns):
            dept_col = next(c for c in df.columns if "dept" in c.lower() or "category" in c.lower())
            top_depts = df[dept_col].astype(str).value_counts().head(3).index.tolist()
            summary_lines.append(f"**Top Departments/Categories:** {', '.join(top_depts)}")
    except Exception:
        pass

    # Mention if there’s sales or revenue
    if any("sales" in c.lower() or "revenue" in c.lower() for c in df.columns):
        summary_lines.append("\nIt appears to track **sales or revenue** across stores and departments over time.")

    return "\n".join(summary_lines)

def try_direct_lookup(df, query):
    """
    Advanced programmatic lookup returning a direct answer string if possible.
<<<<<<< HEAD
    Tries to find store/department/date patterns and return aggregate.
    """
    try:
        if df is None or df.empty:
            return None

        store_match = re.search(r"store[_\s-]*([0-9a-zA-Z]+)", query, re.IGNORECASE)
        dept_match = re.search(r"depart(?:ment)?[_\s-]*([a-zA-Z0-9 &]+)", query, re.IGNORECASE)
        date_match = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2})", query)
        # fallback dd-mm-yyyy
        if not date_match:
            date_match = re.search(r"(\d{2}[-/]\d{2}[-/]\d{4})", query)

        if not date_match and not store_match and not dept_match:
            return None

        date_val = None
        if date_match:
            try:
                date_val = pd.to_datetime(date_match.group(1), dayfirst=False, errors="coerce")
            except Exception:
                try:
                    date_val = pd.to_datetime(date_match.group(1), dayfirst=True, errors="coerce")
                except Exception:
                    date_val = None

        df_copy = df.copy()

        store_col = next((c for c in df_copy.columns if "store" in c.lower()), None)
        dept_col = next((c for c in df_copy.columns if "dept" in c.lower() or "department" in c.lower() or "category" in c.lower()), None)
        date_col = next((c for c in df_copy.columns if "date" in c.lower() or "ds" in c.lower()), None)
        sales_col = next((c for c in df_copy.columns if any(x in c.lower() for x in ["sales", "revenue", "amount"])), None)

        if date_col and date_val is not None:
            try:
                df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors="coerce")
                df_copy = df_copy[df_copy[date_col].dt.normalize() == date_val.normalize()]
            except Exception:
                pass

        if store_match and store_col:
            store_query = store_match.group(1).lower().replace("_", "").replace("-", "")
            df_copy = df_copy[df_copy[store_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True).str.contains(store_query, na=False)]

        if dept_match and dept_col:
            dept_query = dept_match.group(1).lower().replace("_", "").replace("-", "")
            df_copy = df_copy[df_copy[dept_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True).str.contains(dept_query, na=False)]

        if df_copy.empty:
            return None

        if sales_col:
            try:
                total = pd.to_numeric(df_copy[sales_col], errors="coerce").fillna(0).sum()
                return f"📊 Total {sales_col} for the filters is {total:.2f} ({len(df_copy)} records)."
            except Exception:
                return f"✅ Found {len(df_copy)} records for the filters."
        else:
            return f"✅ Found {len(df_copy)} records for the filters."

    except Exception:
        return None

=======
    """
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
    dept_col = next((c for c in df_copy.columns if "dept" in c.lower() or "department" in c.lower()), None)
    date_col = next((c for c in df_copy.columns if "date" in c.lower() or "ds" in c.lower()), None)
    sales_col = next((c for c in df_copy.columns if "sales" in c.lower() or "amount" in c.lower() or "revenue" in c.lower()), None)

    # If we cannot detect these, give up to LLM (we want dynamic detection but still need basic columns)
    if not (date_col and sales_col):
        return None

    # Normalize and filter
    try:
        df_copy[date_col] = pd.to_datetime(df_copy[date_col], errors="coerce")
    except Exception:
        pass

    if store_col:
        df_copy[store_col] = df_copy[store_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True)
    if dept_col:
        df_copy[dept_col] = df_copy[dept_col].astype(str).str.lower().str.replace(r"[_\s-]+", "", regex=True)

    store_query = store_match.group(1).lower().replace("_", "").replace("-", "") if store_match else None
    dept_query = dept_match.group(1).lower().replace("_", "").replace("-", "") if dept_match else None

    filtered = df_copy[df_copy[date_col] == date_val]

    if store_query and store_col:
        filtered = filtered[filtered[store_col].str.contains(store_query, na=False)]
    if dept_query and dept_col:
        filtered = filtered[filtered[dept_col].str.contains(dept_query, na=False)]

    if not filtered.empty:
        try:
            val = filtered[sales_col].sum()
            store_name = store_match.group(1).upper() if store_match else "All Stores"
            dept_name = dept_match.group(1).capitalize() if dept_match else "All Departments"
            return f"📊 On {date_val.date()}, total sales for **{dept_name}** in **{store_name}** was **{val:.2f}** ({len(filtered)} records)."
        except Exception:
            return None

    return None

# ---------------- OpenRouter/OpenAI fallback wrapper (kept) ----------------
API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")

def call_openrouter_llm(question, context_text, api_key=API_KEY):
    """
    Fallback to OpenRouter/OpenAI compatible client. Returns plain string.
    """
    if not api_key:
        raise RuntimeError("No API key set for OpenRouter/OpenAI fallback")

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

    system_prompt = (
        "You are a professional business data analyst. Use only the dataset context provided. "
        "If the requested information cannot be derived from the dataset context, respond exactly with: NOT_IN_DATASET. "
        "Provide concise, factual, business-oriented answers, include units for numeric outputs."
    )
    user_prompt = f"Dataset context:\n{context_text}\n\nUser question:\n{question}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    response = client.chat.completions.create(
        model="meta-llama/llama-3.1-8b-instruct",
        messages=messages,
        max_tokens=700,
        temperature=0.0,
    )
    try:
        answer = response.choices[0].message.content.strip()
        return answer
    except Exception:
        return extract_autogen_text(response)

>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e
# ---------------- Main Streamlit UI (preserving all previous logic) ----------------
st.set_page_config(page_title="📦 Supply Chain Forecasting + Smart Analyst Bot", layout="wide")
st.title("📦 Supply Chain Forecasting Dashboard")

st.markdown("""
Upload your data to predict demand, spot performance trends, and get clear, actionable insights. 
<<<<<<< HEAD
The Smart Analyst Bot uses FAISS (RAG) and a data-query agent first, then AutoGen agents and LLM fallback.
=======
The Smart Analyst Bot uses FAISS (RAG) and a chat helper for data-specific answers.
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e
""")

# Tabs as before
tabs = st.tabs(["📂 Upload Data", "📈 Forecast", "💬 Smart Analyst Bot"])

# --- Upload Data Tab ---
with tabs[0]:
    st.markdown("### Step 1: Upload Your Data File")
    uploaded_file = st.file_uploader("📂 Upload your dataset", type=None)

    if uploaded_file:
        df = read_any_file(uploaded_file)
        if df is not None:
            # show complete dataset (not just preview)
            st.subheader("📘 Complete Dataset")
            st.dataframe(df, height=600)
            st.session_state.df_raw = df

<<<<<<< HEAD
            # Add rebuild button and auto-build
            col1, col2 = st.columns([1, 4])
            with col1:
                if st.button("🔁 Rebuild embeddings (force)"):
                    try:
                        # prefer ensure_faiss_for_df if available
                        if ensure_faiss_for_df is not None:
                            idx, chunks = ensure_faiss_for_df(df, force_rebuild=True)
                        else:
                            idx, chunks = rebuild_faiss_index_for_df(df)
                        st.session_state.index = idx
                        st.session_state.chunks = chunks
                        st.success("✅ FAISS index rebuilt (forced).")
                    except Exception as e:
                        st.error(f"Failed to rebuild FAISS index: {e}")

            with st.spinner("🔍 Building FAISS vector index for Smart Analyst Bot..."):
                try:
                    # Ensure FAISS for entire dataset (row-wise)
                    if ensure_faiss_for_df is not None:
                        idx, chunks = ensure_faiss_for_df(df)
                    else:
                        idx, chunks = rebuild_faiss_index_for_df(df)
                    st.session_state.index = idx
                    st.session_state.chunks = chunks
                    st.success("✅ FAISS index successfully rebuilt. Bot is now trained on your dataset!")
                except Exception as e:
                    # fallback to original builder if wrapper fails
                    try:
                        if build_faiss_index is not None:
                            index, chunks = build_faiss_index(df)
                            st.session_state.index = index
                            st.session_state.chunks = chunks
                            st.success("✅ FAISS index successfully built (fallback).")
                        else:
                            st.error(f"Failed to build FAISS index: {e}")
                    except Exception as e2:
                        st.error(f"Failed to build FAISS index: {e} / {e2}")
=======
            with st.spinner("🔍 Building FAISS vector index for Smart Analyst Bot..."):
                try:
                    index, chunks = build_faiss_index(df)
                    st.session_state.index = index
                    st.session_state.chunks = chunks
                    st.success("✅ FAISS index successfully rebuilt. Bot is now trained on your dataset!")
                except Exception as e:
                    st.error(f"Failed to build FAISS index: {e}")
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e

# --- Forecast Tab ---
with tabs[1]:
    if "df_raw" in st.session_state:
        df_raw = st.session_state.df_raw.copy()
        st.markdown("### Step 2: Forecast Settings & Results")

        # detect candidate store/department columns
        store_candidates = [c for c in df_raw.columns if any(k in c.lower() for k in ["store", "shop", "location", "branch", "outlet", "zone"])]
        dept_candidates = [c for c in df_raw.columns if any(k in c.lower() for k in ["dept", "department", "category", "cat", "segment"])]

        if store_candidates:
            store_col = store_candidates[0]
            stores = sorted(df_raw[store_col].astype(str).unique())
            selected_store = st.selectbox("Select Store (or All)", ["All"] + stores, index=0)
        else:
            store_col = None
            selected_store = "All"

        if dept_candidates:
            dept_col = dept_candidates[0]
            depts = sorted(df_raw[dept_col].astype(str).unique())
            selected_dept = st.selectbox("Select Department (or All)", ["All"] + depts, index=0)
        else:
            dept_col = None
            selected_dept = "All"

        filtered = df_raw.copy()
        if store_col and selected_store != "All":
            filtered = filtered[filtered[store_col].astype(str) == selected_store]
        if dept_col and selected_dept != "All":
            filtered = filtered[filtered[dept_col].astype(str) == selected_dept]

        st.subheader("🔎 Filtered Dataset")
        st.dataframe(filtered, height=400)

        prepared = prepare_data_for_prophet(filtered)
        if prepared is None:
            st.error("Could not autodetect date/target columns in the filtered dataset. Make sure date & sales columns exist.")
        else:
            with st.expander("⚙️ Prophet Parameters", expanded=False):
                freq = st.selectbox("Resample Frequency", ["D", "W", "M"], index=0)
                periods = st.slider("Forecast Horizon (days)", 7, 90, 30)

            df_resampled = prepared.resample(freq, on="ds").sum(numeric_only=True).reset_index()
            m, forecast = generate_forecast(df_resampled, periods, freq,)
            forecast_tail = forecast.tail(periods)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
            forecast_tail.columns = ["Date", "Forecast", "Lower", "Upper"]

            st.subheader("🔮 Forecast Results")
            st.dataframe(forecast_tail)

            try:
                recent_actual = df_resampled["y"].iloc[-periods:].values
                recent_pred = forecast.tail(periods)["yhat"].values
                mae, rmse, mape = compute_metrics(recent_actual, recent_pred)
            except Exception:
                mae = rmse = mape = np.nan

            st.write("### 📊 Model Performance")
            c1, c2, c3 = st.columns(3)
            c1.metric("MAE", f"{mae:.2f}" if not np.isnan(mae) else "N/A")
            c2.metric("RMSE", f"{rmse:.2f}" if not np.isnan(rmse) else "N/A")
            c3.metric("MAPE", f"{mape:.2f}%" if not np.isnan(mape) else "N/A")

            st.markdown("### 📉 Forecast Visualization")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df_resampled["ds"], y=df_resampled["y"], mode="lines+markers", name="Actual"))
            fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], mode="lines", name="Forecast"))
<<<<<<< HEAD
            st.plotly_chart(fig, width='stretch')
=======
            st.plotly_chart(fig, use_container_width=True)
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e

            st.write("### 🔍 Prophet Components (Trend, Weekly, Yearly)")
            try:
                comps = m.plot_components(forecast)
                st.pyplot(comps)
            except Exception as e:
                st.info(f"Could not display components: {e}")

            bullets, growth = generate_summary_alerts(df_resampled, forecast_tail.rename(columns={"Lower": "Lower Bound", "Upper": "Upper Bound"}))
            st.metric("Forecast Growth (%)", f"{growth:+.1f}")
            for b in bullets:
                st.info(b)

            # ✅ PDF Download
            if st.button("📄 Download Forecast PDF Report"):
                store_name = str(selected_store or "Store")
                dept_name = str(selected_dept or "Dept")
                filename = create_pdf(store_name, dept_name, forecast_tail, bullets, f"{store_name}_{dept_name}_Forecast.pdf")
                with open(filename, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode()
                st.markdown(f'<a href="data:application/pdf;base64,{b64}" download="{filename}">📥 Click to Download PDF</a>', unsafe_allow_html=True)

    else:
        st.info("Please upload a dataset first in the 'Upload Data' tab.")

<<<<<<< HEAD
# --- Smart Analyst Bot --- (uses Data Query Agent first, then agents/RAG/LLM fallback)
with tabs[2]:
    st.markdown("### 💬 Smart Analyst Bot (FAISS RAG + Data Query Agent + AutoGen agents)")

    # Check dataset
    if "df_raw" not in st.session_state or st.session_state.df_raw is None:
        st.warning("⚠️ Please upload a dataset first.")
    else:
        # --- Ensure chat history session state ---
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        df_context = st.session_state.get("df_raw")

        # --- User Input ---
        user_query = st.text_input("Ask anything about your dataset or forecast:")
        ask_button = st.button("Ask")

        # --- Imports ---
        from data_query_agent import perform_direct_lookup, ensure_faiss_for_df
        from autogen_agents import run_agent_query  # multi-agent pipeline
        from rag_helper import search_faiss_index
        from llm_helper import call_openrouter_llm

        # --- Main Logic ---
        if user_query and ask_button:
            with st.spinner("🤔 Thinking..."):
                try:
                    # 1️⃣ Try direct pandas-based lookup first
                    direct = perform_direct_lookup(df_context, user_query)

                    if direct.get("found"):
                        answer_text = direct["answer"]
                        meta = {"path": "pandas_direct", **direct.get("meta", {})}
                    else:
                        # 2️⃣ Ensure FAISS exists for the dataset (rebuild if missing)
                        index = st.session_state.get("index")
                        chunks = st.session_state.get("chunks")

                        if index is None or chunks is None:
                            st.info("🔄 Building FAISS index for your dataset...")
                            index, chunks = ensure_faiss_for_df(df_context)
                            st.session_state.index = index
                            st.session_state.chunks = chunks

                        # 3️⃣ Run agent pipeline (RAG + LLM + Autogen)
                        answer, meta = run_agent_query(
                            user_query,
                            df=df_context,
                            index=st.session_state.get("index"),
                            texts=st.session_state.get("chunks"),
                        )
                        answer_text = answer

                        # If the model admits it’s not in dataset
                        if isinstance(answer_text, str) and "NOT_IN_DATASET" in answer_text:
                            answer_text = "❌ The requested info is not in the uploaded dataset."

                    # --- Display the result ---
                    st.markdown("### 🤖 Smart Analyst Response")
                    st.info(answer_text)

                    # --- Provenance section ---
                    if meta:
                        st.markdown("### 🧾 Provenance")
                        st.caption(f"Path used: **{meta.get('path', 'unknown')}**")

                    # --- Save chat history ---
                    st.session_state.chat_history.append({
                        "query": user_query,
                        "answer": answer_text,
                        "meta": meta,
                    })

                except Exception as e:
                    st.error(f"❌ Error while processing: {e}")
=======
# --- Smart Analyst Bot ---
with tabs[2]:
    st.markdown("### 💬 Smart Analyst Bot (RAG + FAISS + chat_with_data)")

    if "df_raw" not in st.session_state:
        st.warning("⚠️ Please upload a dataset first.")
    else:
        import inspect
        from chat_interface import chat_with_data, extract_autogen_text
        from rag_helper import build_faiss_index, retrieve_similar
        from llm_helper import call_openrouter_llm
        import json

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        user_query = st.text_input("Ask anything about your dataset or forecast:")
        ask_button = st.button("Ask")

        if user_query and (ask_button or user_query):
            df_context = st.session_state.get("df_raw")
            index = st.session_state.get("index")
            chunks = st.session_state.get("chunks")

            with st.spinner("🤔 Thinking..."):
                response_text = None

                # Try using chat_with_data (preferred)
                try:
                    sig = inspect.signature(chat_with_data)
                    params = list(sig.parameters.keys())
                    if len(params) >= 2 and params[0].lower() in ("df", "data", "dataset"):
                        raw_resp = chat_with_data(df_context, user_query, index=index, texts=chunks)
                    elif len(params) >= 2 and params[0].lower() in ("query", "question"):
                        raw_resp = chat_with_data(user_query, df_context, index=index, texts=chunks)
                    else:
                        raw_resp = chat_with_data(df_context, user_query)
                    response_text = extract_autogen_text(raw_resp)
                except Exception as e:
                    response_text = f"⚠️ chat_with_data failed: {e}"
                    try:
                        # fallback RAG + LLM
                        dataset_summary = (
                            f"The dataset has {df_context.shape[0]} rows and {df_context.shape[1]} columns: "
                            + ", ".join(df_context.columns)
                        )
                        context_chunks = []
                        if index is not None and chunks is not None:
                            try:
                                context_chunks = retrieve_similar(user_query, index, chunks)
                            except Exception:
                                pass
                        else:
                            try:
                                idx, ch = build_faiss_index(df_context)
                                st.session_state.index = idx
                                st.session_state.chunks = ch
                                context_chunks = retrieve_similar(user_query, idx, ch)
                            except Exception:
                                pass

                        context_text = dataset_summary + "\n\n" + "\n\n".join(context_chunks[:5])
                        llm_resp = call_openrouter_llm(user_query, context_text)
                        response_text = extract_autogen_text(llm_resp)
                    except Exception as e2:
                        response_text = f"❌ Smart Analyst internal error: {e2}"

            # Ensure text (no object leakage)
            try:
                if isinstance(response_text, (dict, list)):
                    response_text = json.dumps(response_text, indent=2)
                elif not isinstance(response_text, str):
                    response_text = extract_autogen_text(response_text)
                if response_text.startswith("<autogen") or "RunResponse" in response_text:
                    response_text = extract_autogen_text(response_text)
            except Exception:
                pass

            # Handle NOT_IN_DATASET signal
            if "NOT_IN_DATASET" in str(response_text):
                response_text = (
                    "❌ The requested information is not available in the uploaded dataset.\n\n"
                    "Suggestions:\n"
                    "- Ensure your dataset has date/store/sales columns named clearly.\n"
                    "- Ask a direct data question like 'sales on 2024-01-01'.\n"
                    "- Upload a dataset with the required fields and try again."
                )

            # Record & Display
            st.session_state.chat_history.append((user_query, response_text))
            st.info(f"🤖 Smart Analyst:\n\n{response_text}")

        # Display chat history
        if st.session_state.chat_history:
            st.markdown("### 🗨️ Chat History")
            for q, a in reversed(st.session_state.chat_history):
                st.markdown(f"**🧑 You:** {q}**")
                st.markdown(f"**🤖 Smart Analyst:** {a}**")
                st.markdown("---")
>>>>>>> 64326a90577ee913f081b89a8c11308d1c1d624e
