import os
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from data_generator import generate_transactions
from preprocessing import categorize, preprocess, train_categorizer
from anomaly_detection import (
    compare_detectors,
    detect_anomalies,
    evaluate_against_ground_truth,
    explain_anomaly,
)
from llm_insights import generate_insights


FINPULSE_ICON = (Path(__file__).parent / "assets" / "finpulse-favicon.svg").read_text(encoding="utf-8")
st.set_page_config(page_title="FinPulse | Spending signals", page_icon=FINPULSE_ICON, layout="wide")

dark_mode = st.sidebar.toggle("Dark mode", key="dark_mode", value=False)
theme_values = {
    "INK": "#E7EEF8" if dark_mode else "#17243A",
    "MUTED": "#A7B4C6" if dark_mode else "#728097",
    "LINE": "#29384C" if dark_mode else "#E6EBF2",
    "CANVAS": "#0B1220" if dark_mode else "#F4F7FB",
    "SURFACE": "#121D2E" if dark_mode else "#FFFFFF",
    "GRID": "#26364A" if dark_mode else "#E9EEF4",
    "CHART_INK": "#B8C5D6" if dark_mode else "#536176",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { --ink:$INK; --muted:$MUTED; --line:$LINE; --canvas:$CANVAS; --surface:$SURFACE; --grid:$GRID; --chart-ink:$CHART_INK; }
    .stApp { background:var(--canvas); color:var(--ink); }
    [data-testid="stHeader"] { background:var(--canvas); }
    [data-testid="stAppViewContainer"] > .main .block-container { max-width:1420px; padding-top:2rem; padding-bottom:3rem; }
    [data-testid="stSidebar"] { background:#10213a; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#bfd0de; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 { color:#fff; }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"], [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color:#e7eef8 !important; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
    h1, h2, h3 { font-family:'Manrope',sans-serif; color:var(--ink); }
    .hero { padding:2rem 2.2rem 1.9rem; border-radius:22px; color:white; margin:0 0 1.3rem;
      background:radial-gradient(circle at 86% 8%,rgba(87,219,204,.32),transparent 27%),linear-gradient(118deg,#10213a 0%,#183a59 61%,#0f777e 100%);
      box-shadow:0 16px 36px rgba(22,49,77,.14); }
    .hero-kicker { text-transform:uppercase; letter-spacing:.15em; font-size:.68rem; font-weight:700; color:#8fe1d7; margin-bottom:.75rem; }
    .hero h1 { color:#fff; font-size:clamp(1.85rem,3vw,2.55rem); line-height:1.12; margin:0 0 .55rem; letter-spacing:-.04em; }
    .hero p { color:#d1e1eb; max-width:670px; margin:0; font-size:.98rem; }
    .hero-chip { display:inline-block; margin-top:1.2rem; border:1px solid rgba(255,255,255,.2); border-radius:999px; padding:.35rem .7rem; color:#e5f4f4; font-size:.75rem; background:rgba(255,255,255,.08); }
    [data-testid="stMetric"] { background:var(--surface); border:1px solid var(--line); border-radius:15px; padding:1rem 1.1rem; box-shadow:0 5px 16px rgba(30,51,76,.08); }
    [data-testid="stMetricLabel"] p { color:var(--muted); font-size:.77rem; font-weight:600; }
    [data-testid="stMetricValue"] { color:var(--ink); font-family:'Manrope',sans-serif; }
    [data-testid="stTabs"] { margin-top:1.4rem; }
    [data-testid="stTabs"] button { font-weight:600; }
    [data-testid="stTabs"] button[role="tab"] { color:var(--muted); }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:#0f8b8d; }
    [data-testid="stExpander"] { background:var(--surface); border:1px solid var(--line); border-radius:12px; }
    div[data-testid="stCaptionContainer"] { color:var(--muted); }
    [data-baseweb="select"] > div, [data-testid="stTextInput"] input { background:var(--surface); color:var(--ink); border-color:var(--line); }
    .section-note { color:var(--muted); margin-top:-.55rem; margin-bottom:1rem; }
    .stButton > button { border-radius:10px; font-weight:600; }
    @media (max-width:700px) { [data-testid="stAppViewContainer"] > .main .block-container { padding:1rem 1rem 2rem; } .hero { padding:1.5rem; border-radius:17px; } }
    </style>
    """.replace("$INK", theme_values["INK"]).replace("$MUTED", theme_values["MUTED"]).replace("$LINE", theme_values["LINE"]).replace("$CANVAS", theme_values["CANVAS"]).replace("$SURFACE", theme_values["SURFACE"]).replace("$GRID", theme_values["GRID"]).replace("$CHART_INK", theme_values["CHART_INK"]),
    unsafe_allow_html=True,
)


@st.cache_data
def load_and_process(n_months, anomaly_rate):
    raw = generate_transactions(n_months=n_months, anomaly_rate=anomaly_rate)
    cleaned = preprocess(raw)
    validation_report = cleaned.attrs.get("validation_report", {})
    pipeline, clf_report = train_categorizer(cleaned)
    preds, confidences = categorize(pipeline, cleaned["merchant_clean"])
    cleaned["category"] = preds
    cleaned["category_confidence"] = confidences
    featured, _ = detect_anomalies(cleaned)
    eval_metrics = evaluate_against_ground_truth(featured)
    return featured, validation_report, clf_report, eval_metrics


def load_uploaded_transactions(file_bytes, date_column, merchant_column, amount_column):
    """Normalize a user's CSV into the same schema used by the demo pipeline."""
    uploaded = pd.read_csv(pd.io.common.BytesIO(file_bytes))
    raw = pd.DataFrame({
        "txn_id": range(1, len(uploaded) + 1),
        "raw_date": uploaded[date_column],
        "raw_merchant": uploaded[merchant_column],
        "raw_amount": uploaded[amount_column],
    })
    cleaned = preprocess(raw)
    validation_report = cleaned.attrs.get("validation_report", {})
    if cleaned.empty:
        raise ValueError("No rows had a usable date, merchant description, and amount. Check the column mapping and file contents.")

    # Uploaded data has no labels, so use the demo's labeled merchants to fit
    # the existing text categorizer and do not report synthetic-data metrics.
    training = preprocess(generate_transactions(n_months=6, anomaly_rate=0.03))
    pipeline, clf_report = train_categorizer(training)
    preds, confidences = categorize(pipeline, cleaned["merchant_clean"])
    cleaned["category"] = preds
    cleaned["category_confidence"] = confidences
    featured, _ = detect_anomalies(cleaned)
    return featured, validation_report, clf_report


with st.sidebar:
    st.markdown("### FinPulse")
    data_source = st.radio("Transaction data", ["Synthetic demo", "Upload CSV"], horizontal=False)
    if data_source == "Synthetic demo":
        st.caption("Explore a generated transaction history.")
        n_months = st.slider("History length", 2, 12, 6, format="%d months")
        anomaly_rate = st.slider("Injected anomaly rate", 0.01, 0.08, 0.03, step=0.01, format="%.2f")
        st.caption("Synthetic data includes labels for model evaluation.")
    else:
        st.caption("Upload a CSV with a date, merchant or description, and signed amount column.")
        uploaded_file = st.file_uploader("Choose transaction CSV", type=["csv"])


if data_source == "Synthetic demo":
    df, validation_report, clf_report, eval_metrics = load_and_process(n_months, anomaly_rate)
    source_label = f"Synthetic demo data · {n_months} month view"
else:
    if uploaded_file is None:
        st.info("Choose a CSV file in the sidebar to view your transactions. The app processes it for this session and does not write the original file to storage.")
        st.stop()
    try:
        csv_preview = pd.read_csv(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()
    if csv_preview.empty or len(csv_preview.columns) < 3:
        st.error("The CSV needs at least three columns: date, merchant/description, and amount.")
        st.stop()
    with st.sidebar:
        st.markdown("**Match your CSV columns**")
        csv_columns = list(csv_preview.columns)
        date_column = st.selectbox("Date column", csv_columns, index=0)
        merchant_column = st.selectbox("Merchant or description column", csv_columns, index=min(1, len(csv_columns) - 1))
        amount_column = st.selectbox("Signed amount column", csv_columns, index=min(2, len(csv_columns) - 1))
        st.caption("Use negative values for spending and positive values for income. If your bank separates debit and credit columns, combine them into one signed amount column first.")
    try:
        df, validation_report, clf_report = load_uploaded_transactions(
            uploaded_file.getvalue(), date_column, merchant_column, amount_column
        )
    except Exception as exc:
        st.error(f"Could not process the selected columns: {exc}")
        st.stop()
    eval_metrics = None
    anomaly_rate = 0.03
    n_months = 6
    source_label = f"Uploaded CSV · {len(df):,} valid transactions"
spend_df = df[df["category"] != "Income"].copy()
spend_df["amount"] = spend_df["amount"].abs()
cat_totals = spend_df.groupby("category", as_index=False)["amount"].sum().sort_values("amount", ascending=False)
anomalies = df[df["predicted_anomaly"]].sort_values("anomaly_score")
top_category = cat_totals.iloc[0] if not cat_totals.empty else {"category": "—", "amount": 0}

st.markdown(
    f"""
    <section class="hero">
      <div class="hero-kicker">FinPulse · transaction intelligence</div>
      <h1>Spending, with signals.</h1>
      <p>Turn messy transaction descriptions into a clear view of category trends and records worth a closer look.</p>
      <span class="hero-chip">{source_label}</span>
    </section>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Transactions", f"{validation_report.get('rows_out', len(df)):,}", help="Rows retained after validation")
m2.metric(f"Top category · {top_category['category']}", f"${top_category['amount']:,.0f}")
m3.metric("Flagged for review", f"{len(anomalies):,}", help="Model flags; not fraud determinations")
m4.metric("Detector F1", f"{eval_metrics['f1']:.3f}" if eval_metrics else "N/A", help="Measured against injected labels in this synthetic dataset; not available for unlabeled uploads")

overview_tab, review_tab, methods_tab, insights_tab = st.tabs(["Overview", "Investigate flags", "Models & data", "AI insights"])

with overview_tab:
    st.subheader("Where the money goes")
    st.markdown('<div class="section-note">Spend is shown as positive dollars; income is excluded from these charts.</div>', unsafe_allow_html=True)
    left, right = st.columns([1.25, .75], gap="large")
    palette = ["#0F8B8D", "#2C6E9B", "#7B6DC9", "#E1A74E", "#D66B63", "#5D9A72", "#4D7592", "#B879A2", "#8F9A4D"]
    with left:
        bar = px.bar(cat_totals.sort_values("amount"), x="amount", y="category", orientation="h", color="category", color_discrete_sequence=palette, labels={"amount": "Total spend ($)", "category": ""})
        bar.update_layout(showlegend=False, height=370, margin=dict(l=8, r=18, t=18, b=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="DM Sans, sans-serif", color=theme_values["CHART_INK"]))
        bar.update_xaxes(showgrid=True, gridcolor=theme_values["GRID"], zeroline=False, tickprefix="$", tickformat="~s")
        bar.update_yaxes(showgrid=False, categoryorder="total ascending")
        st.plotly_chart(bar, use_container_width=True, config={"displayModeBar": False})
    with right:
        donut = px.pie(cat_totals, names="category", values="amount", hole=.68, color_discrete_sequence=palette)
        donut.update_traces(textposition="outside", textinfo="percent", hovertemplate="%{label}<br>$%{value:,.0f}<extra></extra>")
        donut.update_layout(height=370, showlegend=True, legend=dict(orientation="h", y=-.08, x=0), margin=dict(l=8, r=8, t=18, b=30), paper_bgcolor="rgba(0,0,0,0)", font=dict(family="DM Sans, sans-serif", color=theme_values["CHART_INK"]))
        st.plotly_chart(donut, use_container_width=True, config={"displayModeBar": False})

    st.subheader("Monthly rhythm")
    df["month"] = df["date"].dt.to_period("M").astype(str)
    trend_df = spend_df.assign(month=df.loc[spend_df.index, "month"]).groupby(["month", "category"], as_index=False)["amount"].sum()
    trend = px.line(trend_df, x="month", y="amount", color="category", markers=True, color_discrete_sequence=palette, labels={"month": "", "amount": "Spend ($)", "category": "Category"})
    trend.update_traces(line=dict(width=2.5), marker=dict(size=6))
    trend.update_layout(height=350, hovermode="x unified", margin=dict(l=8, r=18, t=18, b=12), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="DM Sans, sans-serif", color=theme_values["CHART_INK"]), legend=dict(orientation="h", y=1.12, x=0))
    trend.update_yaxes(showgrid=True, gridcolor=theme_values["GRID"], zeroline=False, tickprefix="$", tickformat="~s")
    trend.update_xaxes(showgrid=False)
    st.plotly_chart(trend, use_container_width=True, config={"displayModeBar": False})

with review_tab:
    st.subheader("Anomaly investigation")
    st.markdown('<div class="section-note">A model flag is a prompt for review, not a fraud determination.</div>', unsafe_allow_html=True)
    if eval_metrics:
        st.caption(f"On this synthetic sample: precision {eval_metrics['precision']:.3f} · recall {eval_metrics['recall']:.3f} · F1 {eval_metrics['f1']:.3f} · {eval_metrics['n_true_anomalies']} injected labels · {eval_metrics['n_flagged']} flags")
    else:
        st.caption("These are model flags on your uploaded data. There are no ground-truth labels, so precision, recall, and F1 are not available.")
    if anomalies.empty:
        st.info("No transactions were flagged with these settings.")
    else:
        review_key = f"anomaly_reviews_{data_source}_{n_months}_{anomaly_rate:.2f}"
        if review_key not in st.session_state:
            st.session_state[review_key] = {}
        review_state = st.session_state[review_key]
        review_labels = ["Unreviewed", "Likely unusual", "Likely normal", "Needs more context"]
        reviewed = sum(value != "Unreviewed" for value in review_state.values())
        likely_normal = sum(value == "Likely normal" for value in review_state.values())
        a, b, c = st.columns(3)
        a.metric("In queue", len(anomalies))
        b.metric("Reviewed this session", reviewed)
        c.metric("Marked likely normal", likely_normal)
        for _, row in anomalies.iterrows():
            txn_id = int(row["txn_id"])
            status_key = str(txn_id)
            amount_label = f"-${abs(row['amount']):,.2f}" if row["amount"] < 0 else f"${row['amount']:,.2f}"
            with st.expander(f"{row['date']:%b %d, %Y}  ·  {row['merchant_clean']}  ·  {amount_label}"):
                evidence = explain_anomaly(row, df)
                info, choice = st.columns([1.55, .75], gap="large")
                with info:
                    st.markdown(f"**{row['category']}**  ·  score `{row['anomaly_score']:.3f}`")
                    st.write(evidence["amount_context"])
                    st.write(evidence["merchant_context"])
                    st.caption(evidence["model_context"].replace("generated dataset", "uploaded dataset"))
                with choice:
                    selected = st.selectbox("Your assessment", review_labels, index=review_labels.index(review_state.get(status_key, "Unreviewed")), key=f"review_{review_key}_{status_key}")
                    review_state[status_key] = selected
        with st.expander("View all flagged rows"):
            st.dataframe(anomalies[["date", "merchant_clean", "category", "amount", "anomaly_score"]].rename(columns={"merchant_clean": "merchant"}).style.format({"amount": lambda value: f"-${abs(value):,.2f}" if value < 0 else f"${value:,.2f}", "anomaly_score": "{:.3f}"}), use_container_width=True)

with methods_tab:
    st.subheader("Compare detection methods")
    if eval_metrics:
        st.markdown('<div class="section-note">All scores below use the generated labels. They are not real-world performance estimates.</div>', unsafe_allow_html=True)
        comparison_df = compare_detectors(df, contamination=anomaly_rate)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
    else:
        st.markdown('<div class="section-note">Uploaded transactions are unlabeled, so detector comparison scores are hidden. You can still inspect categories, confidence, and validation results below.</div>', unsafe_allow_html=True)
    col_model, col_validation = st.columns(2, gap="large")
    with col_model:
        with st.expander("Categorizer report", expanded=True):
            st.metric("Held-out accuracy (synthetic test set)", f"{clf_report['accuracy'] * 100:.1f}%")
            if data_source == "Upload CSV":
                st.caption("This score is from a synthetic held-out sample. Uploaded merchants are categorized by the same model, but their category accuracy has not been measured.")
            st.json({k: v for k, v in clf_report.items() if k in ("macro avg", "weighted avg")})
    with col_validation:
        with st.expander("Data validation report", expanded=True):
            st.metric("Rows dropped", validation_report.get("rows_dropped", 0))
            st.json(validation_report)

with insights_tab:
    st.subheader("AI-generated notes")
    st.markdown('<div class="section-note">A language model can summarize the displayed totals and flags. No API key is needed for the demo.</div>', unsafe_allow_html=True)
    if data_source == "Upload CSV":
        st.warning("If you enter an API key and generate live notes, category totals and the flagged transaction details (including merchant descriptions) are sent to OpenAI. Mock mode stays on this app.")
    with st.expander("Use a personal OpenAI API key (optional)"):
        api_key_input = st.text_input("API key", type="password", help="Used only for this request. The built-in mock mode works without a key.")
    if st.button("Generate spending notes", type="primary"):
        with st.spinner("Preparing your notes…"):
            insights = generate_insights(cat_totals, anomalies, eval_metrics, api_key=api_key_input or None)
        st.caption(f"Mode: {insights.get('_mode', 'unknown')}")
        st.info(insights["summary"])
        for item in insights["insights"]:
            icon = "⚠️" if item["severity"] == "warning" else "✦"
            st.markdown(f"**{icon} {item['title']}**  \n{item['detail']}")
        st.caption(insights.get("top_category_note", ""))

st.divider()
st.caption("FinPulse is a portfolio demo. Uploaded CSV files are not written to storage by the app. It does not connect to a bank or provide financial advice.")

