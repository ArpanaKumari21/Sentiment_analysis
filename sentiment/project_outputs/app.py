"""
Streamlit dashboard - Sentiment Analysis on Big Data (PySpark / MLlib)

Run:   streamlit run app.py
Needs: pip install streamlit pandas plotly      (no Spark, Java or Hadoop required)
Data:  dashboard_data.json, created by the export cell (export_for_streamlit.py) at the end of the notebook.
"""
import json
import math
import os
import re

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Sentiment Analysis Dashboard", page_icon="📊", layout="wide")
st.title("📊 Sentiment Analysis on Big Data")
st.caption("Results of the PySpark / Spark MLlib pipeline on the tweets dataset")

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Upload dashboard_data.json", type="json")
    json_path = st.text_input("...or path to the file", "dashboard_data.json")
    st.header("Live prediction")
    model_path = st.text_input("Lightweight model file", "light_model.json")


def load_data():
    if uploaded is not None:
        return json.load(uploaded)
    if os.path.exists(json_path):
        with open(json_path) as fh:
            return json.load(fh)
    return None


data = load_data()
if data is None:
    st.info("Upload **dashboard_data.json** in the sidebar (or put it next to app.py). "
            "It is created by the export cell at the end of the notebook.")
    st.stop()

meta = data.get("meta", {})
labels = meta.get("classes", ["Negative", "Positive"])
final = data.get("final", {})
models_df = pd.DataFrame(data.get("models", []))
colors = (["#d9534f", "#3aa55d"] if len(labels) == 2 else ["#d9534f", "#9ca3af", "#3aa55d"])[:len(labels)]

# ------------------------------------------------------------------ KPIs
k = st.columns(5)
k[0].metric("Training rows", f"{meta.get('train_rows', 0):,}")
k[1].metric("Test rows", f"{meta.get('test_rows', 0):,}")
k[2].metric("Best baseline", meta.get("best_model", "-"))
k[3].metric("Final accuracy", f"{final.get('Accuracy', 0) * 100:.2f}%")
k[4].metric("Final F1", f"{final.get('F1', 0):.4f}")

tab_over, tab_eval, tab_scale, tab_words, tab_try = st.tabs(
    ["Overview", "Evaluation", "Scalability", "Words", "Try it"])

# ------------------------------------------------------------------ Overview
with tab_over:
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Model comparison (test set)")
        metric_opts = [c for c in ["Accuracy", "F1", "Precision", "Recall", "AUC"] if c in models_df.columns]
        chosen = st.multiselect("Metrics", metric_opts, default=metric_opts[:4])
        if chosen:
            fig = px.bar(models_df, x="Model", y=chosen, barmode="group")
            fig.update_layout(yaxis_title="Score", legend_title="")
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(models_df.set_index("Model"), use_container_width=True)
    with right:
        st.subheader("Class distribution")
        cc = pd.DataFrame(data.get("class_counts", []))
        if not cc.empty:
            fig = px.pie(cc, names="sentiment", values="count", hole=0.45,
                         color="sentiment", color_discrete_map=dict(zip(labels, colors)))
            st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ Evaluation
with tab_eval:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion matrix (best baseline)")
        cf = data.get("confusion")
        if cf:
            fig = px.imshow(cf["matrix"], text_auto=",d", color_continuous_scale="Blues",
                            x=[f"Pred {n}" for n in cf["labels"]], y=[f"Actual {n}" for n in cf["labels"]])
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.subheader("Unigrams vs. bigrams")
        bi = pd.DataFrame(data.get("bigram", []))
        if not bi.empty:
            st.dataframe(bi.rename(columns={"index": "Metric"}).set_index("Metric"), use_container_width=True)
        st.subheader("Cross-validation results")
        tune = pd.DataFrame(data.get("tuning", []))
        if not tune.empty:
            st.dataframe(tune, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ Scalability
with tab_scale:
    st.subheader("Training time and accuracy vs. training-set size")
    sc = pd.DataFrame(data.get("scalability", []))
    if not sc.empty:
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=sc["rows"], y=sc["train_time_s"], mode="lines+markers",
                                 name="Training time (s)"), secondary_y=False)
        fig.add_trace(go.Scatter(x=sc["rows"], y=sc["test_accuracy"], mode="lines+markers",
                                 name="Test accuracy", line=dict(dash="dash")), secondary_y=True)
        fig.update_xaxes(title_text="Training rows")
        fig.update_yaxes(title_text="seconds", secondary_y=False)
        fig.update_yaxes(title_text="accuracy", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(sc, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------ Words
with tab_words:
    tw = data.get("top_words", {})
    if tw:
        st.subheader("Most frequent words per class")
        cols = st.columns(len(tw))
        for col, (name, color) in zip(cols, zip(tw.keys(), colors)):
            d = pd.DataFrame(tw[name]).sort_values("count")
            fig = px.bar(d, x="count", y="word", orientation="h", title=name)
            fig.update_traces(marker_color=color)
            col.plotly_chart(fig, use_container_width=True)
    coef = pd.DataFrame(data.get("coefficients", []))
    if not coef.empty:
        st.subheader("Most influential words (logistic regression weights)")
        coef = coef.sort_values("coef")
        fig = px.bar(coef, x="coef", y="word", orientation="h", height=650)
        fig.update_traces(marker_color=[colors[0] if v < 0 else colors[-1] for v in coef["coef"]])
        st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ Try it
def clean_text(t: str) -> str:
    """Same cleaning steps as the notebook (done in Spark there)."""
    t = t.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = t.replace("#", " ")
    t = re.sub(r"&\w+;", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


@st.cache_resource(show_spinner="Loading model...")
def load_light_model(path: str):
    with open(path) as fh:
        m = json.load(fh)
    m["index"] = {w: i for i, w in enumerate(m["vocab"])}
    m["stop"] = set(m["stop_words"])
    return m


def predict_light(m, text):
    """Pure-Python scoring: counts x IDF x coefficient, then the logistic function."""
    counts = {}
    for tok in clean_text(text).split():
        if tok in m["stop"]:
            continue
        i = m["index"].get(tok)
        if i is not None:
            counts[i] = counts.get(i, 0) + 1
    parts = {m["vocab"][i]: c * m["idf"][i] * m["coef"][i] for i, c in counts.items()}
    score = m["intercept"] + sum(parts.values())
    p_pos = 1 / (1 + math.exp(-max(min(score, 35), -35)))
    return p_pos, parts


with tab_try:
    st.subheader("Classify a tweet")
    text = st.text_area("Tweet", "I absolutely love this new phone, the camera is amazing!", height=100)
    if st.button("Predict sentiment", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
        elif not os.path.isfile(model_path):
            st.error(f"File '{model_path}' not found. Create it with the export cell in the notebook "
                     "(light_model.json), put it next to app.py, or set its path in the sidebar.")
        else:
            model = load_light_model(model_path)
            p_pos, parts = predict_light(model, text)
            names = model.get("classes", labels)
            label = names[1] if p_pos >= 0.5 else names[0]
            st.success(f"Predicted sentiment: **{label}**  ({max(p_pos, 1 - p_pos) * 100:.1f}% confidence)")
            st.bar_chart(pd.Series({names[0]: 1 - p_pos, names[1]: p_pos}))
            if parts:
                st.caption("Words that influenced the prediction (positive pushes towards "
                           f"{names[1]}, negative towards {names[0]}):")
                contrib = pd.Series(parts).sort_values()
                st.bar_chart(contrib)
            else:
                st.info("None of the words in this text are in the model vocabulary.")
