import re
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from matplotlib import pyplot as plt
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from wordcloud import WordCloud

st.set_page_config(page_title="CSV Visualizer", layout="wide")

TEXT_FALLBACK_STOPWORDS = {
    "the", "and", "is", "in", "to", "of", "a", "for", "on", "with", "this",
    "that", "it", "as", "an", "are", "be", "or", "by", "from", "at", "was",
    "were", "has", "have", "had", "but", "not", "you", "your", "their", "they",
    "we", "our", "can", "will", "would", "should", "could", "into", "about"
}


def load_df(uploaded_file):
    return pd.read_csv(uploaded_file)


def detect_datetime_columns(df: pd.DataFrame):
    datetime_cols = []
    for col in df.columns:
        if df[col].dtype == "object":
            sample = df[col].dropna().astype(str).head(50)
            if sample.empty:
                continue
            parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().mean() >= 0.7:
                datetime_cols.append(col)
    return datetime_cols


def infer_text_columns(df: pd.DataFrame):
    text_cols = []
    for col in df.select_dtypes(include="object").columns:
        non_null = df[col].dropna().astype(str)
        if non_null.empty:
            continue
        avg_len = non_null.str.len().mean()
        uniq_ratio = min(1.0, non_null.nunique() / max(1, len(non_null)))
        if avg_len > 30 or uniq_ratio > 0.8:
            text_cols.append(col)
    return text_cols


def clean_tokens(series: pd.Series):
    text = " ".join(series.dropna().astype(str).str.lower().tolist())
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = [t for t in text.split() if len(t) > 2 and t not in TEXT_FALLBACK_STOPWORDS]
    return " ".join(tokens)


def download_button_df(df: pd.DataFrame, label: str, filename: str):
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(label, data=csv_bytes, file_name=filename, mime="text/csv")


st.title("Local CSV Visualizer")
st.caption("Upload a CSV and explore charts locally in your browser.")

with st.sidebar:
    st.header("Data")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    use_sample = st.checkbox("Use included sample dataset", value=uploaded_file is None)

if uploaded_file is not None:
    df = load_df(uploaded_file)
    source_name = uploaded_file.name
elif use_sample:
    source_name = "data/sample_ai_vs_human_text.csv"
    df = pd.read_csv(source_name)
else:
    st.info("Upload a CSV or enable the sample dataset.")
    st.stop()

# Basic typing
for col in detect_datetime_columns(df):
    df[col] = pd.to_datetime(df[col], errors="coerce")

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64[ns, UTC]"]).columns.tolist()
object_cols = df.select_dtypes(include="object").columns.tolist()
text_cols = infer_text_columns(df)
cat_cols = [c for c in object_cols if c not in text_cols and df[c].nunique(dropna=True) <= 50]

# Add text length features
for col in text_cols:
    length_col = f"{col}_char_len"
    word_col = f"{col}_word_len"
    if length_col not in df.columns:
        df[length_col] = df[col].fillna("").astype(str).str.len()
    if word_col not in df.columns:
        df[word_col] = df[col].fillna("").astype(str).str.split().str.len()

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

st.subheader("Overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(df):,}")
c2.metric("Columns", f"{len(df.columns):,}")
c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
c4.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")

with st.expander("Column summary", expanded=False):
    summary = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "non_null": [int(df[c].notna().sum()) for c in df.columns],
        "missing": [int(df[c].isna().sum()) for c in df.columns],
        "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    st.dataframe(summary, use_container_width=True)
    download_button_df(summary, "Download column summary", "column_summary.csv")

st.subheader("Preview")
st.dataframe(df.head(50), use_container_width=True)

# Tabs
show_text_tab = len(text_cols) > 0
base_tabs = ["Quality", "Numeric", "Categorical", "Time"]
if show_text_tab:
    base_tabs.append("Text")
base_tabs.append("Custom chart")

tabs = st.tabs(base_tabs)

tab_idx = 0
with tabs[tab_idx]:
    st.markdown("### Missing data")
    missing_df = df.isna().astype(int)
    if missing_df.shape[1] <= 60:
        fig = px.imshow(missing_df.T, aspect="auto", labels={"x": "row", "y": "column", "color": "missing"})
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)
    else:
        miss = df.isna().mean().sort_values(ascending=False).reset_index()
        miss.columns = ["column", "missing_rate"]
        fig = px.bar(miss.head(30), x="missing_rate", y="column", orientation="h", title="Top 30 columns by missing rate")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Duplicate rows")
    if df.duplicated().any():
        dup = df[df.duplicated()].head(20)
        st.dataframe(dup, use_container_width=True)
    else:
        st.success("No duplicate rows found.")

tab_idx += 1
with tabs[tab_idx]:
    st.markdown("### Numeric distributions")
    if not numeric_cols:
        st.info("No numeric columns found.")
    else:
        selected_num = st.selectbox("Numeric column", numeric_cols, key="num_col")
        fig = px.histogram(df, x=selected_num, nbins=40, marginal="box", title=f"Distribution of {selected_num}")
        st.plotly_chart(fig, use_container_width=True)

        if len(numeric_cols) >= 2:
            st.markdown("### Correlation heatmap")
            corr = df[numeric_cols].corr(numeric_only=True)
            fig = px.imshow(corr, text_auto=".2f", aspect="auto", title="Correlation matrix")
            fig.update_layout(height=650)
            st.plotly_chart(fig, use_container_width=True)

tab_idx += 1
with tabs[tab_idx]:
    st.markdown("### Categorical breakdown")
    if not cat_cols:
        st.info("No compact categorical columns found.")
    else:
        selected_cat = st.selectbox("Categorical column", cat_cols, key="cat_col")
        counts = df[selected_cat].fillna("<missing>").value_counts().reset_index()
        counts.columns = [selected_cat, "count"]
        fig = px.bar(counts.head(30), x="count", y=selected_cat, orientation="h", title=f"Top values for {selected_cat}")
        st.plotly_chart(fig, use_container_width=True)

        if numeric_cols:
            selected_num_for_box = st.selectbox("Numeric for box plot", numeric_cols, key="box_num")
            fig = px.box(df, x=selected_cat, y=selected_num_for_box, points="outliers", title=f"{selected_num_for_box} by {selected_cat}")
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)

tab_idx += 1
with tabs[tab_idx]:
    st.markdown("### Time trends")
    if not datetime_cols:
        st.info("No datetime columns detected.")
    else:
        selected_dt = st.selectbox("Datetime column", datetime_cols, key="dt_col")
        freq = st.selectbox("Aggregation", ["D", "W", "M"], index=1, key="dt_freq")
        ts = (
            df.dropna(subset=[selected_dt])
            .set_index(selected_dt)
            .resample(freq)
            .size()
            .reset_index(name="count")
        )
        fig = px.line(ts, x=selected_dt, y="count", markers=True, title=f"Rows over time by {selected_dt}")
        st.plotly_chart(fig, use_container_width=True)

if show_text_tab:
    tab_idx += 1
    with tabs[tab_idx]:
        st.markdown("### Text analysis")
        text_col = st.selectbox("Text column", text_cols, key="text_col")
        maybe_label_cols = [c for c in cat_cols if c != text_col]
        group_col = st.selectbox("Group by", ["<none>"] + maybe_label_cols, index=0, key="group_col")

        st.markdown("### Text length")
        char_col = f"{text_col}_char_len"
        word_col = f"{text_col}_word_len"
        metric_col = st.selectbox("Length metric", [char_col, word_col], key="text_len_metric")
        if group_col != "<none>":
            fig = px.box(df, x=group_col, y=metric_col, points="outliers", title=f"{metric_col} by {group_col}")
        else:
            fig = px.histogram(df, x=metric_col, nbins=40, title=f"Distribution of {metric_col}")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Top words")
        if group_col == "<none>":
            cleaned = clean_tokens(df[text_col])
            wc = WordCloud(width=1200, height=500, background_color="white").generate(cleaned or "empty")
            fig_wc, ax = plt.subplots(figsize=(12, 4))
            ax.imshow(wc, interpolation="bilinear")
            ax.axis("off")
            st.pyplot(fig_wc)
        else:
            group_values = df[group_col].dropna().astype(str).unique().tolist()[:10]
            selected_groups = st.multiselect("Groups to compare", group_values, default=group_values[:2], key="sel_groups")
            max_features = st.slider("Top words per group", 10, 50, 20, key="top_words")
            for val in selected_groups:
                subset = df[df[group_col].astype(str) == str(val)][text_col]
                vect = CountVectorizer(stop_words="english", max_features=max_features)
                mat = vect.fit_transform(subset.fillna(""))
                freqs = np.asarray(mat.sum(axis=0)).ravel()
                words = vect.get_feature_names_out()
                top_df = pd.DataFrame({"word": words, "count": freqs}).sort_values("count", ascending=False)
                fig = px.bar(top_df, x="count", y="word", orientation="h", title=f"Top words for {group_col} = {val}")
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Text embedding view")
        max_rows = min(400, len(df))
        sampled = df[[text_col] + ([group_col] if group_col != "<none>" else [])].dropna(subset=[text_col]).head(max_rows).copy()
        if len(sampled) >= 3:
            tfidf = TfidfVectorizer(stop_words="english", max_features=300)
            X = tfidf.fit_transform(sampled[text_col].astype(str))
            pca = PCA(n_components=2)
            coords = pca.fit_transform(X.toarray())
            emb_df = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], text_col: sampled[text_col].astype(str).str.slice(0, 120)})
            color = None
            if group_col != "<none>":
                emb_df[group_col] = sampled[group_col].astype(str).values
                color = group_col
            fig = px.scatter(emb_df, x="x", y="y", color=color, hover_data=[text_col], title="2D text embedding")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough text rows for embedding view.")

tab_idx += 1
with tabs[tab_idx]:
    st.markdown("### Custom chart builder")
    chart_type = st.selectbox("Chart type", ["scatter", "line", "bar", "box", "histogram"])
    all_cols = df.columns.tolist()
    x_col = st.selectbox("X", all_cols, key="xcol")
    y_candidates = ["<none>"] + all_cols
    y_col = st.selectbox("Y", y_candidates, key="ycol")
    color_col = st.selectbox("Color", ["<none>"] + all_cols, key="color_col")

    args = {"data_frame": df, "x": x_col}
    if y_col != "<none>":
        args["y"] = y_col
    if color_col != "<none>":
        args["color"] = color_col

    if chart_type == "scatter":
        fig = px.scatter(**args)
    elif chart_type == "line":
        fig = px.line(**args)
    elif chart_type == "bar":
        fig = px.bar(**args)
    elif chart_type == "box":
        fig = px.box(**args)
    else:
        fig = px.histogram(**args)
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.caption(f"Loaded source: {source_name}")
