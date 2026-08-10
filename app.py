"""Netflix Content Intelligence Dashboard.

Run with: python -m streamlit run app.py
This app only loads artifacts produced by netflix_analysis_ml.ipynb; it never retrains models.
"""

from html import escape
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "netflix_titles.csv"
MODELS_DIR = PROJECT_DIR / "models"
ARTIFACT_FILES = {
    "model": "classification_model.joblib",
    "vectorizer": "tfidf_vectorizer.joblib",
    "similarity": "similarity_matrix.joblib",
    "title_index": "title_to_index.joblib",
    "metadata": "titles_metadata.pkl",
}

NETFLIX_RED = "#E50914"
NETFLIX_DARK = "#0B0B0F"
NETFLIX_CARD = "#141414"
NETFLIX_SECONDARY = "#1F1F1F"
NETFLIX_TEXT = "#FFFFFF"
NETFLIX_MUTED = "#B3B3B3"
NETFLIX_BORDER = "#333333"
NETFLIX_PALETTE = [NETFLIX_RED, "#9D0208", "#F5F5F1", "#8A8A8F", "#5C0B10", "#D4D4D8"]

NAV_OVERVIEW = "\U0001F3E0 Overview"
NAV_ANALYTICS = "\U0001F4CA Analytics"
NAV_PREDICTION = "\U0001F916 ML Prediction"
NAV_RECOMMENDATIONS = "\U0001F3AC Recommendations"
NAV_PERFORMANCE = "\U0001F4C8 Model Performance"
NAV_ABOUT = "\u2139\ufe0f About"

st.set_page_config(page_title="Netflix Content Intelligence", page_icon="\U0001F3AC", layout="wide")


def inject_netflix_styles():
    """Apply a presentation layer without altering any app interactions."""
    st.markdown(
        f"""
        <style>
        .stApp, [data-testid="stAppViewContainer"] {{ background: {NETFLIX_DARK}; color: {NETFLIX_TEXT}; }}
        [data-testid="stHeader"] {{ background: rgba(11, 11, 15, 0.92); }}
        [data-testid="stSidebar"] {{ background: #101014; border-right: 1px solid {NETFLIX_BORDER}; }}
        [data-testid="stSidebar"] > div:first-child {{ background: #101014; }}
        [data-testid="stSidebar"] * {{ color: {NETFLIX_TEXT}; }}
        .block-container {{ max-width: 1480px; padding-top: 1.5rem; padding-bottom: 2.5rem; }}
        h1, h2, h3 {{ color: {NETFLIX_TEXT}; letter-spacing: -0.02em; }}
        p, [data-testid="stCaptionContainer"] {{ color: {NETFLIX_MUTED}; }}
        .netflix-header {{ margin: 0 0 2.75rem; padding: 1.5rem 0 1.6rem; }}
        .netflix-hero-title {{ color: {NETFLIX_TEXT}; font-family: Inter, Arial, Helvetica, sans-serif; font-size: clamp(3rem, 5vw, 3.75rem); font-weight: 900; letter-spacing: -0.035em; line-height: 1.05; }}
        .netflix-hero-title span {{ color: {NETFLIX_RED}; display: block; margin-top: 0.22rem; }}
        .netflix-subtitle {{ color: {NETFLIX_MUTED}; font-size: clamp(1rem, 1.4vw, 1.125rem); line-height: 1.5; margin-top: 1rem; }}
        .netflix-accent-line {{ background: {NETFLIX_RED}; border-radius: 999px; height: 3px; margin-top: 1.25rem; max-width: 420px; width: 100%; }}
        .netflix-section-kicker {{ color: {NETFLIX_RED}; font-size: 0.74rem; font-weight: 800; letter-spacing: 0.13em; margin-bottom: 0.25rem; text-transform: uppercase; }}
        [data-testid="stMetric"] {{ background: {NETFLIX_CARD}; border: 1px solid {NETFLIX_BORDER}; border-top: 3px solid {NETFLIX_RED}; border-radius: 10px; padding: 1rem 1.1rem; }}
        [data-testid="stMetricLabel"] {{ color: {NETFLIX_MUTED}; font-size: 0.82rem; }}
        [data-testid="stMetricValue"] {{ color: {NETFLIX_TEXT}; }}
        [data-testid="stVerticalBlockBorderWrapper"] {{ background: {NETFLIX_CARD}; border-color: {NETFLIX_BORDER}; border-radius: 10px; }}
        div.stButton > button, div.stFormSubmitButton > button {{ background: {NETFLIX_RED}; border: 1px solid {NETFLIX_RED}; border-radius: 6px; color: white; font-weight: 750; letter-spacing: 0.02em; }}
        div.stButton > button:hover, div.stFormSubmitButton > button:hover {{ background: #F6121D; border-color: #F6121D; color: white; }}
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div {{ background: {NETFLIX_SECONDARY}; border-color: #424247; color: {NETFLIX_TEXT}; }}
        [data-testid="stTextInput"] input, [data-testid="stTextArea"] textarea, [data-testid="stNumberInput"] input, div[data-baseweb="select"] input, div[data-baseweb="select"] [role="combobox"] {{ background-color: {NETFLIX_CARD} !important; caret-color: {NETFLIX_TEXT} !important; color: {NETFLIX_TEXT} !important; -webkit-text-fill-color: {NETFLIX_TEXT} !important; opacity: 1 !important; }}
        [data-testid="stTextInput"] input::placeholder, [data-testid="stTextArea"] textarea::placeholder, [data-testid="stNumberInput"] input::placeholder, div[data-baseweb="select"] input::placeholder {{ color: {NETFLIX_MUTED} !important; -webkit-text-fill-color: {NETFLIX_MUTED} !important; opacity: 1 !important; }}
        [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus, [data-testid="stNumberInput"] input:focus, div[data-baseweb="select"] > div:focus-within {{ border-color: {NETFLIX_RED} !important; box-shadow: 0 0 0 1px {NETFLIX_RED} !important; }}
        [data-testid="stTextInput"] > div > div, [data-testid="stTextArea"] > div > div, [data-testid="stNumberInput"] > div > div, div[data-baseweb="select"] > div {{ background-color: {NETFLIX_CARD} !important; border-color: {NETFLIX_BORDER} !important; }}
        div[data-baseweb="select"] [data-baseweb="tag"] {{ background: #3A1114 !important; color: {NETFLIX_TEXT} !important; }}
        div[data-baseweb="slider"] [role="slider"] {{ background-color: {NETFLIX_RED} !important; border-color: {NETFLIX_TEXT} !important; }}
        [data-testid="stDataFrame"] {{ border: 1px solid {NETFLIX_BORDER}; border-radius: 10px; overflow: hidden; }}
        [data-testid="stExpander"] {{ background: {NETFLIX_CARD}; border: 1px solid {NETFLIX_BORDER}; border-radius: 8px; }}
        [data-testid="stAlert"] {{ background: {NETFLIX_CARD}; border-color: {NETFLIX_BORDER}; color: {NETFLIX_TEXT}; }}
        [data-testid="stSidebar"] div[role="radiogroup"] label {{ border-radius: 6px; margin: 0.18rem 0; padding: 0.5rem 0.55rem; transition: background 0.18s ease; }}
        [data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background: #1F1F24; }}
        [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked), [data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] {{ background: rgba(229, 9, 20, 0.18); border-left: 3px solid {NETFLIX_RED}; color: white; font-weight: 700; }}
        .sidebar-brand {{ color: {NETFLIX_TEXT}; font-size: 1.25rem; font-weight: 900; letter-spacing: -0.025em; line-height: 1.05; }}
        .sidebar-brand span {{ color: {NETFLIX_RED}; display: block; }}
        .prediction-card {{ background: {NETFLIX_CARD}; border: 1px solid {NETFLIX_BORDER}; border-left: 4px solid {NETFLIX_RED}; border-radius: 10px; padding: 1.25rem 1.4rem; margin-top: 1rem; }}
        .prediction-label, .recommendation-score {{ color: {NETFLIX_RED}; font-size: 0.76rem; font-weight: 800; letter-spacing: 0.12em; }}
        .prediction-value {{ color: {NETFLIX_TEXT}; font-size: 1.8rem; font-weight: 800; margin: 0.35rem 0; }}
        .confidence-track {{ background: #34343A; border-radius: 99px; height: 8px; margin-top: 0.8rem; overflow: hidden; }}
        .confidence-fill {{ background: {NETFLIX_RED}; height: 100%; }}
        .recommendation-card {{ background: {NETFLIX_CARD}; border: 1px solid {NETFLIX_BORDER}; border-top: 3px solid {NETFLIX_RED}; border-radius: 10px; min-height: 175px; padding: 1rem 1.1rem; margin-bottom: 0.8rem; }}
        .recommendation-type {{ color: {NETFLIX_RED}; font-size: 0.72rem; font-weight: 800; letter-spacing: 0.1em; text-transform: uppercase; }}
        .recommendation-title {{ color: {NETFLIX_TEXT}; font-size: 1.05rem; font-weight: 700; line-height: 1.3; margin-top: 0.65rem; }}
        .recommendation-meta {{ color: {NETFLIX_MUTED}; font-size: 0.84rem; line-height: 1.55; margin-top: 0.55rem; }}
        .pipeline {{ display: flex; flex-wrap: wrap; gap: 0.55rem; align-items: center; margin-top: 1rem; }}
        .pipeline-step {{ background: {NETFLIX_SECONDARY}; border: 1px solid {NETFLIX_BORDER}; border-radius: 8px; color: {NETFLIX_TEXT}; font-size: 0.8rem; font-weight: 700; padding: 0.6rem 0.75rem; }}
        .pipeline-arrow {{ color: {NETFLIX_RED}; font-size: 1.1rem; font-weight: 800; }}
        .netflix-footer {{ border-top: 1px solid {NETFLIX_BORDER}; color: {NETFLIX_MUTED}; font-size: 0.82rem; margin-top: 3rem; padding-top: 1.25rem; text-align: center; }}
        @media (max-width: 700px) {{ .block-container {{ padding-top: 1rem; }} .netflix-header {{ margin-bottom: 2rem; }} }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_netflix_theme(fig, single_metric=False, plot_background=NETFLIX_CARD):
    """Apply a single, readable Plotly theme to all analytics figures."""
    fig.update_layout(
        plot_bgcolor=plot_background,
        paper_bgcolor=NETFLIX_DARK,
        font=dict(color=NETFLIX_TEXT, family="Arial, Helvetica, sans-serif"),
        colorway=NETFLIX_PALETTE,
        title=dict(font=dict(color=NETFLIX_TEXT, size=18), x=0.02, xanchor="left"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=NETFLIX_MUTED)),
        hoverlabel=dict(bgcolor="#24242A", font_color=NETFLIX_TEXT),
        margin=dict(l=20, r=20, t=55, b=25),
    )
    fig.update_xaxes(showgrid=False, linecolor=NETFLIX_BORDER, tickfont=dict(color=NETFLIX_MUTED), title_font=dict(color=NETFLIX_TEXT))
    fig.update_yaxes(gridcolor="#303036", zerolinecolor="#303036", linecolor=NETFLIX_BORDER, tickfont=dict(color=NETFLIX_MUTED), title_font=dict(color=NETFLIX_TEXT))
    if single_metric and len(fig.data) == 1:
        trace = fig.data[0]
        if trace.type in {"bar", "histogram"}:
            trace.update(marker_color=NETFLIX_RED, marker_line_color="#FF4B55", marker_line_width=0.5)
        elif trace.type == "scatter":
            trace.update(line_color=NETFLIX_RED, marker_color=NETFLIX_RED)
    return fig


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    """Load and prepare the Netflix data used by the original app."""
    df = pd.read_csv(path)
    for column in ("director", "cast", "country", "rating", "listed_in", "description"):
        if column not in df:
            df[column] = "Unknown" if column != "description" else ""
        df[column] = df[column].fillna("Unknown" if column != "description" else "")
    df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
    df["year_added"] = df["date_added"].dt.year
    df["month_added"] = df["date_added"].dt.month_name()
    df["duration_minutes"] = pd.to_numeric(
        df["duration"].astype(str).str.extract(r"(\d+)\s*min", expand=False), errors="coerce"
    )
    return df


@st.cache_resource
def load_artifacts(models_dir: str):
    """Load existing saved model/recommendation artifacts without fitting anything."""
    directory = Path(models_dir)
    model = joblib.load(directory / ARTIFACT_FILES["model"])
    vectorizer = joblib.load(directory / ARTIFACT_FILES["vectorizer"])
    similarity = joblib.load(directory / ARTIFACT_FILES["similarity"])
    title_index = joblib.load(directory / ARTIFACT_FILES["title_index"])
    metadata = pd.read_pickle(directory / ARTIFACT_FILES["metadata"])
    return model, vectorizer, similarity, title_index, metadata


def split_values(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.split(",").explode().str.strip()


def top_counts(df: pd.DataFrame, column: str, n: int = 10) -> pd.DataFrame:
    result = split_values(df[column])
    result = result[result.ne("") & result.ne("Unknown")].value_counts().head(n)
    return result.rename_axis(column).reset_index(name="count")


def country_title_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Count each listed country separately without mutating the catalogue dataframe."""
    countries = df["country"].fillna("").astype(str).str.split(",").explode().str.strip()
    countries = countries[(countries.ne("")) & (countries.ne("Unknown"))]
    return countries.value_counts().rename_axis("country").reset_index(name="title_count")


def predict_content_type(model, release_year, rating, country, genres, director, cast, description, reference_year):
    """Predict Movie or TV Show using exactly the notebook's leakage-safe features."""
    countries = [value.strip() for value in country.split(",") if value.strip()]
    genre_values = [value.strip() for value in genres.split(",") if value.strip()]
    cast_values = [value.strip() for value in cast.split(",") if value.strip()]
    director_values = [value.strip() for value in director.split(",") if value.strip()]
    features = pd.DataFrame([{
        "release_year": release_year,
        "content_age": reference_year - release_year,
        "number_of_countries": len(countries),
        "number_of_genres": len(genre_values),
        "number_of_cast_members": len(cast_values),
        "number_of_directors": len(director_values),
        "rating": rating or "Unknown",
        "primary_country": countries[0] if countries else "Unknown",
        "listed_in": genres,
        "description": description,
    }])
    prediction = model.predict(features)[0]
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(model.predict_proba(features)[0].max()) * 100
    return ("TV Show" if prediction == 1 else "Movie"), confidence


def get_recommendations(title, similarity, title_index, metadata, n=10):
    """Return the existing top-N content-based recommendations and their actual scores."""
    key = title.lower().strip()
    if key not in title_index:
        return pd.DataFrame()
    index = title_index[key]
    scores = sorted(enumerate(similarity[index]), key=lambda item: item[1], reverse=True)
    rows = [(i, score) for i, score in scores if i != index][:n]
    result = metadata.iloc[[i for i, _ in rows]].copy()
    result.insert(0, "Similarity", [round(float(score), 3) for _, score in rows])
    result = result.rename(columns={
        "title": "Title", "listed_in": "Genre", "release_year": "Release Year",
        "country": "Country", "type": "Type", "rating": "Rating",
    })
    columns = ["Title", "Type", "Release Year", "Rating", "Genre", "Country", "Similarity"]
    return result[[column for column in columns if column in result]]


def render_chart(figure, single_metric=False):
    """Place a themed Plotly chart inside a consistent dashboard card."""
    with st.container(border=True):
        st.plotly_chart(apply_netflix_theme(figure, single_metric=single_metric), width="stretch")


def show_kpis(df: pd.DataFrame):
    country_count = split_values(df["country"]).replace("Unknown", pd.NA).dropna().nunique()
    genre_count = split_values(df["listed_in"]).replace("Unknown", pd.NA).dropna().nunique()
    movie_duration = df.loc[df["type"].eq("Movie"), "duration_minutes"].mean()
    metrics = [
        ("\U0001F3AC Total titles", f"{len(df):,}"),
        ("\U0001F3A5 Movies", f"{(df['type'] == 'Movie').sum():,}"),
        ("\U0001F4FA TV shows", f"{(df['type'] == 'TV Show').sum():,}"),
        ("\U0001F30D Countries", f"{country_count:,}"),
        ("\U0001F3AD Genres", f"{genre_count:,}"),
        ("\u23F1 Average movie duration", f"{movie_duration:.0f} min" if pd.notna(movie_duration) else "N/A"),
    ]
    for row in (metrics[:3], metrics[3:]):
        for column, (label, value) in zip(st.columns(3), row):
            with column:
                st.metric(label, value, border=True)


def show_overview(df: pd.DataFrame):
    st.markdown('<div class="netflix-section-kicker">Catalogue overview</div>', unsafe_allow_html=True)
    st.header("Overview")
    show_kpis(df)
    st.subheader("At a glance")
    left, right = st.columns(2)
    with left:
        figure = px.pie(df, names="type", hole=0.58, title="Movies vs TV shows", color_discrete_sequence=NETFLIX_PALETTE)
        render_chart(figure)
    with right:
        yearly = df.dropna(subset=["year_added"]).groupby("year_added").size().reset_index(name="count")
        figure = px.line(yearly, x="year_added", y="count", markers=True, title="Titles added by year")
        render_chart(figure, single_metric=True)


def filter_catalogue(df: pd.DataFrame) -> pd.DataFrame:
    """Create Analytics filters and return the matching real catalogue records."""
    with st.container(border=True):
        st.markdown("**Filter the catalogue**")
        first, second, third = st.columns(3)
        with first:
            selected_types = st.multiselect("Type", sorted(df["type"].dropna().unique()), key="filter_type")
            selected_ratings = st.multiselect("Rating", sorted(df["rating"].dropna().unique()), key="filter_rating")
        with second:
            countries = sorted(split_values(df["country"]).replace("Unknown", pd.NA).dropna().unique())
            selected_countries = st.multiselect("Country", countries, key="filter_country")
            genres = sorted(split_values(df["listed_in"]).replace("Unknown", pd.NA).dropna().unique())
            selected_genres = st.multiselect("Genre", genres, key="filter_genre")
        with third:
            year_min, year_max = int(df["release_year"].min()), int(df["release_year"].max())
            selected_years = st.slider("Release year", min_value=year_min, max_value=year_max, value=(year_min, year_max), key="filter_year")

    filtered = df.copy()
    if selected_types:
        filtered = filtered[filtered["type"].isin(selected_types)]
    if selected_ratings:
        filtered = filtered[filtered["rating"].isin(selected_ratings)]
    if selected_countries:
        filtered = filtered[filtered["country"].apply(lambda value: any(item in [v.strip() for v in str(value).split(",")] for item in selected_countries))]
    if selected_genres:
        filtered = filtered[filtered["listed_in"].apply(lambda value: any(item in [v.strip() for v in str(value).split(",")] for item in selected_genres))]
    return filtered[filtered["release_year"].between(selected_years[0], selected_years[1])]


def show_analytics(df: pd.DataFrame):
    st.markdown('<div class="netflix-section-kicker">Interactive analytics</div>', unsafe_allow_html=True)
    st.header("Analytics")
    filtered = filter_catalogue(df)
    if filtered.empty:
        st.warning("No titles match these filters. Adjust one or more filters to continue.")
        return
    st.caption(f"Showing {len(filtered):,} of {len(df):,} titles. All metrics and charts below reflect the active filters.")
    show_kpis(filtered)

    country_counts = country_title_counts(filtered)
    if not country_counts.empty:
        country_map = px.choropleth(
            country_counts,
            locations="country",
            locationmode="country names",
            color="title_count",
            hover_name="country",
            hover_data={"title_count": ":,"},
            labels={"country": "Country", "title_count": "Netflix Titles"},
            color_continuous_scale=[[0.0, "#240709"], [0.45, "#8C0A10"], [0.75, NETFLIX_RED], [1.0, "#FFD7D9"]],
            title="\U0001F30D Netflix Titles by Country",
        )
        country_map.update_geos(
            bgcolor=NETFLIX_DARK,
            landcolor="#202026",
            lakecolor=NETFLIX_DARK,
            oceancolor=NETFLIX_DARK,
            showocean=True,
            showlakes=False,
            showcountries=True,
            countrycolor="#47474D",
            showframe=False,
        )
        country_map.update_layout(
            height=560,
            paper_bgcolor=NETFLIX_DARK,
            plot_bgcolor=NETFLIX_DARK,
            coloraxis_colorbar=dict(title="Netflix titles", tickfont=dict(color=NETFLIX_TEXT), title_font=dict(color=NETFLIX_TEXT)),
        )
        with st.container(border=True):
            st.plotly_chart(apply_netflix_theme(country_map, plot_background=NETFLIX_DARK), width="stretch")

    rows = [
        (
            px.pie(filtered, names="type", hole=0.58, title="Movies vs TV shows", color_discrete_sequence=NETFLIX_PALETTE),
            False,
            px.bar(filtered["rating"].value_counts().head(12).rename_axis("Rating").reset_index(name="count"), x="Rating", y="count", title="Rating distribution"),
            True,
        ),
        (
            px.bar(top_counts(filtered, "country").sort_values("count"), x="count", y="country", orientation="h", title="Top 10 countries"),
            True,
            px.bar(top_counts(filtered, "listed_in").sort_values("count"), x="count", y="listed_in", orientation="h", title="Top 10 genres"),
            True,
        ),
        (
            px.line(filtered.dropna(subset=["year_added"]).groupby("year_added").size().reset_index(name="count"), x="year_added", y="count", markers=True, title="Titles added by year"),
            True,
            px.bar(filtered["month_added"].value_counts().reindex(["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"], fill_value=0).rename_axis("Month").reset_index(name="count"), x="Month", y="count", title="Titles added by month"),
            True,
        ),
        (
            px.histogram(filtered[filtered["type"] == "Movie"], x="duration_minutes", nbins=30, title="Movie duration distribution"),
            True,
            px.bar(top_counts(filtered, "director").sort_values("count"), x="count", y="director", orientation="h", title="Top directors"),
            True,
        ),
        (
            px.bar(top_counts(filtered, "cast").sort_values("count"), x="count", y="cast", orientation="h", title="Top actors"),
            True,
            None,
            False,
        ),
    ]
    for left_figure, left_single, right_figure, right_single in rows:
        left, right = st.columns(2)
        with left:
            render_chart(left_figure, single_metric=left_single)
        if right_figure is not None:
            with right:
                render_chart(right_figure, single_metric=right_single)

    st.subheader("Search Netflix titles")
    query = st.text_input("Search by title", placeholder="Start typing a title...", key="title_search")
    if query.strip():
        matches = filtered[filtered["title"].astype(str).str.contains(query.strip(), case=False, na=False, regex=False)]
        fields = ["title", "type", "release_year", "rating", "listed_in", "country", "director"]
        display = matches[[field for field in fields if field in matches]].rename(columns={
            "title": "Title", "type": "Type", "release_year": "Release year", "rating": "Rating",
            "listed_in": "Genre", "country": "Country", "director": "Director",
        })
        st.caption(f"{len(display):,} matching title(s)")
        st.dataframe(display.head(100), width="stretch", hide_index=True)


def classifier_name(model) -> str:
    """Show the actual final estimator of a saved sklearn pipeline when available."""
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        return type(model.named_steps["classifier"]).__name__
    return type(model).__name__


def show_prediction(df: pd.DataFrame, artifacts):
    st.markdown('<div class="netflix-section-kicker">Machine learning</div>', unsafe_allow_html=True)
    st.header("\U0001F916 Movie vs TV Show Prediction")
    st.caption("Duration is intentionally excluded because it would leak the target content type.")
    if artifacts is None:
        st.info("Please run the notebook first to generate the ML artifacts.")
        return
    model = artifacts[0]
    with st.form("prediction_form", border=True):
        left, right = st.columns(2)
        with left:
            year = st.number_input("Release year", min_value=1900, max_value=2100, value=2020)
            rating = st.selectbox("Rating", sorted(df["rating"].dropna().unique()))
            country = st.text_input("Country", "United States")
            genres = st.text_input("Genre", "Dramas, International Movies")
        with right:
            director = st.text_input("Director")
            cast = st.text_input("Cast (comma-separated)")
            description = st.text_area("Description", "A compelling story about family and ambition.")
        submitted = st.form_submit_button("PREDICT CONTENT TYPE", type="primary", width="stretch")
    if submitted:
        label, confidence = predict_content_type(model, year, rating, country, genres, director, cast, description, int(df["release_year"].max()))
        confidence_html = ""
        if confidence is not None:
            confidence_html = f'<div class="recommendation-meta">Confidence: {confidence:.1f}%</div><div class="confidence-track"><div class="confidence-fill" style="width: {confidence:.1f}%"></div></div>'
        st.markdown(
            f'<div class="prediction-card"><div class="prediction-label">Content type prediction</div><div class="prediction-value">&#127916; {escape(label.upper())}</div>{confidence_html}<div class="recommendation-meta">Model used: {escape(classifier_name(model))}</div></div>',
            unsafe_allow_html=True,
        )


def recommendation_card(row: pd.Series):
    """Render actual recommendation metadata as a Netflix-style card."""
    title = escape(str(row.get("Title", "Untitled")))
    content_type = escape(str(row.get("Type", "")))
    year = escape(str(row.get("Release Year", "")))
    rating = escape(str(row.get("Rating", "")))
    genre = escape(str(row.get("Genre", "")))
    country = escape(str(row.get("Country", "")))
    score = row.get("Similarity", None)
    score_text = f"SIMILARITY: {float(score):.0%}" if pd.notna(score) else "RELATED TITLE"
    st.markdown(
        f'<div class="recommendation-card"><div class="recommendation-type">&#127916; {content_type}</div><div class="recommendation-title">{title}</div><div class="recommendation-meta">{year} {"&bull;" if year and rating else ""} {rating}<br>{genre}<br>{country}</div><div class="recommendation-score">{score_text}</div></div>',
        unsafe_allow_html=True,
    )


def show_recommendations(artifacts):
    st.markdown('<div class="netflix-section-kicker">Content-based discovery</div>', unsafe_allow_html=True)
    st.header("\U0001F3AC Netflix Recommendation Engine")
    st.caption("Recommendations use description, genre, cast, director, country, and rating metadata. This is content-based recommendation, not collaborative filtering.")
    if artifacts is None:
        st.info("Please run the notebook first to generate the ML artifacts.")
        return
    _, _, similarity, title_index, metadata = artifacts
    titles = sorted(metadata["title"].dropna().unique())
    selected = st.selectbox("Search and select a Netflix title", titles, key="recommendation_title")
    if st.button("GET RECOMMENDATIONS", type="primary", width="stretch"):
        result = get_recommendations(selected, similarity, title_index, metadata, n=10)
        if result.empty:
            st.warning("No recommendations could be found for that title.")
            return
        st.markdown('<div class="netflix-section-kicker" style="margin-top: 1.5rem;">Top 10 similar titles</div>', unsafe_allow_html=True)
        for start in range(0, len(result), 3):
            columns = st.columns(3)
            for column, (_, row) in zip(columns, result.iloc[start:start + 3].iterrows()):
                with column:
                    recommendation_card(row)


def show_model_performance(artifacts):
    st.markdown('<div class="netflix-section-kicker">Model transparency</div>', unsafe_allow_html=True)
    st.header("\U0001F4C8 Model Performance")
    if artifacts is None:
        st.info("Please run the notebook first to generate the ML artifacts.")
        return
    model = artifacts[0]
    with st.container(border=True):
        st.subheader("Deployed model")
        st.metric("Saved classifier", classifier_name(model), border=True)
        st.caption("The application loads this saved pipeline directly and does not retrain it when Streamlit starts.")
    with st.container(border=True):
        st.subheader("Evaluation results")
        st.info("The saved artifacts do not include the notebook's model-comparison metrics or confusion matrix. To avoid displaying fabricated scores, rerun the notebook and save evaluation results as a dedicated artifact before adding them here.")
        st.caption("The notebook compares Logistic Regression, Random Forest, and Linear SVM using accuracy, precision, recall, and F1 score; the deployed artifact is the saved best pipeline.")
    show_pipeline()


def show_pipeline():
    st.subheader("How the system works")
    steps = ["Data", "Cleaning", "Feature engineering", "EDA", "ML classification", "TF-IDF", "Cosine similarity", "Recommendations"]
    html_steps = '<span class="pipeline-arrow">&#8594;</span>'.join(f'<span class="pipeline-step">{step}</span>' for step in steps)
    st.markdown(f'<div class="pipeline">{html_steps}</div>', unsafe_allow_html=True)
    st.caption("The classifier uses leakage-safe catalogue metadata; the recommendation engine finds similar titles from text and metadata features without user-watch history.")


def show_about():
    st.markdown('<div class="netflix-section-kicker">Project overview</div>', unsafe_allow_html=True)
    st.header("About")
    with st.container(border=True):
        st.markdown("""**Project objective**  
Explore Netflix catalogue metadata, predict whether a title is a Movie or TV Show, and surface related titles with a content-based recommendation engine.

**Dataset and preparation**  
The application uses the Netflix Titles dataset. Preparation includes duplicate handling, missing-value handling, date parsing, duration/season extraction, and count-based metadata features.

**Exploratory data analysis**  
Interactive Plotly analytics cover content type, countries, ratings, release years, people, genres, duration, and catalogue additions over time.

**Machine learning classification**  
The notebook compares Logistic Regression, Random Forest, and Linear SVM with leakage-safe metadata. Movie duration is never used as a classification feature.

**Content-based recommendation**  
TF-IDF and cosine similarity identify related titles from descriptions, genres, cast, directors, countries, and ratings. It is not collaborative filtering because the dataset has no user watch history.

**Technology stack**  
Python, Pandas, NumPy, Matplotlib, Seaborn, Plotly, scikit-learn, Streamlit, and Joblib.

**Limitations and future improvements**  
Results are limited to catalogue metadata. Legitimate external metadata such as IMDb or TMDb could provide richer analysis; saved evaluation artifacts could also enable an in-app performance comparison and confusion matrix.""")
    show_pipeline()


def render_footer():
    st.markdown('<div class="netflix-footer"><strong>Netflix Content Intelligence</strong><br>Built with Python &bull; Machine Learning &bull; Streamlit<br><span style="font-size: 0.72rem;">Unofficial portfolio project. Not affiliated with or endorsed by Netflix.</span></div>', unsafe_allow_html=True)


inject_netflix_styles()
st.markdown('<div class="netflix-header"><div class="netflix-hero-title">NETFLIX CONTENT INTELLIGENCE<span>DASHBOARD</span></div><div class="netflix-subtitle">Content Analysis &bull; Machine Learning &bull; Recommendation System</div><div class="netflix-accent-line"></div></div>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown('<div class="sidebar-brand"><span>NETFLIX</span>CONTENT INTELLIGENCE</div>', unsafe_allow_html=True)
    st.caption("Streaming catalogue analytics")
    page = st.radio("Navigate", [NAV_OVERVIEW, NAV_ANALYTICS, NAV_PREDICTION, NAV_RECOMMENDATIONS, NAV_PERFORMANCE, NAV_ABOUT], label_visibility="collapsed")
    st.divider()
    st.caption("Run `netflix_analysis_ml.ipynb` once to create model artifacts. This site only loads those saved files.")

data = None
if not DATA_PATH.exists():
    st.error("Dataset missing: place `netflix_titles.csv` in the `data/` folder, then refresh the app.")
else:
    try:
        data = load_data(str(DATA_PATH))
    except Exception:
        st.error("The dataset could not be loaded. Check that `data/netflix_titles.csv` is a valid CSV file.")

artifacts = None
missing_artifacts = [filename for filename in ARTIFACT_FILES.values() if not (MODELS_DIR / filename).exists()]
if not missing_artifacts:
    try:
        artifacts = load_artifacts(str(MODELS_DIR))
    except Exception:
        st.warning("Model artifacts could not be loaded. Please run the notebook first to generate the ML artifacts.")

if page == NAV_OVERVIEW and data is not None:
    show_overview(data)
elif page == NAV_ANALYTICS and data is not None:
    show_analytics(data)
elif page == NAV_PREDICTION and data is not None:
    show_prediction(data, artifacts)
elif page == NAV_RECOMMENDATIONS:
    show_recommendations(artifacts)
elif page == NAV_PERFORMANCE:
    show_model_performance(artifacts)
elif page == NAV_ABOUT:
    show_about()

render_footer()
