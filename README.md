# Reveriehacks-hackthon
# Netflix Content Intelligence & Recommendation System

An end-to-end data analysis, machine learning, and content-based recommendation project built
on the Netflix Movies and TV Shows metadata dataset.

## Project Overview

This project takes a standard Netflix EDA notebook and extends it into a full ML pipeline:
data cleaning → feature engineering → EDA → a supervised classification model (Movie vs. TV
Show) → a content-based recommender → model persistence → an interactive dashboard → an
optional Streamlit demo app.

## Problem Statement

Netflix's public title metadata (title, cast, director, genre, description, etc.) contains no
user-level watch history, ratings, or churn labels. So instead of fabricating a target that
the data can't actually support, this project builds two **legitimate** ML components from the
metadata that genuinely is available:

1. A classifier that predicts whether a title is a **Movie** or a **TV Show** from its
   metadata.
2. A **content-based** recommender that finds titles similar to a given title, based on
   shared text/genre/cast/director/country signal — not user behavior (there is none).

## Objectives

- Demonstrate a complete, leakage-aware ML workflow on real-world messy tabular + text data.
- Show model comparison and evaluation practices beyond "just run Random Forest".
- Build an NLP-based recommendation engine from scratch with TF-IDF + cosine similarity.
- Persist and reload trained artifacts correctly.
- Present results through both static (Matplotlib/Seaborn) and interactive (Plotly) visuals.

## Dataset

Netflix Titles dataset (`netflix_titles.csv`) — one row per title, with columns including
`type`, `title`, `director`, `cast`, `country`, `date_added`, `release_year`, `rating`,
`duration`, `listed_in`, and `description`.

Place your copy of `netflix_titles.csv` in `data/netflix_titles.csv` before running the
notebook — see **How to Run** below.

## Technologies Used

Python, pandas, NumPy, Matplotlib, Seaborn, Plotly, scikit-learn, joblib, Streamlit.

## Data Cleaning

- Duplicate rows dropped.
- `director`, `cast`, `country` missing values filled with `"Unknown"` (missing is meaningful
  here, not something to silently drop).
- `rating` missing values filled with the column mode (few missing values, low-cardinality
  categorical field).
- `description` missing values filled with `""` so TF-IDF doesn't error on `NaN`.
- `date_added` parsed to a real datetime; unparseable dates become `NaT` rather than a
  fabricated date.

## Exploratory Data Analysis

Covers content type distribution, top countries, ratings, release-year trends, top directors
and actors, movie duration and TV show season distributions, top genres, content-added-over-time
trends, monthly addition patterns, correlation among engineered numeric features, and a Plotly
choropleth of titles by country.

## Feature Engineering

- `year_added`, `month_added`, `content_age` (release year vs. most recent release year in the
  dataset).
- `duration_minutes` (Movies only) and `number_of_seasons` (TV Shows only) — split out from the
  overloaded original `duration` string. **These two are used only for EDA, not for the
  classifier**, because either one trivially reveals `type` and would make the model "cheat"
  rather than learn.
- `number_of_countries`, `number_of_genres`, `number_of_cast_members`, `number_of_directors`,
  `primary_country`.

## Machine Learning

**Task:** predict `type` (Movie = 0, TV Show = 1) from leakage-safe metadata features.

**Preprocessing:** `StandardScaler` for numeric features, `OneHotEncoder` for `rating` /
`primary_country`, and separate `TfidfVectorizer`s for `listed_in` and `description` — all
wrapped in a single `ColumnTransformer` + `Pipeline` so preprocessing is fit only on the
training split.

**Models compared:** Logistic Regression, Random Forest, Linear SVM — evaluated with accuracy,
precision, recall, F1 score, and a confusion matrix. The best model is selected by **F1 score**
(more informative than accuracy alone, since the classes are imbalanced).

## Model Comparison

The notebook computes and prints a live comparison table (`Model | Accuracy | Precision |
Recall | F1 Score`) — see Section 8 of the notebook for the actual numbers on your data.

## Recommendation System

A **content-based** recommender (explicitly not collaborative filtering — there's no user-item
data to support that). Combines `description`, `listed_in`, `cast`, `director`, `country`, and
`rating` into one text blob per title, vectorizes with TF-IDF, and ranks by cosine similarity.
Handles titles not found in the dataset and requests for more recommendations than titles
available.

## Results

Run the notebook top-to-bottom to generate real metrics and recommendations from your own copy
of the dataset — this README intentionally doesn't hard-code numbers so it never claims a
result that wasn't actually produced by running the code.

## How to Run

1. Clone/download this project folder.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Place `netflix_titles.csv` in `data/`.
4. Open and run `notebooks/netflix_analysis_ml.ipynb` top to bottom. This generates the model
   and vectorizer files in `models/`.
5. (Optional) Launch the Streamlit demo, which loads the saved artifacts instead of retraining:
   ```bash
   streamlit run app.py
   ```

## Project Structure

```text
netflix-ml-project/
│
├── data/
│   └── netflix_titles.csv
│
├── notebooks/
│   └── netflix_analysis_ml.ipynb
│
├── models/
│   ├── classification_model.joblib
│   ├── tfidf_vectorizer.joblib
│   ├── similarity_matrix.joblib
│   ├── title_to_index.joblib
│   └── titles_metadata.pkl
│
├── app/
│   └── app.py
│
├── requirements.txt
└── README.md
```

## Future Improvements

- Weighted feature combination in the recommender (weight `description` more heavily than
  `cast`, for example).
- Try gradient-boosted models (XGBoost / LightGBM) for the classification task.
- Join in an external ratings dataset (e.g. IMDb/TMDb) to enable a legitimate content-rating
  regression task, without fabricating labels.
- Expand the Streamlit app with more filters and a richer analytics tab.
