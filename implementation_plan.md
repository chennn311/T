# Implementation Plan - Tokopedia Review Scraper & Predictor

The goal is to create a Python program that scrapes Tokopedia application reviews from the Google Play Store and uses this data to build a prediction model (Sentiment Analysis).

## User Review Required

> [!NOTE]
> I will assume "predicting reviews" means predicting the **sentiment** (Positive/Negative) or **Rating** (1-5 stars) based on the review text. I will implement a Sentiment Analysis model (Positive/Negative/Neutral) based on the star rating as the target variable.

## Proposed Changes

### Dependencies

We will need the following libraries:

- `google-play-scraper`: For fetching reviews.
- `pandas`: For data manipulation.
- `scikit-learn`: For machine learning (TF-IDF, Classifiers).
- `nltk` (optional, but good for preprocessing): For stop words/tokenization.

### Component: Scraper

#### [NEW] [scraper.py](file:///home/rodwell/Documents/T/scraper.py)

- Uses `google_play_scraper.reviews` to fetch reviews for Tokopedia (package id: `com.tokopedia.tkpd`).
- Saves the data (content, score, at, etc.) to a CSV file `tokopedia_reviews.csv`.

### Component: Predictor

#### [NEW] [model.py](file:///home/rodwell/Documents/T/model.py)

- Loads `tokopedia_reviews.csv`.
- Preprocesses text (cleaning, simple tokenization).
- Labels data based on score (e.g., 1-2: Negative, 3: Neutral, 4-5: Positive).
- Splits data into Train/Test sets.
- Vectorizes text using `TfidfVectorizer`.
- Trains a Classifier (e.g., `MultinomialNB` or `LogisticRegression`).
- Prints classification report.
- Provides a function/CLI to input text and get a prediction.

## Verification Plan

### Automated Tests

- Run `scraper.py` and check if `tokopedia_reviews.csv` is created and has data.
- Run `model.py` and check if it outputs accuracy metrics and successfully predicts a sample string.

### Manual Verification

- Inspect the CSV file.
- Test the predictor with custom Indonesian sentences to see if it makes sense.
