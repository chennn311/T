# Walkthrough - Tokopedia Review Scraper & Predictor

I have successfully built a Python program that scrapes Tokopedia reviews from the Google Play Store and uses them to train a Sentiment Analysis model.

## Components

### 1. Scraper (`scraper.py`)

- **Library**: `google-play-scraper`
- **Function**: Fetches the latest 1000 reviews for Tokopedia.
- **Output**: `tokopedia_reviews.csv` containing review content, score, date, and username.

### 2. Predictor (`predictor.py`)

- **Library**: `scikit-learn`, `pandas`
- **Model**: Naive Bayes (`MultinomialNB`) with TF-IDF Vectorization.
- **Logic**:
  - **Negative**: 1-3 Stars
  - **Positive**: 4-5 Stars
- **Performance**: ~86% Accuracy on test set.

## Verification Results

### Scraper Execution

Ran `scraper.py`:

```bash
Scraping 1000 reviews for Tokopedia...
Successfully scraped 1000 reviews and saved to tokopedia_reviews.csv
```

### Model Training & Prediction

Ran `predictor.py`:

```bash
Data distribution:
Positive    525
Negative    475
Name: count, dtype: int64

Model Evaluation:
              precision    recall  f1-score   support

    Negative       0.78      0.97      0.86        88
    Positive       0.97      0.79      0.87       112

    accuracy                           0.86       200

Prediction for 'Aplikasi ini sangat bagus dan membantu saya belanja.': Positive
Prediction for 'Pengiriman lambat, aplikasi sering crash.': Negative
```

## How to Run

1. **Install Dependencies**:

   ```bash
   pip install google-play-scraper pandas scikit-learn
   ```

2. **Scrape Data**:

   ```bash
   python scraper.py
   ```

3. **Train Model & Predict**:

   ```bash
   python predictor.py
   ```

4. **Predict Custom Text**:
   You can import the function in your own script:
   ```python
   from predictor import predict_sentiment
   print(predict_sentiment("Aplikasi hebat!"))
   ```
