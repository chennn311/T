import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
import pickle

def train_model(data_path='tokopedia_reviews.csv', model_path='sentiment_model.pkl', vectorizer_path='tfidf_vectorizer.pkl'):
    print("Loading data...")
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: {data_path} not found. Please run scraper.py first.")
        return

    # Labeling: 1-3 stars = Negative (0), 4-5 stars = Positive (1)
    # You can also do 3 classes: Negative, Neutral, Positive.
    # Let's do Binary for simplicity and robustness first.
    # 1,2,3 -> Negative (0)
    # 4,5 -> Positive (1)
    
    def get_sentiment(score):
        if score <= 3:
            return 0 # Negative
        else:
            return 1 # Positive

    df['sentiment'] = df['score'].apply(get_sentiment)
    
    print(f"Data distribution:\n{df['sentiment'].value_counts()}")

    X = df['content'].astype(str)
    y = df['sentiment']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Vectorization
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train model
    print("Training model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = model.predict(X_test_vec)
    print("Model Evaluation:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")

    # Save model and vectorizer
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Model saved to {model_path} and vectorizer to {vectorizer_path}")

def predict_sentiment(text, model_path='sentiment_model.pkl', vectorizer_path='tfidf_vectorizer.pkl'):
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
    except FileNotFoundError:
        print("Model files not found. Train the model first.")
        return

    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    sentiment = "Positive" if prediction == 1 else "Negative"
    return sentiment

if __name__ == "__main__":
    import sys
    
    # If run directly, train then predict a sample or take arg
    train_model()
    
    sample_text = "Aplikasi ini sangat bagus dan membantu saya belanja."
    print(f"\nPrediction for '{sample_text}': {predict_sentiment(sample_text)}")
    
    sample_text_bad = "Pengiriman lambat, aplikasi sering crash."
    print(f"Prediction for '{sample_text_bad}': {predict_sentiment(sample_text_bad)}")
