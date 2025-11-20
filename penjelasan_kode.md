# Penjelasan Kode untuk Presentasi

Dokumen ini berisi penjelasan detail baris demi baris untuk file `scraper.py` dan `predictor.py` yang digunakan dalam proyek Analisis Sentimen Ulasan Tokopedia.

## 1. Scraper (`scraper.py`)

File ini bertugas untuk mengambil data ulasan dari Google Play Store.

```python
from google_play_scraper import Sort, reviews
import pandas as pd
```

- **Baris 1**: Mengimpor fungsi `reviews` dan `Sort` dari library `google_play_scraper`. Ini adalah library utama untuk mengambil data dari Play Store.
- **Baris 2**: Mengimpor library `pandas` sebagai `pd`. Pandas digunakan untuk mengolah data dalam bentuk tabel (DataFrame) agar mudah disimpan ke CSV.

```python
def scrape_tokopedia_reviews(count=1000):
    print(f"Scraping {count} reviews for Tokopedia...")
```

- **Baris 4**: Mendefinisikan fungsi `scrape_tokopedia_reviews` dengan parameter default `count=1000` (mengambil 1000 ulasan).
- **Baris 5**: Mencetak pesan ke layar bahwa proses scraping sedang dimulai.

```python
    result, continuation_token = reviews(
        'com.tokopedia.tkpd',
        lang='id', # Indonesian
        country='id', # Indonesia
        sort=Sort.NEWEST,
        count=count,
        filter_score_with=None
    )
```

- **Baris 6-13**: Memanggil fungsi `reviews` untuk mengambil data.
  - `'com.tokopedia.tkpd'`: ID aplikasi Tokopedia di Play Store.
  - `lang='id'` & `country='id'`: Mengambil ulasan berbahasa Indonesia dari store Indonesia.
  - `sort=Sort.NEWEST`: Mengurutkan ulasan dari yang terbaru.
  - `count=count`: Jumlah ulasan yang diambil.

```python
    df = pd.DataFrame(result)
    # Keep relevant columns
    df = df[['content', 'score', 'at', 'userName']]
```

- **Baris 15**: Mengubah hasil scraping (list of dictionaries) menjadi DataFrame Pandas agar mudah diolah.
- **Baris 17**: Memilih hanya kolom penting: `content` (isi ulasan), `score` (bintang 1-5), `at` (tanggal), dan `userName`.

```python
    output_file = 'tokopedia_reviews.csv'
    df.to_csv(output_file, index=False)
    print(f"Successfully scraped {len(df)} reviews and saved to {output_file}")
```

- **Baris 19-20**: Menyimpan data ke file `tokopedia_reviews.csv` tanpa menyertakan indeks baris.
- **Baris 21**: Memberikan konfirmasi bahwa data berhasil disimpan.

---

## 2. Predictor (`predictor.py`)

File ini bertugas melatih model Machine Learning untuk memprediksi sentimen.

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
import pickle
```

- **Baris 1-6**: Import library.
  - `sklearn`: Library Machine Learning.
  - `train_test_split`: Untuk membagi data latih dan uji.
  - `TfidfVectorizer`: Mengubah teks menjadi angka (vektor).
  - `MultinomialNB`: Algoritma Naive Bayes (cocok untuk teks).
  - `pickle`: Untuk menyimpan model yang sudah dilatih.

```python
def train_model(data_path='tokopedia_reviews.csv', ...):
    print("Loading data...")
    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        ...
```

- **Baris 8-14**: Fungsi utama untuk melatih model. Membaca file CSV hasil scraping. Jika file tidak ada, akan muncul error.

```python
    def get_sentiment(score):
        if score <= 3:
            return 0 # Negative
        else:
            return 1 # Positive

    df['sentiment'] = df['score'].apply(get_sentiment)
```

- **Baris 22-28**: Melakukan pelabelan data (Labeling).
  - Jika bintang 1-3, dianggap **Negatif (0)**.
  - Jika bintang 4-5, dianggap **Positif (1)**.

```python
    X = df['content'].astype(str)
    y = df['sentiment']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

- **Baris 32-33**: Memisahkan fitur (X = teks ulasan) dan target (y = sentimen).
- **Baris 36**: Membagi data menjadi 80% data latih (`train`) dan 20% data uji (`test`).

```python
    # Vectorization
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
```

- **Baris 40-42**: Proses **Vektorisasi**. Komputer tidak mengerti teks, jadi teks diubah menjadi angka menggunakan TF-IDF. `fit_transform` pada data latih mempelajari kosakata, `transform` pada data uji menggunakan kosakata yang sama.

```python
    # Train model
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
```

- **Baris 46-47**: Melatih model Naive Bayes menggunakan data latih yang sudah divektorisasi.

```python
    # Evaluate
    y_pred = model.predict(X_test_vec)
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))
```

- **Baris 50-52**: Menguji model dengan data uji dan mencetak laporan akurasi (Precision, Recall, F1-Score).

```python
    # Save model and vectorizer
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
```

- **Baris 56-59**: Menyimpan model dan vectorizer ke file `.pkl` agar bisa digunakan nanti tanpa perlu melatih ulang.

```python
def predict_sentiment(text, ...):
    ...
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    sentiment = "Positive" if prediction == 1 else "Negative"
    return sentiment
```

- **Baris 62-75**: Fungsi untuk memprediksi teks baru.
  1. Memuat model yang disimpan.
  2. Mengubah teks input menjadi vektor.
  3. Melakukan prediksi (0 atau 1).
  4. Mengembalikan label "Positive" atau "Negative".
