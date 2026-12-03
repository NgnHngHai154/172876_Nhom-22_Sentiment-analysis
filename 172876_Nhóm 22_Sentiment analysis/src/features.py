from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(train_texts, ngram_range=(1, 2), min_df=2,
                max_features=None, sublinear_tf=True):
    """Fit TF-IDF CHỈ trên train_texts (đã qua preprocess).

    Trả về: (vectorizer, X_train)
    Val/test: dùng vectorizer.transform(texts), không fit lại.
    """
    raise NotImplementedError  # Dương Mai