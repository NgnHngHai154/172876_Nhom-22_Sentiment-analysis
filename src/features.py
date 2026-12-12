"""Trích xuất đặc trưng TF-IDF (chỉ fit trên tập train)."""
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf(
    train_texts,
    ngram_range=(1, 2),
    min_df=2,
    max_features=None,
    sublinear_tf=True,
):
    """Fit TF-IDF CHỈ trên train_texts (đã qua preprocess & segment).

    Trả về: (vectorizer, X_train)
    Val/test: dùng vectorizer.transform(texts), không fit lại.
    """
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
        token_pattern=r"(?u)\b\w+\b|[!?]",
    )
    X_train = vectorizer.fit_transform(train_texts)
    return vectorizer, X_train
