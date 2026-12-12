"""Trích xuất đặc trưng TF-IDF và pipeline đa góc nhìn (Word/Char TF-IDF, Metadata, Domain, NB-ratio)."""
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder

from src.preprocess import extract_text_signals

META_FEATURE_NAMES = [
    "log_word_count",
    "log_char_len",
    "qmark_count",
    "exclam_count",
    "has_elongated",
    "negation_count",
    "contrast_count",
    "emo_pos_count",
    "emo_neg_count",
    "star_1_2",
    "star_4_5",
]


def _coerce_text_series(texts) -> List[str]:
    if isinstance(texts, pd.DataFrame):
        if texts.shape[1] == 0:
            return []
        seq = texts.iloc[:, 0].tolist()
    elif isinstance(texts, (pd.Series, np.ndarray)):
        seq = texts.tolist()
    else:
        seq = list(texts)
    out: List[str] = []
    for item in seq:
        if item is None or (isinstance(item, float) and item != item):
            out.append("")
        else:
            out.append(str(item))
    return out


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
    cleaned = _coerce_text_series(train_texts)
    X_train = vectorizer.fit_transform(cleaned)
    return vectorizer, X_train


class SafeTextImputer(BaseEstimator, TransformerMixin):
    """Chuyển đổi chuỗi văn bản có thể chứa NaN/None thành danh sách str an toàn."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> List[str]:
        return _coerce_text_series(X)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            return np.array(["text"], dtype=object)
        return np.asarray(input_features, dtype=object)


class DomainNormalizer(BaseEstimator, TransformerMixin):
    """Chuẩn hóa cột domain, ép None/NaN/rỗng/'Không chọn' về 'unknown'."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            vals = X.iloc[:, 0].tolist() if X.shape[1] > 0 else []
        elif isinstance(X, pd.Series):
            vals = X.tolist()
        elif isinstance(X, np.ndarray):
            vals = X.ravel().tolist()
        else:
            vals = list(X)

        out = []
        for v in vals:
            if v is None or (isinstance(v, float) and v != v):
                out.append("unknown")
            else:
                s = str(v).strip()
                if not s or s.lower() in {"không chọn", "none", "nan"}:
                    out.append("unknown")
                else:
                    out.append(s)
        return np.array(out, dtype=object).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["domain"], dtype=object)


class TextMetaExtractor(BaseEstimator, TransformerMixin):
    """Trích xuất 11 đặc trưng metadata thưa/số từ review, clean_text, clean_tokens."""

    def fit(self, X, y=None):
        self.feature_names_out_ = np.array(META_FEATURE_NAMES, dtype=object)
        return self

    def transform(self, X) -> sp.csr_matrix:
        if isinstance(X, pd.DataFrame):
            n = len(X)
            reviews = X["review"].tolist() if "review" in X.columns else [""] * n
            cleans = X["clean_text"].tolist() if "clean_text" in X.columns else [None] * n
            tokens = X["clean_tokens"].tolist() if "clean_tokens" in X.columns else [None] * n
        else:
            records = list(X)
            if records and isinstance(records[0], dict):
                reviews = [r.get("review", "") for r in records]
                cleans = [r.get("clean_text", None) for r in records]
                tokens = [r.get("clean_tokens", None) for r in records]
            else:
                reviews = [r[0] if len(r) > 0 else "" for r in records]
                cleans = [r[1] if len(r) > 1 else None for r in records]
                tokens = [r[2] if len(r) > 2 else None for r in records]

        rows = np.zeros((len(reviews), len(META_FEATURE_NAMES)), dtype=np.float64)
        for idx, (raw_t, cln_t, tok_t) in enumerate(zip(reviews, cleans, tokens)):
            sig = extract_text_signals(raw_t, clean_text=cln_t, clean_tokens=tok_t)
            rows[idx, 0] = np.log1p(sig["word_count"])
            rows[idx, 1] = np.log1p(sig["char_len"])
            rows[idx, 2] = sig["qmark_count"]
            rows[idx, 3] = sig["exclam_count"]
            rows[idx, 4] = sig["has_elongated"]
            rows[idx, 5] = sig["negation_count"]
            rows[idx, 6] = sig["contrast_count"]
            rows[idx, 7] = sig["emo_pos_count"]
            rows[idx, 8] = sig["emo_neg_count"]
            rows[idx, 9] = sig["star_1_2"]
            rows[idx, 10] = sig["star_4_5"]
        return sp.csr_matrix(rows)

    def get_feature_names_out(self, input_features=None):
        return np.array(META_FEATURE_NAMES, dtype=object)


class NBFeatureTransformer(BaseEstimator, TransformerMixin):
    """Tính trọng số log-count ratio Naive Bayes (Wang & Manning 2012) trên TF-IDF thưa."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X_csr = sp.csr_matrix(X, dtype=np.float64)
        y_arr = np.asarray(y).ravel()
        n_features = X_csr.shape[1]
        self.n_features_in_ = n_features

        pos_mask = y_arr == 1
        neg_mask = y_arr == 0
        if not np.any(pos_mask) or not np.any(neg_mask):
            self.r_ = np.ones(n_features, dtype=np.float64)
            return self

        p = np.asarray(X_csr[pos_mask].sum(axis=0)).ravel() + self.alpha
        q = np.asarray(X_csr[neg_mask].sum(axis=0)).ravel() + self.alpha

        p_norm = p / max(float(p.sum()), 1e-12)
        q_norm = q / max(float(q.sum()), 1e-12)

        r = np.log(p_norm / q_norm)

        # Bảo vệ các cột có tổng bằng 0 hoặc phương sai bằng 0 để tránh trọng số giả/NaN/Inf
        col_sum = np.asarray(X_csr.sum(axis=0)).ravel()
        col_sq_sum = np.asarray(X_csr.power(2).sum(axis=0)).ravel()
        n_rows = max(X_csr.shape[0], 1)
        col_var = (col_sq_sum / n_rows) - np.square(col_sum / n_rows)
        invalid_mask = (col_sum <= 0.0) | (col_var <= 1e-12)
        r[invalid_mask] = 0.0
        self.r_ = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        return self

    def transform(self, X):
        X_csr = sp.csr_matrix(X, dtype=np.float64)
        return (X_csr @ sp.diags(self.r_)).tocsr()

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        if hasattr(self, "feature_names_in_"):
            return np.asarray(self.feature_names_in_, dtype=object)
        n = getattr(self, "n_features_in_", 0)
        return np.array([f"nb_f{i}" for i in range(n)], dtype=object)


def build_feature_pipeline(
    use_char: bool = True,
    use_meta: bool = True,
    use_domain: bool = True,
    use_nb_weights: bool = False,
    nb_alpha: float = 1.0,
    word_col: str = "clean_tokens",
    word_ngram_range: Tuple[int, int] = (1, 2),
    word_min_df: int = 1,
    word_max_df: float = 0.95,
    word_max_features: Optional[int] = 20000,
    word_sublinear_tf: bool = True,
    char_ngram_range: Tuple[int, int] = (3, 5),
    char_min_df: int = 2,
    char_max_df: float = 0.95,
    char_max_features: Optional[int] = 30000,
    char_sublinear_tf: bool = True,
) -> ColumnTransformer:
    """Xây dựng ColumnTransformer đa nhánh cho văn bản ViOCD."""
    word_steps = [
        ("impute", SafeTextImputer()),
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=word_ngram_range,
                min_df=word_min_df,
                max_df=word_max_df,
                max_features=word_max_features,
                sublinear_tf=word_sublinear_tf,
                token_pattern=r"(?u)\b\w+\b|[!?]",
            ),
        ),
    ]
    if use_nb_weights:
        word_steps.append(("nb", NBFeatureTransformer(alpha=nb_alpha)))

    transformers = [
        ("word", Pipeline(word_steps), word_col),
    ]

    if use_char:
        char_steps = [
            ("impute", SafeTextImputer()),
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=char_ngram_range,
                    min_df=char_min_df,
                    max_df=char_max_df,
                    max_features=char_max_features,
                    sublinear_tf=char_sublinear_tf,
                ),
            ),
        ]
        if use_nb_weights:
            char_steps.append(("nb", NBFeatureTransformer(alpha=nb_alpha)))
        transformers.append(("char", Pipeline(char_steps), "clean_text"))

    if use_meta:
        meta_pipe = Pipeline([
            ("extract", TextMetaExtractor()),
            ("scale", MaxAbsScaler()),
        ])
        transformers.append(("meta", meta_pipe, ["review", "clean_text", "clean_tokens"]))

    if use_domain:
        domain_pipe = Pipeline([
            ("norm", DomainNormalizer()),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("domain", domain_pipe, ["domain"]))

    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.8)
