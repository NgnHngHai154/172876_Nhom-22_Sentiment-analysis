"""Dự đoán phát hiện phàn nàn và thống kê trên văn bản thô (hỗ trợ Pipeline thống nhất và mô hình rời)."""
import json
from typing import Optional

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.config import LABEL_NAMES, MODEL_DIR
from src.evaluate import get_positive_scores
from src.preprocess import preprocess, segment


def load_threshold(default: float = 0.5) -> float:
    """Đọc ngưỡng tối ưu từ models/model_meta.json nếu có, ngược lại dùng default."""
    meta_path = MODEL_DIR / "model_meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return float(meta.get("best_threshold", default))
    return default


def _coerce_text(value) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value)


def _normalize_domain(value) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "unknown"
    s = str(value).strip()
    if not s or s.lower() in {"không chọn", "none", "nan"}:
        return "unknown"
    return s


def _normalize_domains(domains, n: int) -> list:
    if domains is None:
        return ["unknown"] * n
    if isinstance(domains, str):
        return [_normalize_domain(domains)] * n
    dom_list = list(domains)
    if len(dom_list) != n:
        raise ValueError(f"Độ dài domains ({len(dom_list)}) phải khớp số lượng văn bản ({n}).")
    return [_normalize_domain(d) for d in dom_list]


def _expects_dataframe(model) -> bool:
    if isinstance(model, Pipeline) and len(model.steps) >= 1:
        first = model.steps[0][1]
        if isinstance(first, ColumnTransformer):
            return True
    return isinstance(model, ColumnTransformer)


def predict(texts, model, vectorizer=None, threshold: Optional[float] = None, domains=None):
    """Phát hiện phàn nàn trong văn bản THÔ.

    Hỗ trợ cả:
    - Pipeline thống nhất: `predict(texts, best_pipeline, domains=...)`
    - Legacy: `predict(texts, clf, vectorizer, threshold=...)`
    """
    if isinstance(texts, str):
        raw_texts = [texts]
    else:
        raw_texts = [_coerce_text(t) for t in texts]

    if len(raw_texts) == 0:
        return []

    th = load_threshold() if threshold is None else float(threshold)
    norm_domains = _normalize_domains(domains, len(raw_texts))

    clean_texts = [preprocess(t) for t in raw_texts]
    cleaned_tokens = [segment(ct) for ct in clean_texts]

    if vectorizer is not None:
        X = vectorizer.transform(cleaned_tokens)
    elif _expects_dataframe(model):
        cleaned_neg = [segment(ct, mark_negation=True) for ct in clean_texts]
        X = pd.DataFrame({
            "review": raw_texts,
            "clean_text": clean_texts,
            "clean_tokens": cleaned_tokens,
            "clean_tokens_neg": cleaned_neg,
            "domain": norm_domains,
        })
    else:
        X = cleaned_tokens

    probs = get_positive_scores(model, X)
    preds = (probs >= th).astype(int)
    return [
        {
            "text": t,
            "label": int(lb),
            "label_name": LABEL_NAMES[int(lb)],
            "p_complaint": round(float(p), 4),
            "p_no_complaint": round(float(1.0 - p), 4),
            "threshold": th,
        }
        for t, lb, p in zip(raw_texts, preds, probs)
    ]


def summarize(results):
    """Thống kê tỷ lệ phàn nàn từ kết quả predict."""
    n = len(results)
    complaint = sum(1 for r in results if r["label"] == 1)
    no_complaint = n - complaint
    return {
        "n": n,
        "complaint": complaint,
        "no_complaint": no_complaint,
        "complaint_ratio": round(complaint / n, 4) if n else 0.0,
        "no_complaint_ratio": round(no_complaint / n, 4) if n else 0.0,
    }
