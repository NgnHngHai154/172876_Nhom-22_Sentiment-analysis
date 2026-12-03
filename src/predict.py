from src.preprocess import preprocess
from src.config import LABEL_NAMES


def predict(texts, model, vectorizer):
    """Dự đoán cảm xúc cho văn bản THÔ.

    texts: 1 chuỗi hoặc list chuỗi.
    Trả về list dict, mỗi phần tử:
      {
        "text": str,            # văn bản gốc
        "label": int,           # 0 hoặc 1
        "label_name": str,      # "tích cực" / "tiêu cực"
        "p_negative": float,    # P(tiêu cực)
        "p_positive": float,    # 1 - p_negative
      }
    """
    raise NotImplementedError  # Đức Anh


def summarize(results):
    """Thống kê tỷ lệ tích cực/tiêu cực từ kết quả predict.

    Trả về dict: {"n": int, "positive": int, "negative": int,
                  "positive_ratio": float, "negative_ratio": float}
    """
    raise NotImplementedError  # Đức Anh