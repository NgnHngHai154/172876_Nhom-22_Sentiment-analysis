from src.preprocess import preprocess
from src.config import LABEL_NAMES


def predict(texts, model, vectorizer):
    """Phát hiện phàn nàn trong văn bản THÔ.

    texts: 1 chuỗi hoặc list chuỗi.
    Trả về list dict, mỗi phần tử:
      {
        "text": str,            # văn bản gốc
        "label": int,           # 0 hoặc 1
        "label_name": str,      # "không phàn nàn" / "phàn nàn"
        "p_complaint": float,   # P(phàn nàn)
        "p_no_complaint": float, # 1 - p_complaint
      }
    """
    raise NotImplementedError  # Đức Anh


def summarize(results):
    """Thống kê tỷ lệ phàn nàn từ kết quả predict.

    Trả về dict: {"n": int, "complaint": int, "no_complaint": int,
                  "complaint_ratio": float, "no_complaint_ratio": float}
    """
    raise NotImplementedError  # Đức Anh