from sklearn.linear_model import LogisticRegression
from src.config import RANDOM_STATE


def train_model(X_train, y_train, C=1.0, penalty="l2",
                class_weight=None, max_iter=1000):
    """Huấn luyện Logistic Regression, trả về mô hình đã fit."""
    raise NotImplementedError  # Mỹ