"""Huấn luyện mô hình Logistic Regression."""
from sklearn.linear_model import LogisticRegression
from src.config import RANDOM_STATE


def train_model(
    X_train,
    y_train,
    C: float = 1.0,
    class_weight=None,
    max_iter: int = 1000,
):
    """Huấn luyện Logistic Regression (mặc định L2), trả về mô hình đã fit."""
    clf = LogisticRegression(
        C=C,
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, y_train)
    return clf
