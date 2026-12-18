"""Đánh giá mô hình phát hiện phàn nàn (hỗ trợ Pipeline, Calibrated/Voting/Stacking/NB và ngưỡng tùy chỉnh)."""
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline


def get_positive_scores(model, X) -> np.ndarray:
    """Lấy xác suất lớp 1 từ predict_proba hoặc chuyển đổi sigmoid từ decision_function."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(X), dtype=float).ravel()
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -50.0, 50.0)))
    return np.asarray(model.predict(X), dtype=float).ravel()


def _extract_feature_weights(estimator) -> Optional[np.ndarray]:
    """Trích xuất vector trọng số đặc trưng từ mô hình tuyến tính, NB, Calibrated, Voting hoặc Stacking."""
    if isinstance(estimator, Pipeline):
        estimator = estimator.steps[-1][1]

    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        return coef[0] if coef.ndim > 1 else coef.ravel()

    if isinstance(estimator, ComplementNB):
        if hasattr(estimator, "feature_log_prob_") and estimator.feature_log_prob_.shape[0] >= 2:
            # Trong ComplementNB, cột 0 là phần bù lớp 0 (tức lớp 1), cột 1 là phần bù lớp 1 (tức lớp 0)
            return np.asarray(
                estimator.feature_log_prob_[0] - estimator.feature_log_prob_[1],
                dtype=float,
            )

    if isinstance(estimator, MultinomialNB) or hasattr(estimator, "feature_log_prob_"):
        flp = np.asarray(estimator.feature_log_prob_, dtype=float)
        if flp.shape[0] >= 2:
            return flp[1] - flp[0]

    if isinstance(estimator, CalibratedClassifierCV):
        parts = []
        for cc in getattr(estimator, "calibrated_classifiers_", []):
            base = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
            if base is not None:
                w = _extract_feature_weights(base)
                if w is not None:
                    parts.append(w)
        if parts:
            return np.mean(parts, axis=0)

    if isinstance(estimator, VotingClassifier):
        ests = getattr(estimator, "estimators_", [])
        raw_weights = getattr(estimator, "weights", None)
        if raw_weights is None:
            raw_weights = [1.0] * len(ests)
        weighted_parts = []
        total_w = 0.0
        for est, wt in zip(ests, raw_weights):
            w = _extract_feature_weights(est)
            if w is not None:
                norm = np.linalg.norm(w)
                if norm > 0:
                    w = w / norm
                weighted_parts.append(float(wt) * w)
                total_w += float(wt)
        if weighted_parts and total_w > 0:
            return np.sum(weighted_parts, axis=0) / total_w

    if isinstance(estimator, StackingClassifier):
        ests = getattr(estimator, "estimators_", [])
        final_est = getattr(estimator, "final_estimator_", None)
        if final_est is not None and hasattr(final_est, "coef_"):
            meta_w = np.asarray(final_est.coef_, dtype=float).ravel()
        else:
            meta_w = np.ones(len(ests), dtype=float) / max(len(ests), 1)
        weighted_parts = []
        for idx, est in enumerate(ests):
            w = _extract_feature_weights(est)
            if w is not None and idx < len(meta_w):
                norm = np.linalg.norm(w)
                if norm > 0:
                    w = w / norm
                weighted_parts.append(float(meta_w[idx]) * w)
        if weighted_parts:
            return np.sum(weighted_parts, axis=0)

    return None


def _format_feature_label(name: str) -> str:
    """Làm gọn tiền tố ColumnTransformer/Pipeline để nhãn trực quan dễ đọc."""
    s = str(name)
    if s.startswith("word__"):
        return s[len("word__"):]
    if s.startswith("char__"):
        return f"[char] {s[len('char__'):]}"
    if s.startswith("meta__"):
        return f"[meta] {s[len('meta__'):]}"
    if s.startswith("domain__"):
        tail = s[len("domain__"):]
        if tail.startswith("domain_"):
            tail = tail[len("domain_"):]
        return f"[domain] {tail}"
    return s


def evaluate(
    model,
    X,
    y_true,
    split_name: str = "test",
    threshold: float = 0.5,
    show_plot: bool = True,
    save_path: Path = None,
):
    """Đánh giá mô hình trên (X, y_true) tại ngưỡng `threshold` và trả về dict chỉ số."""
    probs = get_positive_scores(model, X)
    y_pred = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    labels_txt = ["0 - Không phàn nàn", "1 - Phàn nàn"]

    metrics = {
        "split": split_name,
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": cm,
    }

    print(f"=== {split_name} (threshold={threshold}) ===")
    print(classification_report(y_true, y_pred, target_names=labels_txt, digits=4, zero_division=0))

    if show_plot or save_path is not None:
        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_txt)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"Confusion Matrix ({split_name}, th={threshold})")
        plt.tight_layout()
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
        if show_plot:
            plt.show()
        else:
            plt.close(fig)

    return metrics


def plot_top_features(
    model,
    vectorizer=None,
    top_n: int = 15,
    show_plot: bool = True,
    save_path: Path = None,
):
    """Trực quan hóa Top từ khóa trọng số dương (Phàn nàn) và âm (Không phàn nàn)."""
    est = model
    feat_transformer = vectorizer

    if isinstance(model, Pipeline):
        if feat_transformer is None and len(model.steps) >= 2:
            feat_transformer = model.steps[-2][1]
        est = model.steps[-1][1]

    if feat_transformer is None or not hasattr(feat_transformer, "get_feature_names_out"):
        raise ValueError("Cần truyền vectorizer hoặc Pipeline có bước trích xuất đặc trưng hỗ trợ get_feature_names_out().")

    raw_names = np.asarray(feat_transformer.get_feature_names_out(), dtype=object)
    names = np.array([_format_feature_label(n) for n in raw_names], dtype=object)

    coefs = _extract_feature_weights(est)
    if coefs is None:
        raise ValueError(f"Không thể trích xuất trọng số đặc trưng từ mô hình {type(est).__name__}.")

    k = min(int(top_n), len(coefs))
    top_pos_idx = np.argsort(coefs)[-k:]
    top_neg_idx = np.argsort(coefs)[:k][::-1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].barh(names[top_neg_idx][::-1], coefs[top_neg_idx][::-1], color="#4C78A8")
    axes[0].set_title(f"Top {k} đặc trưng → 0 (Không phàn nàn)")
    axes[0].set_xlabel("Trọng số (w)")

    axes[1].barh(names[top_pos_idx], coefs[top_pos_idx], color="#E45756")
    axes[1].set_title(f"Top {k} đặc trưng → 1 (Phàn nàn)")
    axes[1].set_xlabel("Trọng số (w)")

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    pos_list = list(zip(names[top_pos_idx][::-1], np.round(coefs[top_pos_idx][::-1], 3)))
    neg_list = list(zip(names[top_neg_idx], np.round(coefs[top_neg_idx], 3)))
    return pos_list, neg_list


def bootstrap_ci(
    y_true,
    y_prob,
    threshold: float = 0.55,
    n_boot: int = 2000,
    seed: int = 42,
):
    """Tính khoảng tin cậy 95% (Bootstrap percentile) trên tập đánh giá."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    y_pred = (p_arr >= threshold).astype(int)
    rng = np.random.default_rng(seed)
    n = len(y_arr)

    accs, f1_1s, f1_macros = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_arr[idx], y_pred[idx]
        accs.append(accuracy_score(yt, yp))
        f1_1s.append(f1_score(yt, yp, pos_label=1, zero_division=0))
        f1_macros.append(f1_score(yt, yp, average="macro", zero_division=0))

    def _ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "n_boot": int(n_boot),
        "accuracy_ci95": _ci(accs),
        "f1_1_ci95": _ci(f1_1s),
        "f1_macro_ci95": _ci(f1_macros),
    }


def evaluate_by_domain(model, df_test, threshold: float = 0.55):
    """Thống kê kết quả chi tiết trên từng domain trong tập test."""
    import pandas as pd

    probs = get_positive_scores(model, df_test)
    preds = (probs >= threshold).astype(int)
    work = df_test[["domain", "label"]].copy()
    work["y_pred"] = preds

    rows = []
    for dom, grp in work.groupby("domain"):
        yt = grp["label"].astype(int).values
        yp = grp["y_pred"].astype(int).values
        rows.append({
            "domain": str(dom),
            "n": int(len(grp)),
            "complaint_rate": round(float(yt.mean()), 4),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "precision_1": round(float(precision_score(yt, yp, pos_label=1, zero_division=0)), 4),
            "recall_1": round(float(recall_score(yt, yp, pos_label=1, zero_division=0)), 4),
            "f1_1": round(float(f1_score(yt, yp, pos_label=1, zero_division=0)), 4),
            "f1_macro": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        })
    return pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)


def plot_learning_curve(
    estimator,
    X,
    y,
    cv=5,
    show_plot: bool = True,
    save_path: Path = None,
):
    """Vẽ Learning Curve (Train F1 vs CV F1 theo kích thước tập huấn luyện)."""
    from sklearn.model_selection import learning_curve

    sizes, tr_scores, va_scores = learning_curve(
        estimator,
        X,
        y,
        cv=cv,
        scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 5),
        n_jobs=-1,
    )
    tr_mean, tr_std = tr_scores.mean(axis=1), tr_scores.std(axis=1)
    va_mean, va_std = va_scores.mean(axis=1), va_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(sizes, tr_mean, marker="o", color="#4C78A8", label="Train F1(1)")
    ax.fill_between(sizes, tr_mean - tr_std, tr_mean + tr_std, alpha=0.15, color="#4C78A8")
    ax.plot(sizes, va_mean, marker="s", color="#E45756", label="CV 5-fold F1(1)")
    ax.fill_between(sizes, va_mean - va_std, va_mean + va_std, alpha=0.15, color="#E45756")
    ax.set_title("Learning Curve (VotingEnsemble trên train_dd)")
    ax.set_xlabel("Số mẫu huấn luyện")
    ax.set_ylabel("F1-score lớp 1 (Phàn nàn)")
    ax.set_ylim(0.84, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    return {
        "train_sizes": [int(s) for s in sizes],
        "train_f1_mean": [round(float(v), 4) for v in tr_mean],
        "cv_f1_mean": [round(float(v), 4) for v in va_mean],
        "cv_f1_std": [round(float(v), 4) for v in va_std],
    }
