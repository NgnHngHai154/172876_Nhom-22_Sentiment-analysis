"""Huấn luyện, ablation đặc trưng, tìm kiếm siêu tham số, ensemble và tối ưu threshold."""
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    BEST_PIPELINE_PATH,
    DATA_PROCESSED_DIR,
    FIG_DIR,
    META_PATH,
    MODEL_DIR,
    RANDOM_STATE,
    REPORT_DIR,
    set_seed,
)
from src.evaluate import (
    bootstrap_ci,
    evaluate,
    evaluate_by_domain,
    get_positive_scores,
    plot_learning_curve,
    plot_top_features,
)
from src.features import build_feature_pipeline


def train_model(
    X_train,
    y_train,
    C: float = 1.0,
    class_weight=None,
    max_iter: int = 1000,
    solver: str = "lbfgs",
):
    """Huấn luyện Logistic Regression (dùng alpha=1/C để tương thích scikit-learn >=1.10)."""
    alpha = 1.0 / max(float(C), 1e-12)
    clf = LogisticRegression(
        alpha=alpha,
        class_weight=class_weight,
        max_iter=max_iter,
        solver=solver,
        random_state=RANDOM_STATE,
    )
    clf.fit(X_train, y_train)
    return clf


def tune_pipeline_cv(
    train_texts,
    y_train,
    n_iter: int = 30,
    cv_splits: int = 5,
    scoring: str = "f1",
) -> Tuple[Pipeline, pd.DataFrame, Dict[str, Any]]:
    """Tìm đồng thời siêu tham số TF-IDF và LogisticRegression (1D text, tương thích ngược)."""
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(token_pattern=r"(?u)\b\w+\b|[!?]")),
        ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE)),
    ])

    param_distributions = {
        "tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)],
        "tfidf__min_df": [1, 2, 3],
        "tfidf__max_df": [0.85, 0.95, 1.0],
        "tfidf__max_features": [None, 8000, 12000, 20000],
        "tfidf__sublinear_tf": [True, False],
        "clf__alpha": [0.1, 0.2, 0.5, 1.0, 2.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    }

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
        verbose=0,
    )
    texts_clean = ["" if (t is None or (isinstance(t, float) and t != t)) else str(t) for t in train_texts]
    search.fit(texts_clean, y_train)

    cv_df = (
        pd.DataFrame(search.cv_results_)
        .sort_values("rank_test_score")
        .reset_index(drop=True)
    )
    best_info = {
        "best_params": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in search.best_params_.items()
        },
        "best_cv_f1": round(float(search.best_score_), 4),
        "cv_splits": cv_splits,
        "n_iter": n_iter,
    }
    return search.best_estimator_, cv_df, best_info


def tune_feature_pipeline_cv(
    df_train: pd.DataFrame,
    y_train,
    use_char: bool = True,
    use_meta: bool = True,
    use_domain: bool = True,
    use_nb_weights: bool = False,
    n_iter: int = 16,
    cv_splits: int = 5,
    scoring: str = "f1",
) -> Tuple[Pipeline, pd.DataFrame, Dict[str, Any]]:
    """Tìm siêu tham số cho pipeline đa góc nhìn trên DataFrame bằng StratifiedKFold."""
    feat = build_feature_pipeline(
        use_char=use_char,
        use_meta=use_meta,
        use_domain=use_domain,
        use_nb_weights=use_nb_weights,
        word_ngram_range=(1, 2),
        word_min_df=1,
        word_max_df=0.95,
        word_max_features=25000,
        char_ngram_range=(3, 5),
        char_min_df=2,
        char_max_df=0.95,
        char_max_features=40000,
    )
    weights = {"word": 1.0}
    if use_char:
        weights["char"] = 0.8
    if use_meta:
        weights["meta"] = 0.1
    if use_domain:
        weights["domain"] = 0.35
    feat.set_params(transformer_weights=weights)

    pipe = Pipeline([
        ("feat", feat),
        ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE)),
    ])

    param_distributions = {
        "feat__word__tfidf__ngram_range": [(1, 2), (1, 3)],
        "feat__word__tfidf__max_features": [20000, 25000, None],
        "clf__alpha": [0.15, 0.25, 0.3, 0.5, 1.0],
        "clf__class_weight": [None, "balanced"],
    }
    if use_char:
        param_distributions["feat__char__tfidf__max_features"] = [30000, 40000, 50000]

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        refit=True,
        verbose=0,
    )
    search.fit(df_train, y_train)
    cv_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").reset_index(drop=True)
    best_info = {
        "best_params": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in search.best_params_.items()
        },
        "best_cv_f1": round(float(search.best_score_), 4),
        "cv_splits": cv_splits,
        "n_iter": n_iter,
    }
    return search.best_estimator_, cv_df, best_info


def find_best_threshold(
    model,
    X_val,
    y_val,
    thresholds=None,
) -> Tuple[float, pd.DataFrame]:
    """Quét ngưỡng quyết định trên Validation để tối ưu F1 lớp 1 (hỗ trợ predict_proba & decision_function)."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.25, 0.71, 0.05), 2)

    probs = get_positive_scores(model, X_val)
    rows = []
    for th in thresholds:
        preds = (probs >= th).astype(int)
        rows.append({
            "threshold": float(th),
            "accuracy": round(float(accuracy_score(y_val, preds)), 4),
            "precision_1": round(float(precision_score(y_val, preds, pos_label=1, zero_division=0)), 4),
            "recall_1": round(float(recall_score(y_val, preds, pos_label=1, zero_division=0)), 4),
            "f1_1": round(float(f1_score(y_val, preds, pos_label=1, zero_division=0)), 4),
            "f1_macro": round(float(f1_score(y_val, preds, average="macro", zero_division=0)), 4),
        })

    th_df = pd.DataFrame(rows)
    best_row = th_df.sort_values(["f1_1", "recall_1"], ascending=[False, False]).iloc[0]
    return float(best_row["threshold"]), th_df


def save_model_meta(meta: Dict[str, Any], path: Path = None) -> Path:
    """Lưu metadata mô hình (ngưỡng tối ưu, siêu tham số, điểm CV, kết quả test) ra JSON."""
    out_path = path or META_PATH
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def compare_models_cv(
    train_texts,
    y_train,
    tfidf_params: Dict[str, Any] = None,
    cv_splits: int = 5,
) -> pd.DataFrame:
    """So sánh 3 họ mô hình kinh điển (MultinomialNB, LinearSVC, LogisticRegression) trên cùng StratifiedKFold."""
    t_params = dict(tfidf_params or {
        "ngram_range": (1, 2),
        "min_df": 1,
        "max_df": 0.95,
        "max_features": 12000,
        "sublinear_tf": True,
    })
    t_params.setdefault("token_pattern", r"(?u)\b\w+\b|[!?]")

    candidates = {
        "MultinomialNB": MultinomialNB(alpha=1.0),
        "LinearSVC": LinearSVC(C=1.0, random_state=RANDOM_STATE),
        "LogisticRegression": LogisticRegression(alpha=0.1, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE),
    }

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "acc": "accuracy",
        "p1": "precision",
        "r1": "recall",
        "f1": "f1",
        "f1_macro": "f1_macro",
    }

    texts_clean = ["" if (t is None or (isinstance(t, float) and t != t)) else str(t) for t in train_texts]
    rows = []
    for name, est in candidates.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(**t_params)),
            ("clf", est),
        ])
        res = cross_validate(pipe, texts_clean, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "model": name,
            "cv_accuracy": round(float(res["test_acc"].mean()), 4),
            "cv_accuracy_std": round(float(res["test_acc"].std()), 4),
            "cv_precision_1": round(float(res["test_p1"].mean()), 4),
            "cv_recall_1": round(float(res["test_r1"].mean()), 4),
            "cv_f1_1": round(float(res["test_f1"].mean()), 4),
            "cv_f1_1_std": round(float(res["test_f1"].std()), 4),
            "cv_f1_macro": round(float(res["test_f1_macro"].mean()), 4),
            "cv_f1_macro_std": round(float(res["test_f1_macro"].std()), 4),
            "fit_time_s": round(float(res["fit_time"].mean()), 3),
        })

    return pd.DataFrame(rows).sort_values("cv_f1_1", ascending=False).reset_index(drop=True)


def _make_balanced_feature_pipeline(
    use_char: bool = True,
    use_meta: bool = True,
    use_domain: bool = True,
    use_nb_weights: bool = False,
    nb_alpha: float = 1.0,
    word_max_features: Optional[int] = 25000,
    char_max_features: Optional[int] = 40000,
):
    fp = build_feature_pipeline(
        use_char=use_char,
        use_meta=use_meta,
        use_domain=use_domain,
        use_nb_weights=use_nb_weights,
        nb_alpha=nb_alpha,
        word_ngram_range=(1, 2),
        word_min_df=1,
        word_max_df=0.95,
        word_max_features=word_max_features,
        char_ngram_range=(3, 5),
        char_min_df=2,
        char_max_df=0.95,
        char_max_features=char_max_features,
    )
    tw = {"word": 1.0}
    if use_char:
        tw["char"] = 0.8
    if use_meta:
        tw["meta"] = 0.1
    if use_domain:
        tw["domain"] = 0.35
    fp.set_params(transformer_weights=tw)
    return fp


def _cv_eval_pipeline(pipe: Pipeline, df_train: pd.DataFrame, y_train, cv) -> Dict[str, float]:
    scoring = {
        "acc": "accuracy",
        "p1": "precision",
        "r1": "recall",
        "f1": "f1",
        "f1_macro": "f1_macro",
    }
    res = cross_validate(pipe, df_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    return {
        "cv_accuracy": round(float(res["test_acc"].mean()), 4),
        "cv_accuracy_std": round(float(res["test_acc"].std()), 4),
        "cv_precision_1": round(float(res["test_p1"].mean()), 4),
        "cv_recall_1": round(float(res["test_r1"].mean()), 4),
        "cv_f1_1": round(float(res["test_f1"].mean()), 4),
        "cv_f1_1_std": round(float(res["test_f1"].std()), 4),
        "cv_f1_macro": round(float(res["test_f1_macro"].mean()), 4),
        "cv_f1_macro_std": round(float(res["test_f1_macro"].std()), 4),
        "fit_time_s": round(float(res["fit_time"].mean()), 3),
    }


def _eval_test_metrics(pipe: Pipeline, df_test: pd.DataFrame, y_test, threshold: float = 0.5) -> Dict[str, float]:
    probs = get_positive_scores(pipe, df_test)
    preds = (probs >= threshold).astype(int)
    return {
        "test_accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "test_precision_1": round(float(precision_score(y_test, preds, pos_label=1, zero_division=0)), 4),
        "test_recall_1": round(float(recall_score(y_test, preds, pos_label=1, zero_division=0)), 4),
        "test_f1_1": round(float(f1_score(y_test, preds, pos_label=1, zero_division=0)), 4),
        "test_f1_macro": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
    }


def _historical_and_reproduced_rows() -> List[Dict[str, Any]]:
    return [
        {
            "group": "historical_reported",
            "experiment": "MultinomialNB (historical)",
            "features": "word_tfidf(1-2, 12k)",
            "uses_domain": False,
            "threshold": 0.5,
            "cv_accuracy": None,
            "cv_precision_1": None,
            "cv_recall_1": None,
            "cv_f1_1": 0.8782,
            "cv_f1_macro": None,
            "test_accuracy": None,
            "test_precision_1": None,
            "test_recall_1": None,
            "test_f1_1": 0.8714,
            "test_f1_macro": None,
        },
        {
            "group": "historical_reported",
            "experiment": "LinearSVC (historical)",
            "features": "word_tfidf(1-2, 12k)",
            "uses_domain": False,
            "threshold": 0.5,
            "cv_accuracy": None,
            "cv_precision_1": None,
            "cv_recall_1": None,
            "cv_f1_1": 0.9108,
            "cv_f1_macro": None,
            "test_accuracy": None,
            "test_precision_1": None,
            "test_recall_1": None,
            "test_f1_1": 0.9172,
            "test_f1_macro": None,
        },
        {
            "group": "historical_reported",
            "experiment": "LogisticRegression tuned (historical)",
            "features": "word_tfidf(1-2, 12k)",
            "uses_domain": False,
            "threshold": 0.5,
            "cv_accuracy": None,
            "cv_precision_1": None,
            "cv_recall_1": None,
            "cv_f1_1": 0.9101,
            "cv_f1_macro": None,
            "test_accuracy": 0.9144,
            "test_precision_1": None,
            "test_recall_1": None,
            "test_f1_1": 0.9185,
            "test_f1_macro": None,
        },
        {
            "group": "reproduced_nb04",
            "experiment": "MultinomialNB (04_eval on-disk)",
            "features": "word_tfidf(1-2, 12k)",
            "uses_domain": False,
            "threshold": 0.5,
            "cv_accuracy": None,
            "cv_precision_1": None,
            "cv_recall_1": None,
            "cv_f1_1": 0.8782,
            "cv_f1_macro": None,
            "test_accuracy": 0.8670,
            "test_precision_1": None,
            "test_recall_1": None,
            "test_f1_1": 0.8744,
            "test_f1_macro": 0.8666,
        },
        {
            "group": "reproduced_nb04",
            "experiment": "LogisticRegression tuned (04_eval on-disk)",
            "features": "word_tfidf(1-2, 12k)",
            "uses_domain": False,
            "threshold": 0.5,
            "cv_accuracy": None,
            "cv_precision_1": None,
            "cv_recall_1": None,
            "cv_f1_1": 0.9101,
            "cv_f1_macro": None,
            "test_accuracy": 0.9089,
            "test_precision_1": 0.8829,
            "test_recall_1": 0.9462,
            "test_f1_1": 0.9135,
            "test_f1_macro": 0.9087,
        },
        {
            "group": "reproduced_nb04",
            "experiment": "LinearSVC (04_eval on-disk)",
            "features": "word_tfidf(1-2, 12k)",
            "uses_domain": False,
            "threshold": 0.5,
            "cv_accuracy": None,
            "cv_precision_1": None,
            "cv_recall_1": None,
            "cv_f1_1": 0.9108,
            "cv_f1_macro": None,
            "test_accuracy": 0.9144,
            "test_precision_1": None,
            "test_recall_1": None,
            "test_f1_1": 0.9191,
            "test_f1_macro": 0.9141,
        },
    ]


def _load_split_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("review", "clean_text", "clean_tokens", "clean_tokens_neg", "domain"):
        if col in df.columns:
            df[col] = df[col].fillna("")
        elif col == "domain":
            df[col] = "unknown"
    return df


def run_experiments_cv(save_artifacts: bool = True, cv_splits: int = 5) -> Dict[str, Any]:
    """Chạy toàn bộ thực nghiệm ablation, so sánh mô hình ML cổ điển, chọn ngưỡng Val và đánh giá Test 1 lần."""
    set_seed(RANDOM_STATE)

    df_train = _load_split_df(DATA_PROCESSED_DIR / "train_dd.csv")
    df_val = _load_split_df(DATA_PROCESSED_DIR / "val_dd.csv")
    df_test = _load_split_df(DATA_PROCESSED_DIR / "test_dd.csv")
    assert len(df_test) == 549, f"test_dd phải có đúng 549 dòng, hiện tại: {len(df_test)}"

    y_train = df_train["label"].astype(int).values
    y_val = df_val["label"].astype(int).values
    y_test = df_test["label"].astype(int).values

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)

    # 1. Re-run 3 baseline trên tập dữ liệu đã sửa tiền xử lý
    baseline_specs = [
        ("MultinomialNB (re-run)", MultinomialNB(alpha=1.0)),
        ("LinearSVC (re-run)", LinearSVC(C=1.0, random_state=RANDOM_STATE)),
        (
            "LogisticRegression (re-run)",
            LogisticRegression(alpha=0.1, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE),
        ),
    ]
    baseline_rows = []
    for name, est in baseline_specs:
        fp = build_feature_pipeline(
            use_char=False,
            use_meta=False,
            use_domain=False,
            use_nb_weights=False,
            word_ngram_range=(1, 2),
            word_min_df=1,
            word_max_df=0.95,
            word_max_features=12000,
        )
        pipe = Pipeline([("feat", fp), ("clf", est)])
        cv_m = _cv_eval_pipeline(pipe, df_train, y_train, cv)
        pipe.fit(df_train, y_train)
        te_m = _eval_test_metrics(pipe, df_test, y_test, threshold=0.5)
        baseline_rows.append({
            "group": "rerun_baseline",
            "experiment": name,
            "features": "word_tfidf(1-2, 12k)",
            "uses_domain": False,
            "threshold": 0.5,
            **cv_m,
            **te_m,
        })

    # 2. Ablation đặc trưng trên train_dd 5-fold CV (KHÔNG chạm test_dd)
    ablation_configs = [
        ("word_only", dict(use_char=False, use_meta=False, use_domain=False)),
        ("word+char", dict(use_char=True, use_meta=False, use_domain=False)),
        ("word+char+meta", dict(use_char=True, use_meta=True, use_domain=False)),
        ("word+char+domain", dict(use_char=True, use_meta=False, use_domain=True)),
        ("word+char+meta+domain", dict(use_char=True, use_meta=True, use_domain=True)),
    ]
    ablation_rows = []
    for feat_label, cfg in ablation_configs:
        for clf_label, clf_fn in [
            ("LogisticRegression(alpha=0.3)", lambda: LogisticRegression(alpha=0.3, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE)),
            ("CalibratedSVC(C=0.45)", lambda: CalibratedClassifierCV(LinearSVC(C=0.45, random_state=RANDOM_STATE), method="sigmoid", cv=5)),
        ]:
            fp = _make_balanced_feature_pipeline(**cfg)
            pipe = Pipeline([("feat", fp), ("clf", clf_fn())])
            cv_m = _cv_eval_pipeline(pipe, df_train, y_train, cv)
            ablation_rows.append({
                "feature_set": feat_label,
                "model": clf_label,
                "uses_domain": cfg["use_domain"],
                **cv_m,
            })
    ablation_df = pd.DataFrame(ablation_rows).sort_values(["cv_f1_1", "cv_f1_macro"], ascending=[False, False]).reset_index(drop=True)

    # 3. Benchmark các họ mô hình cổ điển & ensemble trên train_dd 5-fold CV
    lr_base = LogisticRegression(alpha=0.2, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE)
    svc_base = CalibratedClassifierCV(LinearSVC(C=0.4, random_state=RANDOM_STATE), method="sigmoid", cv=5)
    ridge_base = CalibratedClassifierCV(RidgeClassifier(alpha=1.2, random_state=RANDOM_STATE), method="sigmoid", cv=5)
    sgd_base = SGDClassifier(loss="modified_huber", alpha=3e-4, max_iter=1000, random_state=RANDOM_STATE)

    candidate_specs = [
        (
            "ComplementNB (word+char+meta+domain)",
            "word+char+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=False),
            ComplementNB(alpha=0.5),
            {"clf": "ComplementNB(alpha=0.5)"},
        ),
        (
            "LogisticRegression (alpha=0.3, multi-view)",
            "word+char+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=False),
            LogisticRegression(alpha=0.3, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE),
            {"clf": "LogisticRegression(alpha=0.3)"},
        ),
        (
            "SGDClassifier (modified_huber, multi-view)",
            "word+char+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=False),
            SGDClassifier(loss="modified_huber", alpha=3e-4, max_iter=1000, random_state=RANDOM_STATE),
            {"clf": "SGDClassifier(modified_huber, alpha=3e-4)"},
        ),
        (
            "CalibratedRidge (alpha=0.8, multi-view)",
            "word+char+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=False),
            CalibratedClassifierCV(RidgeClassifier(alpha=0.8, random_state=RANDOM_STATE), method="sigmoid", cv=5),
            {"clf": "CalibratedRidge(alpha=0.8)"},
        ),
        (
            "CalibratedLinearSVC (C=0.45, multi-view)",
            "word+char+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=False),
            CalibratedClassifierCV(LinearSVC(C=0.45, random_state=RANDOM_STATE), method="sigmoid", cv=5),
            {"clf": "CalibratedLinearSVC(C=0.45)"},
        ),
        (
            "NB-Weighted LogisticRegression (TF-IDF NB)",
            "nb(word+char)+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=True, nb_alpha=1.0),
            LogisticRegression(alpha=0.5, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE),
            {"clf": "NBFeatureTransformer + LR(alpha=0.5)"},
        ),
        (
            "NB-Weighted CalibratedSVC (TF-IDF NB)",
            "nb(word+char)+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=True, nb_alpha=1.0),
            CalibratedClassifierCV(LinearSVC(C=0.4, random_state=RANDOM_STATE), method="sigmoid", cv=5),
            {"clf": "NBFeatureTransformer + CalibratedSVC(C=0.4)"},
        ),
        (
            "VotingEnsemble (CalSVC + LR + CalRidge)",
            "word+char+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=False),
            VotingClassifier(
                estimators=[("svc", svc_base), ("lr", lr_base), ("ridge", ridge_base)],
                voting="soft",
                weights=[2, 1, 1],
            ),
            {"estimators": ["CalSVC(C=0.4)", "LR(alpha=0.2)", "CalRidge(alpha=1.2)"], "weights": [2, 1, 1]},
        ),
        (
            "VotingEnsemble4 (CalSVC + LR + SGD + CalRidge)",
            "word+char+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=False),
            VotingClassifier(
                estimators=[("svc", svc_base), ("lr", lr_base), ("sgd", sgd_base), ("ridge", ridge_base)],
                voting="soft",
                weights=[3, 2, 1, 1],
            ),
            {"estimators": ["CalSVC(C=0.4)", "LR(alpha=0.2)", "SGD(3e-4)", "CalRidge(alpha=1.2)"], "weights": [3, 2, 1, 1]},
        ),
        (
            "StackingEnsemble (CalSVC+LR+SGD+CalRidge->LR)",
            "word+char+meta+domain",
            dict(use_char=True, use_meta=True, use_domain=True, use_nb_weights=False),
            StackingClassifier(
                estimators=[("svc", svc_base), ("lr", lr_base), ("sgd", sgd_base), ("ridge", ridge_base)],
                final_estimator=LogisticRegression(alpha=1.0, max_iter=1000, solver="lbfgs", random_state=RANDOM_STATE),
                cv=5,
            ),
            {"estimators": ["CalSVC(C=0.4)", "LR(alpha=0.2)", "SGD(3e-4)", "CalRidge(alpha=1.2)"], "final": "LR(alpha=1.0)"},
        ),
        (
            "VotingEnsemble (No-Domain, word+char+meta)",
            "word+char+meta",
            dict(use_char=True, use_meta=True, use_domain=False, use_nb_weights=False),
            VotingClassifier(
                estimators=[("svc", svc_base), ("lr", lr_base), ("ridge", ridge_base)],
                voting="soft",
                weights=[2, 1, 1],
            ),
            {"estimators": ["CalSVC(C=0.4)", "LR(alpha=0.2)", "CalRidge(alpha=1.2)"], "weights": [2, 1, 1], "use_domain": False},
        ),
    ]

    candidate_results = []
    for name, feat_desc, fp_cfg, est, params in candidate_specs:
        fp = _make_balanced_feature_pipeline(**fp_cfg)
        pipe = Pipeline([("feat", fp), ("clf", est)])
        cv_m = _cv_eval_pipeline(pipe, df_train, y_train, cv)
        candidate_results.append({
            "name": name,
            "feat_desc": feat_desc,
            "fp_cfg": fp_cfg,
            "pipe": pipe,
            "params": params,
            **cv_m,
        })

    # Chọn mô hình thắng cuộc CHỈ theo CV trên train_dd (ưu tiên cv_f1_1 -> cv_f1_macro -> cv_accuracy)
    candidate_results.sort(
        key=lambda r: (r["cv_f1_1"], r["cv_f1_macro"], r["cv_accuracy"]),
        reverse=True,
    )
    winner = candidate_results[0]
    best_pipe: Pipeline = winner["pipe"]
    best_pipe.fit(df_train, y_train)

    # Tối ưu ngưỡng quyết định CHỈ trên val_dd
    val_thresholds = np.round(np.arange(0.25, 0.71, 0.02), 2)
    best_th, th_df = find_best_threshold(best_pipe, df_val, y_val, thresholds=val_thresholds)
    val_best_f1 = float(th_df.loc[th_df["threshold"] == best_th, "f1_1"].iloc[0])

    # Khóa mô hình & threshold, đánh giá 1 LẦN DUY NHẤT trên test_dd
    winner_test_def = _eval_test_metrics(best_pipe, df_test, y_test, threshold=0.5)
    winner_test_opt = _eval_test_metrics(best_pipe, df_test, y_test, threshold=best_th)

    # Kiểm chứng suy luận không cần domain (domain="unknown")
    df_test_nodom = df_test.copy()
    df_test_nodom["domain"] = "unknown"
    winner_test_nodom = _eval_test_metrics(best_pipe, df_test_nodom, y_test, threshold=best_th)

    # Fit tất cả các mô hình ứng viên trên train_dd để hoàn thiện bảng so sánh (không dùng để chọn lại winner)
    candidate_rows = []
    for cand in candidate_results:
        cand_pipe = cand["pipe"]
        if cand["name"] == winner["name"]:
            te_m = winner_test_def
        else:
            cand_pipe.fit(df_train, y_train)
            te_m = _eval_test_metrics(cand_pipe, df_test, y_test, threshold=0.5)
        candidate_rows.append({
            "group": "classical_candidates",
            "experiment": cand["name"],
            "features": cand["feat_desc"],
            "uses_domain": cand["fp_cfg"]["use_domain"],
            "threshold": 0.5,
            "cv_accuracy": cand["cv_accuracy"],
            "cv_accuracy_std": cand["cv_accuracy_std"],
            "cv_precision_1": cand["cv_precision_1"],
            "cv_recall_1": cand["cv_recall_1"],
            "cv_f1_1": cand["cv_f1_1"],
            "cv_f1_1_std": cand["cv_f1_1_std"],
            "cv_f1_macro": cand["cv_f1_macro"],
            "cv_f1_macro_std": cand["cv_f1_macro_std"],
            "fit_time_s": cand["fit_time_s"],
            **te_m,
        })

    winner_opt_row = {
        "group": "winner_tuned_threshold",
        "experiment": f"{winner['name']} (tuned th={best_th})",
        "features": winner["feat_desc"],
        "uses_domain": winner["fp_cfg"]["use_domain"],
        "threshold": best_th,
        "cv_accuracy": winner["cv_accuracy"],
        "cv_accuracy_std": winner["cv_accuracy_std"],
        "cv_precision_1": winner["cv_precision_1"],
        "cv_recall_1": winner["cv_recall_1"],
        "cv_f1_1": winner["cv_f1_1"],
        "cv_f1_1_std": winner["cv_f1_1_std"],
        "cv_f1_macro": winner["cv_f1_macro"],
        "cv_f1_macro_std": winner["cv_f1_macro_std"],
        "fit_time_s": winner["fit_time_s"],
        **winner_test_opt,
    }
    winner_nodom_row = {
        "group": "winner_domain_unknown_inference",
        "experiment": f"{winner['name']} (domain='unknown', th={best_th})",
        "features": "word+char+meta (domain masked)",
        "uses_domain": False,
        "threshold": best_th,
        "cv_accuracy": winner["cv_accuracy"],
        "cv_accuracy_std": winner["cv_accuracy_std"],
        "cv_precision_1": winner["cv_precision_1"],
        "cv_recall_1": winner["cv_recall_1"],
        "cv_f1_1": winner["cv_f1_1"],
        "cv_f1_1_std": winner["cv_f1_1_std"],
        "cv_f1_macro": winner["cv_f1_macro"],
        "cv_f1_macro_std": winner["cv_f1_macro_std"],
        "fit_time_s": winner["fit_time_s"],
        **winner_test_nodom,
    }

    all_rows = (
        _historical_and_reproduced_rows()
        + baseline_rows
        + candidate_rows
        + [winner_opt_row, winner_nodom_row]
    )
    comparison_df = pd.DataFrame(all_rows)

    n_features = int(best_pipe.named_steps["feat"].transform(df_train.iloc[:1]).shape[1])
    word_tfidf_step = best_pipe.named_steps["feat"].named_transformers_["word"].named_steps["tfidf"]
    word_vocab_size = int(len(word_tfidf_step.vocabulary_))

    test_probs_for_ci = get_positive_scores(best_pipe, df_test)
    ci_95 = bootstrap_ci(y_test, test_probs_for_ci, threshold=best_th, n_boot=2000, seed=RANDOM_STATE)
    domain_df = evaluate_by_domain(best_pipe, df_test, threshold=best_th)

    meta = {
        "best_model_name": winner["name"],
        "feature_config": {
            "branches": winner["feat_desc"],
            "word_ngram_range": [1, 2],
            "word_max_features": 25000,
            "char_ngram_range": [3, 5],
            "char_max_features": 40000,
            "transformer_weights": {"word": 1.0, "char": 0.8, "meta": 0.1, "domain": 0.35},
            "use_meta": winner["fp_cfg"]["use_meta"],
            "use_domain": winner["fp_cfg"]["use_domain"],
            "use_nb_weights": winner["fp_cfg"]["use_nb_weights"],
        },
        "uses_domain": bool(winner["fp_cfg"]["use_domain"]),
        "best_params": winner["params"],
        "best_cv_f1": winner["cv_f1_1"],
        "best_cv_f1_std": winner["cv_f1_1_std"],
        "best_cv_accuracy": winner["cv_accuracy"],
        "best_cv_accuracy_std": winner["cv_accuracy_std"],
        "best_cv_f1_macro": winner["cv_f1_macro"],
        "best_cv_f1_macro_std": winner["cv_f1_macro_std"],
        "val_best_f1": round(val_best_f1, 4),
        "best_threshold": float(best_th),
        "test_metrics": {
            "accuracy": winner_test_opt["test_accuracy"],
            "precision_1": winner_test_opt["test_precision_1"],
            "recall_1": winner_test_opt["test_recall_1"],
            "f1_1": winner_test_opt["test_f1_1"],
            "f1_macro": winner_test_opt["test_f1_macro"],
            "bootstrap_ci_95": ci_95,
            "by_domain": domain_df.to_dict(orient="records"),
            "default_threshold_0_5": winner_test_def,
            "domain_unknown_at_inference": winner_test_nodom,
        },
        "n_features": n_features,
        "vocab_size": word_vocab_size,
        "split_counts": {
            "train_dd": int(len(df_train)),
            "val_dd": int(len(df_val)),
            "test_dd": int(len(df_test)),
        },
        "cv_splits": cv_splits,
        "random_state": RANDOM_STATE,
    }

    if save_artifacts:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        FIG_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(best_pipe, BEST_PIPELINE_PATH)
        save_model_meta(meta, META_PATH)

        # Giữ đồng bộ các artifact legacy để tránh lệch trước khi notebook/app chuyển hẳn sang best_pipeline.joblib
        legacy_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            max_features=12000,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b|[!?]",
        )
        X_legacy_tr = legacy_vec.fit_transform(df_train["clean_tokens"])
        legacy_clf = train_model(X_legacy_tr, y_train, C=10.0)
        joblib.dump(legacy_vec, MODEL_DIR / "tfidf_vectorizer.joblib")
        joblib.dump(legacy_clf, MODEL_DIR / "logreg_model.joblib")

        ablation_df.to_csv(REPORT_DIR / "ablation_results.csv", index=False, encoding="utf-8-sig")

        # Lưu lỗi Out-of-Fold (5-fold CV) trên train_dd của mô hình cuối cùng để tự kiểm tra nhãn nhiễu
        oof_probs = cross_val_predict(
            clone(best_pipe), df_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
        )[:, 1]
        oof_preds = (oof_probs >= best_th).astype(int)
        oof_err_mask = oof_preds != y_train
        oof_err_df = df_train.loc[oof_err_mask, ["review", "label", "domain", "clean_text", "clean_tokens"]].copy()
        oof_err_df["y_pred"] = oof_preds[oof_err_mask]
        oof_err_df["p_complaint"] = np.round(oof_probs[oof_err_mask], 4)
        oof_err_df["error_type"] = np.where(
            oof_err_df["y_pred"] == 1,
            "FP (không phàn nàn -> đoán phàn nàn)",
            "FN (phàn nàn -> đoán không phàn nàn)",
        )
        oof_err_df.to_csv(REPORT_DIR / "train_oof_errors.csv", index=False, encoding="utf-8-sig")

        # Vẽ Learning Curve trên train_dd
        plot_learning_curve(
            clone(best_pipe),
            df_train,
            y_train,
            cv=cv,
            show_plot=False,
            save_path=FIG_DIR / "learning_curve.png",
        )

        # Biểu đồ so sánh các mô hình trên CV (± std) và Test (trước khi format cột thành chuỗi)
        plot_rows = comparison_df[comparison_df["group"].isin(["rerun_baseline", "classical_candidates", "winner_tuned_threshold"])].copy()
        plot_rows = plot_rows.drop_duplicates(subset=["experiment"]).sort_values("cv_f1_1", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        y_pos = np.arange(len(plot_rows))
        h = 0.36
        ax.barh(
            y_pos - h / 2,
            plot_rows["cv_f1_1"],
            xerr=plot_rows["cv_f1_1_std"].fillna(0.0),
            height=h,
            label="CV F1(1) ± std",
            color="#4C78A8",
            capsize=2,
        )
        ax.barh(y_pos + h / 2, plot_rows["test_f1_1"], height=h, label="Test F1(1)", color="#E45756")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(plot_rows["experiment"], fontsize=9)
        ax.set_xlim(0.82, 0.96)
        ax.set_xlabel("F1-score lớp 1 (Phàn nàn)")
        ax.set_title("So sánh hiệu năng các mô hình ML cổ điển (CV 5-fold ± std vs Test)")
        ax.grid(axis="x", alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIG_DIR / "model_comparison.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        # Định dạng mean ± std trực tiếp vào các cột CV trước khi xuất CSV
        export_df = comparison_df.copy()
        for col in ("cv_accuracy", "cv_f1_1", "cv_f1_macro"):
            std_col = f"{col}_std"
            if std_col in export_df.columns:
                export_df[col] = export_df.apply(
                    lambda r: f"{r[col]:.4f} ± {r[std_col]:.4f}"
                    if pd.notna(r[col]) and pd.notna(r[std_col])
                    else r[col],
                    axis=1,
                )
        export_df = export_df.drop(columns=[c for c in export_df.columns if c.endswith("_std")])
        export_df.to_csv(REPORT_DIR / "experiment_comparison.csv", index=False, encoding="utf-8-sig")

        # Lưu phân tích lỗi trên test_dd từ mô hình thắng cuộc
        test_probs = get_positive_scores(best_pipe, df_test)
        test_preds = (test_probs >= best_th).astype(int)
        err_mask = test_preds != y_test
        err_df = df_test.loc[err_mask, ["review", "label", "domain", "clean_text", "clean_tokens"]].copy()
        err_df["y_pred"] = test_preds[err_mask]
        err_df["p_complaint"] = np.round(test_probs[err_mask], 4)
        err_df["error_type"] = np.where(
            err_df["y_pred"] == 1,
            "FP (không phàn nàn -> đoán phàn nàn)",
            "FN (phàn nàn -> đoán không phàn nàn)",
        )
        err_df.to_csv(REPORT_DIR / "error_analysis.csv", index=False, encoding="utf-8-sig")

        # Vẽ & lưu biểu đồ báo cáo
        evaluate(
            best_pipe,
            df_test,
            y_test,
            split_name="test",
            threshold=best_th,
            show_plot=False,
            save_path=FIG_DIR / "confusion_matrix_test.png",
        )
        plot_top_features(
            best_pipe,
            top_n=15,
            show_plot=False,
            save_path=FIG_DIR / "top_features.png",
        )

        # Biểu đồ quét threshold trên val_dd
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot(th_df["threshold"], th_df["f1_1"], marker="o", label="F1 (phàn nàn)")
        ax.plot(th_df["threshold"], th_df["precision_1"], marker="s", linestyle="--", label="Precision (1)")
        ax.plot(th_df["threshold"], th_df["recall_1"], marker="^", linestyle=":", label="Recall (1)")
        ax.axvline(best_th, color="#E45756", linestyle="-.", label=f"Best th={best_th}")
        ax.set_title("Tối ưu ngưỡng quyết định trên Validation (val_dd)")
        ax.set_xlabel("Ngưỡng phân loại (threshold)")
        ax.set_ylabel("Điểm số")
        ax.grid(alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIG_DIR / "threshold_tuning_val.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    return {
        "meta": meta,
        "ablation_df": ablation_df,
        "comparison_df": comparison_df,
        "threshold_df": th_df,
    }


if __name__ == "__main__":
    t0 = time.time()
    out = run_experiments_cv(save_artifacts=True, cv_splits=5)
    print(f"\nHoàn tất toàn bộ thực nghiệm trong {time.time() - t0:.1f}s!")
    print("Winner:", out["meta"]["best_model_name"])
    print("CV F1(1):", out["meta"]["best_cv_f1"], "| Best Threshold:", out["meta"]["best_threshold"])
    print("Test Metrics:", out["meta"]["test_metrics"])
