"""Black-box acceptance & regression test suite for ViOCD sentiment/complaint pipeline."""
from __future__ import annotations

import ast
import json
import math
import sys
import warnings
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import joblib
import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

matplotlib.use("Agg")

from src import config  # noqa: E402
from src.evaluate import evaluate, plot_top_features  # noqa: E402
from src.features import (  # noqa: E402
    NBFeatureTransformer,
    TextMetaExtractor,
    build_feature_pipeline,
    build_tfidf,
)
from src.predict import load_threshold, predict, summarize  # noqa: E402
from src.preprocess import (  # noqa: E402
    deduplicate_splits,
    extract_text_signals,
    load_teencode,
    preprocess,
    segment,
)
from src.train import find_best_threshold, train_model, tune_pipeline_cv  # noqa: E402

PROJECT_ROOT = config.PROJECT_ROOT
BANNED_DL_PACKAGES = {
    "torch",
    "transformers",
    "tensorflow",
    "keras",
    "sentence_transformers",
    "sentence-transformers",
    "phobert",
    "bert",
}


def _make_sample_df() -> pd.DataFrame:
    rows = [
        ("Sản phẩm đẹp, đóng gói cẩn thận ❤️", "không tốt? không", "fashion", 0),
        ("Rất hài lòng, giao hàng nhanh lắm luôn 5 sao", "rất hài lòng giao hàng nhanh star_5", "fashion", 0),
        ("Dùng ổn, shop phục vụ tốt ạ", "dùng ổn cửa hàng phục vụ tốt", "cosmetic", 0),
        ("Tuyệt vời, sẽ ủng hộ thêm nữa nha", "tuyệt vời ủng hộ thêm", "app", 0),
        ("Mượt, xài ok lắm", "mượt xài tốt lắm", "mobile", 0),
        ("Hôm qua tôi dùng ổn, đáng tiền", "hôm qua tôi dùng ổn đáng tiền", "cosmetic", 0),
        ("Giao sai màu, shop ko rep 😡", "giao sai màu cửa hàng không trả lời emo_neg", "fashion", 1),
        ("Quá tệ, mua 5 đôi mà gởi có 2 đôi!!", "quá tệ mua 5 đôi mà gởi có 2 đôi !", "fashion", 1),
        ("Ứng dụng lỗi liên tục, không đăng nhập được?", "ứng dụng lỗi liên tục không đăng nhập được ?", "app", 1),
        ("Hàng giả, kém chất lượng, rất thất vọng 1 sao", "hàng giả kém chất lượng rất thất vọng star_1", "cosmetic", 1),
        ("Pin tụt nhanh, máy nóng kinh khủng", "pin tụt nhanh máy nóng kinh khủng", "mobile", 1),
        ("Đặt một đằng giao một nẻo, bực mình", "đặt một đằng giao một nẻo bực mình", "fashion", 1),
    ]
    records = []
    for raw, _, domain, label in rows:
        ct = preprocess(raw)
        toks = segment(ct)
        records.append({
            "review": raw,
            "clean_text": ct,
            "clean_tokens": toks,
            "domain": domain,
            "label": label,
        })
    return pd.DataFrame(records)


# ==============================================================================
# 1. No Deep Learning / Transformers Compliance
# ==============================================================================


def test_no_deep_learning_in_requirements_and_code():
    req_path = PROJECT_ROOT / "requirements.txt"
    req_lines = [
        ln.strip().lower()
        for ln in req_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    for line in req_lines:
        pkg = line.split("==")[0].split(">=")[0].split("<=")[0].split("~=")[0].split("[")[0].strip()
        assert pkg not in BANNED_DL_PACKAGES, f"Banned DL dependency in requirements.txt: {line}"

    py_files = list((PROJECT_ROOT / "src").glob("*.py")) + list((PROJECT_ROOT / "app").glob("*.py"))
    assert py_files, "Expected Python files in src/ and app/"

    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0].lower()
                    assert root not in BANNED_DL_PACKAGES, f"Banned import '{alias.name}' in {py_path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0].lower()
                assert root not in BANNED_DL_PACKAGES, f"Banned from-import '{node.module}' in {py_path}"


# ==============================================================================
# 2. Config & Preprocessing Contract
# ==============================================================================


def test_config_contracts():
    assert config.RANDOM_STATE == 42
    assert config.LABEL_NAMES == {0: "không phàn nàn", 1: "phàn nàn"}
    assert config.BEST_PIPELINE_PATH == config.MODEL_DIR / "best_pipeline.joblib"
    assert config.META_PATH == config.MODEL_DIR / "model_meta.json"


def test_teencode_does_not_corrupt_qua():
    teencode = load_teencode()
    assert teencode.get("qua") != "quá"


@pytest.mark.parametrize(
    "raw_text",
    [
        "hôm qua tôi dùng ổn",
        "thông qua shop",
        "dùng qua rồi",
    ],
)
def test_preprocess_preserves_qua(raw_text: str):
    cleaned = preprocess(raw_text)
    words = cleaned.split()
    assert "qua" in words
    assert "quá" not in words


@pytest.mark.parametrize(
    "raw_text, expected",
    [
        ("slither.io", "slither.io"),
        ("mở slither.io.", "mở slither.io ."),
        ("phiên bản 1.2", "phiên bản 1.2"),
    ],
)
def test_preprocess_preserves_internal_periods(raw_text: str, expected: str):
    assert preprocess(raw_text) == expected


@pytest.mark.parametrize(
    "raw_text, expected_token, forbidden_suffix",
    [
        ("nhĩ ❤️", "emo_pos", "nhĩ_emo_pos"),
        ("rất tệ 😡", "emo_neg", "tệ_emo_neg"),
        ("ủng hộ 5 sao", "star_5", "hộ_star_5"),
    ],
)
def test_segment_protects_special_tokens(raw_text: str, expected_token: str, forbidden_suffix: str):
    tokens = segment(preprocess(raw_text)).split()
    assert expected_token in tokens
    assert forbidden_suffix not in tokens


def test_segment_preserves_negation_and_contrast_ma():
    tokens = segment(preprocess("mua 5 đôi mà không đẹp, chưa giao, chẳng ưng nhưng vẫn dùng")).split()
    for cue in ("không", "chưa", "chẳng", "mà", "nhưng"):
        assert cue in tokens


def test_preprocess_handles_nulls_and_elongation():
    assert preprocess(None) == ""
    assert preprocess(float("nan")) == ""
    assert preprocess("") == ""
    cleaned = preprocess("tệeeeee quáaaa")
    assert "tệ" in cleaned
    assert "eeee" not in cleaned
    assert "aaaa" not in cleaned


def test_extract_text_signals_contract_and_provenance():
    sig_null = extract_text_signals(None)
    sig_nan = extract_text_signals(float("nan"))
    sig_empty = extract_text_signals("")
    expected_keys = {
        "char_len",
        "word_count",
        "qmark_count",
        "exclam_count",
        "has_elongated",
        "star_1_2",
        "star_4_5",
        "emo_pos_count",
        "emo_neg_count",
        "negation_count",
        "contrast_count",
    }
    for sig in (sig_null, sig_nan, sig_empty):
        assert expected_keys.issubset(sig.keys())
        assert all(v == 0 for v in sig.values())

    # Raw elongation detected even when pre-collapsed clean_text is passed separately
    sig = extract_text_signals(
        raw_text="tệeeeee quá!! sao vậy??",
        clean_text="tệ quá ! sao vậy ? star_1 emo_neg",
        clean_tokens="tệ quá ! sao vậy ? star_1 emo_neg không nhưng mà",
    )
    assert sig["has_elongated"] == 1
    assert sig["exclam_count"] == 2
    assert sig["qmark_count"] == 2
    assert sig["star_1_2"] >= 1
    assert sig["emo_neg_count"] >= 1
    assert sig["negation_count"] >= 1
    assert sig["contrast_count"] >= 2


def test_deduplicate_splits_anti_leakage_and_counts():
    df_train = pd.DataFrame({
        "clean_tokens": ["a", "a", "conflict", "conflict", "overlap_val", "overlap_test", "", "   ", "unique_tr"],
        "label": [0, 0, 0, 1, 0, 1, 0, 1, 1],
    })
    df_val = pd.DataFrame({
        "clean_tokens": ["overlap_val", "overlap_test", "unique_val"],
        "label": [0, 1, 0],
    })
    df_test = pd.DataFrame({
        "clean_tokens": ["overlap_test", "unique_test_1", "unique_test_2"],
        "label": [1, 0, 1],
    })

    tr1, val1, te1 = deduplicate_splits(df_train.copy(), df_val.copy(), df_test.copy())
    assert len(te1) == len(df_test)
    assert set(tr1["clean_tokens"]) == {"a", "unique_tr"}
    assert set(val1["clean_tokens"]) == {"overlap_val", "unique_val"}
    assert not (set(tr1["clean_tokens"]) & set(val1["clean_tokens"]))
    assert not (set(tr1["clean_tokens"]) & set(te1["clean_tokens"]))
    assert not (set(val1["clean_tokens"]) & set(te1["clean_tokens"]))

    # Adversarial label mutation on df_test must NOT affect train_dd or val_dd
    df_test_mutated = df_test.copy()
    df_test_mutated["label"] = 1 - df_test_mutated["label"]
    tr2, val2, _ = deduplicate_splits(df_train.copy(), df_val.copy(), df_test_mutated)
    pd.testing.assert_frame_equal(tr1.reset_index(drop=True), tr2.reset_index(drop=True))
    pd.testing.assert_frame_equal(val1.reset_index(drop=True), val2.reset_index(drop=True))


# ==============================================================================
# 3. Features Contract
# ==============================================================================


def test_build_tfidf_backward_compatible_with_nulls():
    vec, X = build_tfidf(["sản phẩm tốt", None, float("nan"), "", "giao hàng chậm"], min_df=1)
    assert X.shape[0] == 5
    assert len(vec.get_feature_names_out()) == X.shape[1]


def test_nb_feature_transformer_guards_and_cv():
    # Include an all-zero column (col 2) and constant column to verify zero-division guards
    X = np.array([
        [0.8, 0.0, 0.0, 0.2],
        [0.6, 0.0, 0.0, 0.2],
        [0.0, 0.9, 0.0, 0.2],
        [0.0, 0.7, 0.0, 0.2],
        [0.5, 0.1, 0.0, 0.2],
        [0.1, 0.6, 0.0, 0.2],
    ])
    y = np.array([0, 0, 1, 1, 0, 1])

    from scipy import sparse

    X_sp = sparse.csr_matrix(X)
    nb = NBFeatureTransformer(alpha=1.0)
    X_out = nb.fit_transform(X_sp, y)
    assert X_out.shape == X_sp.shape
    arr = X_out.toarray() if sparse.issparse(X_out) else np.asarray(X_out)
    assert np.all(np.isfinite(arr))
    names = nb.get_feature_names_out(["w1", "w2", "w3", "w4"])
    assert list(names) == ["w1", "w2", "w3", "w4"]

    pipe = Pipeline([
        ("nb", NBFeatureTransformer(alpha=1.0)),
        ("clf", LogisticRegression(solver="lbfgs", max_iter=500, random_state=42)),
    ])
    scores = cross_val_score(pipe, X_sp, y, cv=2, scoring="f1")
    assert len(scores) == 2 and np.all(np.isfinite(scores))


def test_text_meta_extractor_handles_nulls_and_names():
    df = pd.DataFrame({
        "review": ["Đẹp quá!!", None, float("nan"), ""],
        "clean_text": ["đẹp quá !", None, "", "tệ"],
        "clean_tokens": ["đẹp quá !", float("nan"), None, "tệ"],
    })
    ext = TextMetaExtractor()
    mat = ext.fit_transform(df)
    assert mat.shape[0] == 4
    arr = mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat)
    assert np.all(np.isfinite(arr))
    names = ext.get_feature_names_out()
    assert len(names) == mat.shape[1]


def test_build_feature_pipeline_handles_unknown_and_missing_domain():
    df = _make_sample_df()
    fp = build_feature_pipeline()
    X_tr = fp.fit_transform(df, df["label"])
    assert X_tr.shape[0] == len(df)
    names = fp.get_feature_names_out()
    assert len(names) == X_tr.shape[1]

    df_infer = pd.DataFrame({
        "review": ["Hàng đẹp", "Lỗi nặng", None],
        "clean_text": ["hàng đẹp", "lỗi nặng", ""],
        "clean_tokens": ["hàng đẹp", "lỗi nặng", float("nan")],
        "domain": [None, "unknown", "unseen_category"],
    })
    X_inf = fp.transform(df_infer)
    assert X_inf.shape == (3, X_tr.shape[1])
    arr = X_inf.toarray() if hasattr(X_inf, "toarray") else np.asarray(X_inf)
    assert np.all(np.isfinite(arr))


# ==============================================================================
# 4. Train, Evaluate, Predict Contracts
# ==============================================================================


def test_train_model_no_future_warning():
    vec, X = build_tfidf(["tốt đẹp", "hài lòng", "xấu tệ", "lỗi hỏng"], min_df=1)
    y = np.array([0, 0, 1, 1])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        clf = train_model(X, y, C=1.0)
    future_msgs = [str(w.message) for w in caught if issubclass(w.category, FutureWarning)]
    assert not future_msgs, f"Unexpected FutureWarning in train_model: {future_msgs}"
    assert clf.predict(X).shape == (4,)


def test_tune_pipeline_cv_1d_backward_compatible():
    df = _make_sample_df()
    # Repeat samples so RandomizedSearchCV candidates with min_df=3 retain terms in every fold
    texts = df["clean_tokens"].tolist() * 4
    labels = df["label"].tolist() * 4
    best_est, cv_df, info = tune_pipeline_cv(texts, labels, n_iter=2, cv_splits=2)
    assert hasattr(best_est, "predict")
    assert not cv_df.empty
    assert "best_cv_f1" in info


@pytest.mark.parametrize(
    "estimator_factory",
    [
        lambda: LogisticRegression(solver="lbfgs", max_iter=500, random_state=42),
        lambda: LinearSVC(C=1.0, random_state=42),
    ],
)
def test_find_best_threshold_and_evaluate_both_proba_and_decision_function(estimator_factory):
    df = _make_sample_df()
    vec, X = build_tfidf(df["clean_tokens"], min_df=1)
    y = df["label"].to_numpy()
    clf = estimator_factory().fit(X, y)

    best_th, th_df = find_best_threshold(clf, X, y)
    assert isinstance(best_th, float)
    assert not th_df.empty

    metrics = evaluate(clf, X, y, split_name="unit", threshold=best_th, show_plot=False, save_path=None)
    for k in ("split", "threshold", "accuracy", "precision", "recall", "f1", "f1_macro", "confusion_matrix"):
        assert k in metrics
    assert 0.0 <= metrics["f1"] <= 1.0


def test_plot_top_features_supports_pipeline_and_legacy():
    df = _make_sample_df()

    # 1) Legacy (model, vectorizer)
    vec, X = build_tfidf(df["clean_tokens"], min_df=1)
    lr = train_model(X, df["label"], C=1.0)
    pos, neg = plot_top_features(lr, vec, top_n=5, show_plot=False)
    assert len(pos) > 0 and len(neg) > 0

    # 2) Pipeline with Feature pipeline + LogisticRegression (vectorizer=None)
    pipe_lr = Pipeline([
        ("features", build_feature_pipeline()),
        ("clf", LogisticRegression(solver="lbfgs", max_iter=500, random_state=42)),
    ]).fit(df, df["label"])
    pos2, neg2 = plot_top_features(pipe_lr, top_n=5, show_plot=False)
    assert len(pos2) > 0 and len(neg2) > 0

    # 3) Pipeline with CalibratedClassifierCV(LinearSVC)
    pipe_cal = Pipeline([
        ("features", build_feature_pipeline()),
        ("clf", CalibratedClassifierCV(LinearSVC(C=1.0, random_state=42), cv=2)),
    ]).fit(df, df["label"])
    pos3, neg3 = plot_top_features(pipe_cal, top_n=5, show_plot=False)
    assert len(pos3) > 0 and len(neg3) > 0

    # 4) Pipeline with ComplementNB / VotingClassifier
    pipe_nb = Pipeline([
        ("features", build_feature_pipeline()),
        ("clf", ComplementNB()),
    ]).fit(df, df["label"])
    pos4, neg4 = plot_top_features(pipe_nb, top_n=5, show_plot=False)
    assert len(pos4) > 0 and len(neg4) > 0

    pipe_vote = Pipeline([
        ("features", build_feature_pipeline()),
        (
            "clf",
            VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(solver="lbfgs", max_iter=500, random_state=42)),
                    ("nb", MultinomialNB()),
                ],
                voting="soft",
            ),
        ),
    ]).fit(df, df["label"])
    pos5, neg5 = plot_top_features(pipe_vote, top_n=5, show_plot=False)
    assert len(pos5) > 0 and len(neg5) > 0


def test_predict_edge_cases_and_schema():
    df = _make_sample_df()
    pipe = Pipeline([
        ("features", build_feature_pipeline()),
        ("clf", LogisticRegression(solver="lbfgs", max_iter=500, random_state=42)),
    ]).fit(df, df["label"])

    # Empty list -> []
    assert predict([], pipe) == []

    # Legacy empty list -> []
    vec, X = build_tfidf(df["clean_tokens"], min_df=1)
    lr = train_model(X, df["label"], C=1.0)
    assert predict([], lr, vec) == []

    # Single string
    single = predict("Giao sai màu, shop ko rep 😡", pipe, threshold=0.5)
    assert len(single) == 1
    expected_keys = {"text", "label", "label_name", "p_complaint", "p_no_complaint", "threshold"}
    assert set(single[0].keys()) == expected_keys
    assert single[0]["label"] in (0, 1)
    assert 0.0 <= single[0]["p_complaint"] <= 1.0
    assert math.isclose(single[0]["p_complaint"] + single[0]["p_no_complaint"], 1.0, abs_tol=1e-3)

    # Batch with None/NaN and domain variations
    batch = ["Sản phẩm tốt", None, float("nan")]
    for dom in (None, "app", "Không chọn", ["app", "fashion", "unknown"]):
        res = predict(batch, pipe, threshold=0.5, domains=dom)
        assert len(res) == 3
        for item in res:
            assert set(item.keys()) == expected_keys

    # Mismatched domain list length -> ValueError
    with pytest.raises(ValueError):
        predict(["a", "b"], pipe, domains=["app"])

    # decision_function-only model works in predict()
    svc = LinearSVC(C=1.0, random_state=42).fit(X, df["label"])
    svc_res = predict(["hàng lỗi quá"], svc, vec, threshold=0.5)
    assert len(svc_res) == 1
    assert set(svc_res[0].keys()) == expected_keys

    s = summarize(svc_res)
    assert s["n"] == 1 and s["complaint"] + s["no_complaint"] == 1


# ==============================================================================
# 5. Saved Datasets, Artifacts & Benchmark Gates
# ==============================================================================


def test_processed_splits_integrity():
    tr = pd.read_csv(config.DATA_PROCESSED_DIR / "train_dd.csv")
    va = pd.read_csv(config.DATA_PROCESSED_DIR / "val_dd.csv")
    te = pd.read_csv(config.DATA_PROCESSED_DIR / "test_dd.csv")

    assert len(te) == 549
    for df_split in (tr, va, te):
        for col in ("review", "label", "domain", "clean_text", "clean_tokens"):
            assert col in df_split.columns
        assert df_split["label"].isna().sum() == 0

    tr_keys = set(tr["clean_tokens"].fillna(""))
    va_keys = set(va["clean_tokens"].fillna(""))
    te_keys = set(te["clean_tokens"].fillna(""))
    assert not (tr_keys & va_keys)
    assert not (tr_keys & te_keys)
    assert not (va_keys & te_keys)


def test_saved_artifacts_and_benchmark_gates():
    assert config.BEST_PIPELINE_PATH.exists(), "Missing models/best_pipeline.joblib"
    assert config.META_PATH.exists(), "Missing models/model_meta.json"

    pipe = joblib.load(config.BEST_PIPELINE_PATH)
    meta = json.loads(config.META_PATH.read_text(encoding="utf-8"))

    required_meta_keys = {
        "best_model_name",
        "best_cv_f1",
        "best_threshold",
        "test_metrics",
        "split_counts",
    }
    assert required_meta_keys.issubset(meta.keys())
    split_counts = meta["split_counts"]
    test_count = split_counts.get("test_dd", split_counts.get("test"))
    assert test_count == 549
    assert meta["best_cv_f1"] > 0.9108
    test_metrics = meta["test_metrics"]
    test_f1 = test_metrics.get("f1_1", test_metrics.get("f1"))
    assert test_f1 is not None and test_f1 > 0.9191

    th = load_threshold()
    assert math.isclose(th, float(meta["best_threshold"]), rel_tol=1e-6)

    preds_unknown = predict(
        ["Sản phẩm đẹp, đóng gói cẩn thận ❤️", "Giao sai màu, shop ko rep 😡"],
        pipe,
        domains="unknown",
    )
    assert len(preds_unknown) == 2
    assert preds_unknown[0]["label"] == 0
    assert preds_unknown[1]["label"] == 1

    preds_domain = predict(["Ứng dụng lỗi liên tục"], pipe, domains="app")
    assert preds_domain[0]["label"] == 1

    exp_path = config.REPORT_DIR / "experiment_comparison.csv"
    assert exp_path.exists(), "Missing reports/experiment_comparison.csv"
    exp_df = pd.read_csv(exp_path)
    assert not exp_df.empty
    cand_rows = exp_df[exp_df["group"] == "classical_candidates"]
    assert cand_rows["cv_f1_1"].astype(str).str.contains("±").all()
    assert (config.REPORT_DIR / "train_oof_errors.csv").exists()
    assert (config.FIG_DIR / "learning_curve.png").exists()
    assert "best_cv_f1_std" in meta
    assert "bootstrap_ci_95" in meta["test_metrics"]
    assert "by_domain" in meta["test_metrics"]
