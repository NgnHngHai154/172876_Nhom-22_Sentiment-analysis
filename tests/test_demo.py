"""Black-box acceptance tests for app/demo_gradio.py and notebooks/01..05."""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path

import gradio as gr
import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import config  # noqa: E402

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

EXPECTED_NOTEBOOKS = [
    "01_eda_preprocess.ipynb",
    "02_tfidf.ipynb",
    "03_model_tuning.ipynb",
    "04_evaluation_error.ipynb",
    "05_demo.ipynb",
]


def _check_ast_no_banned_imports(source: str, origin: str) -> None:
    cleaned_lines = []
    for ln in source.splitlines():
        stripped = ln.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            continue
        cleaned_lines.append(ln)
    tree = ast.parse("\n".join(cleaned_lines), filename=origin)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].lower()
                assert root not in BANNED_DL_PACKAGES, f"Banned import '{alias.name}' in {origin}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0].lower()
            assert root not in BANNED_DL_PACKAGES, f"Banned from-import '{node.module}' in {origin}"


# ==============================================================================
# 1. No Deep Learning & Notebook Hygiene Compliance
# ==============================================================================


def test_demo_and_notebooks_no_dl_and_no_pip_magics():
    demo_path = _REPO_ROOT / "app" / "demo_gradio.py"
    assert demo_path.exists()
    _check_ast_no_banned_imports(demo_path.read_text(encoding="utf-8"), str(demo_path))

    nb_dir = _REPO_ROOT / "notebooks"
    for nb_name in EXPECTED_NOTEBOOKS:
        nb_path = nb_dir / nb_name
        assert nb_path.exists(), f"Missing notebook: {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            assert not re.search(r"^\s*[%!]pip\s+install\b", src, flags=re.MULTILINE), (
                f"Found %pip/!pip install in {nb_name} cell {idx}"
            )
            _check_ast_no_banned_imports(src, f"{nb_name}#cell-{idx}")

            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", (
                    f"Saved error output in {nb_name} cell {idx}: {out.get('ename')}: {out.get('evalue')}"
                )
                text_chunks = out.get("text", [])
                if isinstance(text_chunks, list):
                    out_text = "".join(text_chunks)
                else:
                    out_text = str(text_chunks)
                assert "'C' was deprecated in version 1.10" not in out_text, (
                    f"Found LogisticRegression FutureWarning in {nb_name} cell {idx}"
                )


# ==============================================================================
# 2. Gradio Handler Contracts
# ==============================================================================


def test_demo_imports_and_history_cols():
    import app.demo_gradio as dg

    assert isinstance(dg.demo, gr.Blocks)
    assert dg.HISTORY_COLS == [
        "Ngày giờ",
        "Bình luận",
        "Nhãn",
        "Dự đoán",
        "P(phàn nàn)",
        "P(không phàn nàn)",
    ]


@pytest.mark.parametrize(
    "call_args",
    [
        ("Sản phẩm đẹp, đóng gói cẩn thận ❤️\nGiao sai màu, shop ko rep 😡\nHàng bt, dùng tạm đc",),
        ("Sản phẩm đẹp, đóng gói cẩn thận ❤️\nGiao sai màu, shop ko rep 😡\nHàng bt, dùng tạm đc", "Không chọn"),
        ("Sản phẩm đẹp, đóng gói cẩn thận ❤️\nGiao sai màu, shop ko rep 😡\nHàng bt, dùng tạm đc", "app"),
    ],
)
def test_analyze_comments_single_and_two_arg_compatibility(call_args):
    import app.demo_gradio as dg

    table, summary, raw_state, status = dg.analyze_comments(*call_args)
    assert len(table) == 3
    assert len(raw_state) == 3
    assert summary["n"] == 3
    assert summary["complaint"] + summary["no_complaint"] == 3
    assert isinstance(status, str) and status.strip() != ""

    for row in table:
        text, label_name, p_comp, p_no = row
        assert isinstance(text, str) and text != ""
        assert label_name in ("phàn nàn", "không phàn nàn")
        assert 0.0 <= p_comp <= 1.0
        assert 0.0 <= p_no <= 1.0
        assert math.isclose(p_comp + p_no, 1.0, abs_tol=1e-3)

    assert table[0][1] == "không phàn nàn"
    assert table[1][1] == "phàn nàn"


@pytest.mark.parametrize("empty_input", ["", "   \n  \t  ", None])
def test_analyze_comments_empty_input(empty_input):
    import app.demo_gradio as dg

    res = dg.analyze_comments(empty_input)
    assert res == ([], {}, [], "Vui lòng nhập ít nhất 1 bình luận.")


def test_history_save_refresh_clear_isolated(monkeypatch, tmp_path):
    import app.demo_gradio as dg

    temp_hist = tmp_path / "prediction_history.csv"
    monkeypatch.setattr(dg, "HISTORY_PATH", temp_hist)

    # Empty state before saving
    msg_empty, view_empty, stats_empty = dg.save_to_history([])
    assert "Chưa có kết quả" in msg_empty
    assert view_empty.empty
    assert list(view_empty.columns) == dg.HISTORY_COLS
    assert stats_empty["n"] == 0

    # Analyze and save 2 comments
    _, _, raw_state, _ = dg.analyze_comments(
        "Sản phẩm đẹp, đóng gói cẩn thận ❤️\nGiao sai màu, shop ko rep 😡"
    )
    msg_saved, view_saved, stats_saved = dg.save_to_history(raw_state)
    assert temp_hist.exists()
    assert "Đã lưu 2 bình luận" in msg_saved
    assert len(view_saved) == 2
    assert list(view_saved.columns) == dg.HISTORY_COLS
    assert stats_saved == {"n": 2, "complaint": 1, "no_complaint": 1, "complaint_ratio": 0.5}

    # Refresh reads from temp CSV
    view_refreshed, stats_refreshed = dg.refresh_history()
    assert len(view_refreshed) == 2
    assert stats_refreshed == stats_saved
    saved_df = pd.read_csv(temp_hist)
    assert list(saved_df.columns) == dg.HISTORY_COLS

    # Clear removes temp CSV
    msg_cleared, view_cleared, stats_cleared = dg.clear_history()
    assert not temp_hist.exists()
    assert "Đã xóa" in msg_cleared
    assert view_cleared.empty
    assert stats_cleared["n"] == 0


# ==============================================================================
# 3. Non-Blocking Gradio UI Wiring & Launch Smoke Check
# ==============================================================================


def test_demo_header_and_nonblocking_launch(monkeypatch):
    import app.demo_gradio as dg

    meta = json.loads(config.META_PATH.read_text(encoding="utf-8"))
    expected_th = str(meta["best_threshold"])
    expected_model = str(meta["best_model_name"])

    markdown_texts = [
        getattr(comp, "value", "")
        for comp in dg.demo.blocks.values()
        if isinstance(comp, gr.Markdown)
    ]
    joined_md = "\n".join(str(t) for t in markdown_texts)
    assert expected_th in joined_md, f"Threshold {expected_th} missing from demo Markdown"
    assert expected_model in joined_md, f"Model name {expected_model} missing from demo Markdown"

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")

    try:
        dg.demo.launch(prevent_thread_lock=True)
    finally:
        dg.demo.close()
