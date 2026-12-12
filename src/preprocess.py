"""Tiền xử lý văn bản, tách từ tiếng Việt và khử trùng chống rò rỉ dữ liệu."""
import json
import re
import unicodedata
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Ẩn VisibleDeprecationWarning từ pickle bên trong pyvi dưới NumPy >= 2.4
_VDW = getattr(getattr(np, "exceptions", np), "VisibleDeprecationWarning", DeprecationWarning)
with warnings.catch_warnings():
    warnings.simplefilter("ignore", _VDW)
    from pyvi import ViTokenizer

from src.config import DATA_PROCESSED_DIR, RESOURCES_DIR

# ==================== BẢNG TRA CỨU & REGEX BIÊN DỊCH SẴN ====================

_FALLBACK_TEENCODE = {
    "ko": "không", "k": "không", "hok": "không", "hk": "không", "khong": "không",
    "dc": "được", "đc": "được", "dk": "được",
    "sp": "sản phẩm", "sz": "size", "siz": "size", "fl": "follow",
    "nic": "nick", "vs": "với", "bt": "bình thường", "ntn": "như thế nào",
}


def load_teencode() -> dict:
    """Nạp từ điển teencode từ resources/teencode.json và gộp fallback."""
    merged = dict(_FALLBACK_TEENCODE)
    teencode_path = RESOURCES_DIR / "teencode.json"
    if teencode_path.exists():
        with teencode_path.open("r", encoding="utf-8") as f:
            merged.update(json.load(f))
    return merged


TEENCODE = load_teencode()

# Biên dịch sẵn regex emoji và xóa ký tự biến thể ẩn (\ufe0f, \u200d) để không sót emoji như "❤️"
EMOJI_POS = re.compile("[" + re.escape("😍😘😻😊😁😂😄🥰😆😉👍👏❤💕💖💗💓💋🌹🥳🤩😀☺♥") + "]")
EMOJI_NEG = re.compile("[" + re.escape("😡😠😢😭😞😔😩😫😤👎💔😒😖😣🤬") + "]")
EMOJI_FORMAT = re.compile(r"[\ufe0f\u200d]")
ANY_EMOJI = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\u2B50]")

EMOTICON_POS = re.compile(r"(?<!\d)(?:[:=;]-?(?:\)+|3+|d|p)(?!\w)|<3+)")
EMOTICON_NEG = re.compile(r"(?:[:=;]-?\(+|\(\(+)")

URL_RE = re.compile(r"https?://\S+|www\.\S+")
FOOTER_RE = re.compile(r"(\.\.\.|…)?\s*bài đánh giá đầy đủ")
STAR_RE = re.compile(r"\b([1-5])\s*(?:star|sao|☆|⭐)")
STAR_WORD_RE = re.compile(r"\bstar\b")
CJK_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+")
LETTER_REPEAT_RE = re.compile(r"([^\W\d_])\1{2,}")
ACCENTED_REPEAT_RE = re.compile(
    r"([àáảãạ])a+|"
    r"([ằắẳẵặ])[aă]+|"
    r"([ầấẩẫậ])[aâ]+|"
    r"([èéẻẽẹ])e+|"
    r"([ềếểễệ])[eê]+|"
    r"([ìíỉĩị])i+|"
    r"([òóỏõọ])o+|"
    r"([ồốổỗộ])[oô]+|"
    r"([ờớởỡợ])o{2,}|"
    r"([ùúủũụ])u+|"
    r"([ừứửữự])u{2,}|"
    r"([ỳýỷỹỵ])y+"
)
PUNCT_REPEAT_RE = re.compile(r"([!?.,])\1+")
PUNCT_SPACE_RE = re.compile(r"([,;:!?()])")
DOT_SPACE_RE = re.compile(r"(?<!\d)\.|\.(?!\d)")

SPECIAL_TOKENS = {
    "star_1", "star_2", "star_3", "star_4", "star_5",
    "emo_pos", "emo_neg", "emo_other",
}
SPECIAL_TOKEN_SPLIT_RE = re.compile(r"(star_[1-5]|emo_(?:pos|neg|other))")

NEGATION = {"không", "chưa", "chẳng", "chả", "đéo", "ko", "k", "hok", "hk", "khong"}
NON_NEG_COMPOUNDS = {"không_gian", "chẳng_hạn", "không_những"}
CONTRAST_WORDS = {"nhưng", "tuy_nhiên", "nhưng_mà", "thế_nhưng", "mà", "mà_lại", "thế_mà", "song"}
# Giữ lại "mà" vì trong đánh giá TMĐT tiếng Việt "mà" thường là liên từ tương phản ("mua 5 mà gửi 2")
STOPWORDS = {"và", "là", "thì", "của", "ạ", "nhé", "nha", "nhỉ", "à", "ơi", "ấy", "đó"}
PUNCT = {",", ".", ";", ":", "(", ")"}
KEEP_PUNCT = {"!", "?"}


def _coerce_text(value) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value)


def _collapse_accented_repeat(match: re.Match) -> str:
    for g in match.groups():
        if g is not None:
            return g
    return match.group(0)


def _split_special_tokens(tokens: List[str]) -> List[str]:
    """Tách các token đặc biệt nếu ViTokenizer ghép dính vào từ lân cận (vd: nhĩ_emo_pos)."""
    out: List[str] = []
    for tok in tokens:
        if tok in SPECIAL_TOKENS:
            out.append(tok)
        elif "_" in tok and SPECIAL_TOKEN_SPLIT_RE.search(tok):
            for part in SPECIAL_TOKEN_SPLIT_RE.split(tok):
                clean_part = part.strip("_")
                if clean_part:
                    out.append(clean_part)
        else:
            out.append(tok)
    return out


def preprocess(text: str) -> str:
    """Làm sạch văn bản thô nhưng giữ lại số sao, emoticon và emoji cảm xúc."""
    raw = _coerce_text(text)
    if not raw:
        return ""
    s = unicodedata.normalize("NFC", raw).lower()
    s = URL_RE.sub(" ", s)
    s = FOOTER_RE.sub(" ", s)
    s = STAR_RE.sub(r" star_\1 ", s)
    s = STAR_WORD_RE.sub(" ", s)
    s = EMOTICON_POS.sub(" emo_pos ", s)
    s = EMOTICON_NEG.sub(" emo_neg ", s)
    s = EMOJI_FORMAT.sub("", s)
    s = EMOJI_POS.sub(" emo_pos ", s)
    s = EMOJI_NEG.sub(" emo_neg ", s)
    s = ANY_EMOJI.sub(" emo_other ", s)
    s = CJK_RE.sub(" ", s)
    s = ACCENTED_REPEAT_RE.sub(_collapse_accented_repeat, s)
    s = LETTER_REPEAT_RE.sub(r"\1", s)
    s = PUNCT_REPEAT_RE.sub(r"\1", s)
    s = PUNCT_SPACE_RE.sub(r" \1 ", s)
    s = DOT_SPACE_RE.sub(" . ", s)
    return " ".join(TEENCODE.get(w, w) for w in s.split())


def segment(clean_text: str, remove_stopwords: bool = True, mark_negation: bool = False) -> str:
    """Tách từ ghép tiếng Việt bằng pyvi, bảo toàn token đặc biệt, từ phủ định và dấu !/?."""
    txt = _coerce_text(clean_text).strip()
    if not txt:
        return ""
    tokens = ViTokenizer.tokenize(txt).split()
    tokens = _split_special_tokens(tokens)
    tokens = [t for t in tokens if t not in PUNCT]
    if remove_stopwords:
        tokens = [t for t in tokens if t in NEGATION or t not in STOPWORDS]
    if mark_negation:
        out, i = [], 0
        while i < len(tokens):
            if tokens[i] in NEGATION and i + 1 < len(tokens) and tokens[i + 1] not in KEEP_PUNCT:
                out.append(tokens[i] + "_" + tokens[i + 1])
                i += 2
            else:
                out.append(tokens[i])
                i += 1
        tokens = out
    return " ".join(tokens)


def extract_text_signals(
    raw_text: str,
    clean_text: Optional[str] = None,
    clean_tokens: Optional[str] = None,
) -> Dict[str, int]:
    """Trích xuất tín hiệu ngôn ngữ học nhẹ từ văn bản thô, clean_text và clean_tokens."""
    raw = _coerce_text(raw_text)
    raw_low = unicodedata.normalize("NFC", raw).lower() if raw else ""

    has_elongated = int(
        bool(LETTER_REPEAT_RE.search(raw_low) or ACCENTED_REPEAT_RE.search(raw_low))
    )

    clean = preprocess(raw) if clean_text is None else _coerce_text(clean_text)
    clean_parts = clean.split()

    tokens_str = clean if clean_tokens is None else _coerce_text(clean_tokens)
    toks = tokens_str.split()

    negation_count = sum(
        1
        for t in toks
        if t in NEGATION or (t.split("_")[0] in NEGATION and t not in NON_NEG_COMPOUNDS)
    )
    contrast_count = sum(1 for t in toks if t in CONTRAST_WORDS)

    return {
        "char_len": len(raw),
        "word_count": len(raw.split()),
        "qmark_count": raw.count("?"),
        "exclam_count": raw.count("!"),
        "has_elongated": has_elongated,
        "star_1_2": sum(1 for t in clean_parts if t in {"star_1", "star_2"}),
        "star_4_5": sum(1 for t in clean_parts if t in {"star_4", "star_5"}),
        "emo_pos_count": sum(1 for t in clean_parts if t == "emo_pos"),
        "emo_neg_count": sum(1 for t in clean_parts if t == "emo_neg"),
        "negation_count": negation_count,
        "contrast_count": contrast_count,
    }


def deduplicate_splits(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    key: str = "clean_tokens",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loại câu rỗng ở train và khử trùng chéo/mâu thuẫn nhãn không chạm nhãn test."""
    df_train_work = df_train.copy()
    df_val_work = df_val.copy()
    df_test_work = df_test.copy()

    for df_part in (df_train_work, df_val_work, df_test_work):
        df_part[key] = df_part[key].fillna("")

    df_train_clean = df_train_work[df_train_work[key].str.strip() != ""].copy()

    # Chỉ tìm câu mâu thuẫn nhãn trong tập train để tuyệt đối không chạm nhãn val/test
    n_lab = df_train_clean.groupby(key)["label"].nunique()
    conflict_keys = set(n_lab[n_lab > 1].index)

    test_keys = set(df_test_work[key])
    val_keys = set(df_val_work[key])

    df_test_dd = df_test_work.copy()
    df_val_dd = df_val_work[~df_val_work[key].isin(test_keys)].copy()
    df_train_dd = df_train_clean[~df_train_clean[key].isin(val_keys | test_keys | conflict_keys)]
    df_train_dd = df_train_dd.drop_duplicates(subset=key, keep="first").copy()

    assert not (set(df_train_dd[key]) & set(df_val_dd[key]))
    assert not (set(df_train_dd[key]) & set(df_test_dd[key]))
    assert not (set(df_val_dd[key]) & set(df_test_dd[key]))
    return df_train_dd, df_val_dd, df_test_dd


def prepare_viocd_splits(
    save: bool = True,
    raw_dataset=None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Nạp tarudesu/ViOCD, tiền xử lý, tách từ, khử trùng và lưu data/processed/*.csv."""
    if raw_dataset is None:
        from datasets import load_dataset
        raw_dataset = load_dataset("tarudesu/ViOCD")

    cols = ["review", "label", "domain"]
    df_train = raw_dataset["train"].to_pandas()[cols].copy()
    df_val = raw_dataset["validation"].to_pandas()[cols].copy()
    df_test = raw_dataset["test"].to_pandas()[cols].copy()

    for d in (df_train, df_val, df_test):
        d["review"] = d["review"].fillna("")
        d["domain"] = d["domain"].fillna("unknown")
        d["clean_text"] = d["review"].apply(preprocess)
        d["clean_tokens"] = d["clean_text"].apply(segment)
        d["clean_tokens_neg"] = d["clean_text"].apply(segment, mark_negation=True)

    df_train_dd, df_val_dd, df_test_dd = deduplicate_splits(
        df_train, df_val, df_test, key="clean_tokens"
    )
    assert len(df_test_dd) == 549, f"test_dd count changed: {len(df_test_dd)} != 549"

    baseline_counts = (4136, 544, 549)
    new_counts = (len(df_train_dd), len(df_val_dd), len(df_test_dd))
    delta = tuple(n - b for n, b in zip(new_counts, baseline_counts))
    print(
        f"[prepare_viocd_splits] train={new_counts[0]} (delta {delta[0]:+d}), "
        f"val={new_counts[1]} (delta {delta[1]:+d}), test={new_counts[2]} (delta {delta[2]:+d})"
    )

    if save:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df_train_dd.to_csv(DATA_PROCESSED_DIR / "train_dd.csv", index=False, encoding="utf-8-sig")
        df_val_dd.to_csv(DATA_PROCESSED_DIR / "val_dd.csv", index=False, encoding="utf-8-sig")
        df_test_dd.to_csv(DATA_PROCESSED_DIR / "test_dd.csv", index=False, encoding="utf-8-sig")

    return df_train_dd, df_val_dd, df_test_dd
