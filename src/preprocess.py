"""Tiền xử lý văn bản, tách từ tiếng Việt và khử trùng chống rò rỉ dữ liệu."""
import json
import re
import unicodedata
from typing import Tuple

import pandas as pd
from pyvi import ViTokenizer

from src.config import RESOURCES_DIR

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
PUNCT_REPEAT_RE = re.compile(r"([!?.,])\1+")
PUNCT_SPACE_RE = re.compile(r"([,;:!?()])")
DOT_SPACE_RE = re.compile(r"(?<!\d)\.|\.(?!\d)")

NEGATION = {"không", "chưa", "chẳng", "chả", "đéo", "ko", "k", "hok", "hk", "khong"}
STOPWORDS = {"và", "là", "thì", "mà", "của", "ạ", "nhé", "nha", "nhỉ", "à", "ơi", "ấy", "đó"}
PUNCT = {",", ".", ";", ":", "(", ")"}
KEEP_PUNCT = {"!", "?"}


def preprocess(text: str) -> str:
    """Làm sạch văn bản thô nhưng giữ lại số sao, emoticon và emoji cảm xúc."""
    if text is None or (isinstance(text, float) and text != text):
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower()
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
    s = LETTER_REPEAT_RE.sub(r"\1", s)
    s = PUNCT_REPEAT_RE.sub(r"\1", s)
    s = PUNCT_SPACE_RE.sub(r" \1 ", s)
    s = DOT_SPACE_RE.sub(" . ", s)
    return " ".join(TEENCODE.get(w, w) for w in s.split())


def segment(clean_text: str, remove_stopwords: bool = True, mark_negation: bool = False) -> str:
    """Tách từ ghép tiếng Việt bằng pyvi, giữ từ phủ định và dấu !/?."""
    if not clean_text:
        return ""
    tokens = ViTokenizer.tokenize(clean_text).split()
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


def deduplicate_splits(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    key: str = "clean_tokens",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loại câu rỗng ở train và khử trùng chéo/mâu thuẫn nhãn không chạm nhãn test."""
    df_train_clean = df_train[df_train[key].str.strip() != ""].copy()

    # Chỉ tìm câu mâu thuẫn nhãn trong tập train để tuyệt đối không chạm nhãn val/test
    n_lab = df_train_clean.groupby(key)["label"].nunique()
    conflict_keys = set(n_lab[n_lab > 1].index)

    test_keys = set(df_test[key])
    val_keys = set(df_val[key])

    df_test_dd = df_test.copy()
    df_val_dd = df_val[~df_val[key].isin(test_keys)].copy()
    df_train_dd = df_train_clean[~df_train_clean[key].isin(val_keys | test_keys | conflict_keys)]
    df_train_dd = df_train_dd.drop_duplicates(subset=key, keep="first").copy()

    assert not (set(df_train_dd[key]) & set(df_val_dd[key]))
    assert not (set(df_train_dd[key]) & set(df_test_dd[key]))
    assert not (set(df_val_dd[key]) & set(df_test_dd[key]))
    return df_train_dd, df_val_dd, df_test_dd
