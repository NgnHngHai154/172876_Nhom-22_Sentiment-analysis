"""Tiền xử lý văn bản - bản v1.

Hợp đồng (đã chốt với cả nhóm): preprocess(text: str) -> str
Bản v1 làm: NFC, chữ thường, bỏ URL, giữ emoji cảm xúc (bỏ emoji khác),
rút gọn ký tự lặp, gọn khoảng trắng.
Chưa làm (để bản sau): teencode, tách từ, xử lý phủ định, khôi phục dấu.
"""
import re
import unicodedata

# Emoji mang tín hiệu cảm xúc thì giữ, emoji còn lại bỏ.
POSITIVE_EMOJI = set("😀😃😄😁😆😊🙂😍🥰😘😗😙😚🤩😋😎🥳🤗😻👍👏🙌👌💪💯❤💖💕💗💓💙💚💛💜😂🤣⭐🌟✨🏆")
NEGATIVE_EMOJI = set("😡😠🤬😤😞😔😟😕🙁☹😣😖😫😩😢😭😰😨😱😒🙄👎💔🤮🤢😷🤡")
KEEP_EMOJI = POSITIVE_EMOJI | NEGATIVE_EMOJI

# Các khối ký tự emoji/biểu tượng (dùng để bỏ những emoji không nằm trong KEEP_EMOJI)
_EMOJI_RANGES = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2300-\u23FF\u2190-\u21FF]"
)
# Ký tự đi kèm emoji: variation selector, ZWJ, mã màu da
_EMOJI_GLUE = re.compile("[\ufe0f\ufe0e\u200d\U0001F3FB-\U0001F3FF]")

_URL = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|\b\S+\.(?:com|vn|net|org|shop|me|ly)\b\S*",
    flags=re.IGNORECASE,
)
_LETTER_REPEAT = re.compile(r"([^\W\d_])\1{2,}")   # chữ cái lặp từ 3 lần trở lên -> 1
_PUNCT_REPEAT = re.compile(r"([^\w\s])\1{2,}")     # dấu câu lặp từ 3 lần trở lên -> 1
_SPACES = re.compile(r"\s+")
_KEEP_CLASS = "".join(re.escape(c) for c in sorted(KEEP_EMOJI))
_EMOJI_REPEAT = re.compile(rf"([{_KEEP_CLASS}])(?:\s*\1)+")  # 😍 😍 😍 -> 😍


def _handle_emoji(text: str, mode: str) -> str:
    text = _EMOJI_GLUE.sub("", text)
    out = []
    for ch in text:
        if ch in KEEP_EMOJI:
            if mode == "token":
                out.append(" emo_pos " if ch in POSITIVE_EMOJI else " emo_neg ")
            else:  # "keep": giữ nguyên ký tự, tách bằng khoảng trắng
                out.append(f" {ch} ")
        elif _EMOJI_RANGES.match(ch):
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def preprocess(text: str, emoji_mode: str = "keep") -> str:
    """Làm sạch 1 bình luận thô, trả về chuỗi đã chuẩn hóa.

    emoji_mode:
      "keep"  : giữ nguyên ký tự emoji cảm xúc (mặc định, đúng yêu cầu đề).
      "token" : đổi thành emo_pos / emo_neg, sống sót qua TfidfVectorizer mặc định.
    """
    if text is None or (isinstance(text, float) and text != text):  # None / NaN
        return ""
    text = str(text)

    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = _URL.sub(" ", text)
    text = _handle_emoji(text, emoji_mode)
    text = _EMOJI_REPEAT.sub(r"\1", text)
    text = _LETTER_REPEAT.sub(r"\1", text)
    text = _PUNCT_REPEAT.sub(r"\1", text)
    text = _SPACES.sub(" ", text).strip()
    return text
