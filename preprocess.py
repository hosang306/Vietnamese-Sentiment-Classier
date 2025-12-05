import re
try:
    from underthesea import word_tokenize
    _HAS_UNDER = True
except Exception:
    _HAS_UNDER = False

# A small set of shorthand expansions and common misspellings
SHORTHAND = {
    "k": "không",
    "ko": "không",
    "khong": "không",
    "rat": "rất",
    "rât": "rất",
    "vãi": "rất",
}


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def expand_shorthand(text: str) -> str:
    words = text.split()
    out = []
    for w in words:
        low = w.lower()
        out.append(SHORTHAND.get(low, w))
    return " ".join(out)


def preprocess(text: str, use_tokenize: bool = False) -> str:
    if not isinstance(text, str):
        return ""
    t = text.strip()
    if len(t) == 0:
        return ""
    # Basic normalization
    t = t.replace("’", "'")
    t = normalize_whitespace(t)
    # lowercase
    t = t.lower()
    # expand a few shorthand/misspellings
    t = expand_shorthand(t)
    # optional tokenization (underthesea is optional)
    if use_tokenize and _HAS_UNDER:
        try:
            t = word_tokenize(t, format="text")
        except Exception:
            pass
    # enforce max length (50 chars as suggested)
    if len(t) > 250:
        t = t[:250]
    return t


def is_valid_input(text: str) -> bool:
    if not isinstance(text, str):
        return False
    t = text.strip()
    return len(t) >= 5


if __name__ == "__main__":
    examples = [
        "Hôm nay tôi rất vui",
        "Mon an nay do qua",
        "ko thich",
    ]
    for e in examples:
        print(e, "->", preprocess(e, use_tokenize=False))
