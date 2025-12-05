from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import logging

LOGGER = logging.getLogger(__name__)

# Candidate models (try in order). Use sentiment-trained models for better accuracy.
# phobert-base is a MLM, not sentiment-trained; use alternatives instead.
MODEL_CANDIDATES = [
    "nlptown/bert-base-multilingual-uncased-sentiment",  # Multilingual sentiment, 6-class
    "distilbert-base-multilingual-cased",  # Multilingual but not sentiment-tuned
    "vinai/phobert-base-v2",  # PhoBERT v2, better than v1
]

# Manual semantic label mappings for models that return generic LABEL_0, LABEL_1, etc.
# PhoBERT-base is a binary classifier (no explicit neutral), so:
# - LABEL_0 appears for positive-ish texts, LABEL_1 appears for negative-ish texts
# But the model is weak/uncertain at boundaries, so we use confidence to infer neutrality
SEMANTIC_LABEL_MAP = {
    "nlptown/bert-base-multilingual-uncased-sentiment": {
        0: "NEGATIVE",    # 1 star
        1: "NEGATIVE",    # 2 stars
        2: "NEUTRAL",     # 3 stars
        3: "NEUTRAL",     # 4 stars
        4: "POSITIVE",    # 5 stars
        5: "POSITIVE",    # 6 stars
    },
    "vinai/phobert-base": {0: "POSITIVE", 1: "NEGATIVE"},
    "vinai/phobert-base-v2": {0: "POSITIVE", 1: "NEGATIVE"},
    "distilbert-base-multilingual-cased": {0: "POSITIVE", 1: "NEGATIVE"},
}


class SentimentClassifier:
    def __init__(self, model_name: str = None, device: int = -1):
        self.model_name = model_name
        self.device = device
        self.pipeline = None
        self.id2label = None
        self._load_pipeline()

    def _load_pipeline(self):
        if self.model_name:
            try:
                self.pipeline = pipeline("sentiment-analysis", model=self.model_name, device=self.device)
                LOGGER.info("Loaded model %s", self.model_name)
                return
            except Exception as e:
                LOGGER.warning("Failed to load specified model %s: %s", self.model_name, e)

        for m in MODEL_CANDIDATES:
            try:
                self.pipeline = pipeline("sentiment-analysis", model=m, device=self.device)
                self.model_name = m
                # try to read id2label mapping from model config if available
                try:
                    cfg = getattr(self.pipeline.model, "config", None)
                    if cfg is not None and hasattr(cfg, "id2label"):
                        # ensure keys are ints
                        self.id2label = {int(k): v for k, v in cfg.id2label.items()} if isinstance(cfg.id2label, dict) else None
                except Exception:
                    self.id2label = None
                LOGGER.info("Loaded model %s", m)
                return
            except Exception as e:
                LOGGER.warning("Failed to load model %s: %s", m, e)

        raise RuntimeError("Could not load any sentiment model. Please check internet and model names.")

    def _map_label(self, raw_label: str, score: float) -> str:
        """
        Map model label to POSITIVE / NEUTRAL / NEGATIVE.
        Handles both LABEL_x format and star ratings (1-5 stars, etc).
        """
        mapped = None
        lab = str(raw_label)
        import re

        # Try to resolve LABEL_x using semantic label map for the current model
        if self.model_name in SEMANTIC_LABEL_MAP:
            m = re.match(r"LABEL_(\d+)$", lab)
            idx = None
            if m:
                idx = int(m.group(1))
            elif lab.isdigit():
                idx = int(lab)

            if idx is not None and idx in SEMANTIC_LABEL_MAP[self.model_name]:
                mapped = SEMANTIC_LABEL_MAP[self.model_name][idx]

        # If not resolved, try heuristic parsing of raw_label text
        if mapped is None:
            lab_low = lab.lower()
            
            # Handle star ratings: 1-2 stars = negative, 3-4 = neutral, 5-6 = positive
            if "5 stars" in lab_low or "6 stars" in lab_low:
                mapped = "POSITIVE"
            elif "1 stars" in lab_low or "2 stars" in lab_low:
                mapped = "NEGATIVE"
            elif "3 stars" in lab_low or "4 stars" in lab_low:
                mapped = "NEUTRAL"
            # Fallback text patterns
            elif "pos" in lab_low or "positive" in lab_low:
                mapped = "POSITIVE"
            elif "neg" in lab_low or "negative" in lab_low:
                mapped = "NEGATIVE"
            elif "neu" in lab_low or "neutral" in lab_low:
                mapped = "NEUTRAL"

        # Fallback: use score-based threshold
        if mapped is None:
            mapped = "POSITIVE" if float(score) > 0.5 else "NEGATIVE"

        return mapped

    def classify(self, text: str) -> dict:
        if not self.pipeline:
            self._load_pipeline()
        res = self.pipeline(text)
        # pipeline usually returns list of dicts
        if isinstance(res, list) and len(res) > 0:
            item = res[0]
            label = item.get("label") or item.get("score")
            score = item.get("score", 0.0)
            
            mapped = self._map_label(str(label), float(score))
            return {"text": text, "label": mapped, "raw_label": label, "score": float(score)}
        else:
            return {"text": text, "label": "NEUTRAL", "raw_label": None, "score": 0.0}


_DEFAULT = None


def get_default_classifier():
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = SentimentClassifier()
    return _DEFAULT


if __name__ == "__main__":
    clf = SentimentClassifier()
    samples = [
        "Hôm nay tôi rất vui",
        "Món ăn này dở quá",
        "Tạm được",
    ]
    for s in samples:
        print(s, "->", clf.classify(s))
