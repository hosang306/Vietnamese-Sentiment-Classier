import json
from sentiment import SentimentClassifier
from preprocess import preprocess

def diagnose_simple():
    with open("test_cases.json", "r", encoding="utf-8") as f:
        tc = json.load(f)
    
    clf = SentimentClassifier()
    
    for i, item in enumerate(tc, 1):
        text = item["text"]
        expected = item["sentiment"]
        p = preprocess(text)
        
        # Get raw pipeline output
        if clf.pipeline:
            raw = clf.pipeline(p)
            label = raw[0].get("label") if raw else "?"
            score = raw[0].get("score") if raw else "?"
            
            out = clf.classify(p)
            pred = out.get("label")
            
            match = "✓" if pred == expected else "✗"
            print(f"{match} [{i}] Expected={expected:8} Raw={label:8} Score={score:.3f} Pred={pred:8} Text={text}")

if __name__ == "__main__":
    diagnose_simple()
