import json
from sentiment import SentimentClassifier
from preprocess import preprocess

def diagnose():
    with open("test_cases.json", "r", encoding="utf-8") as f:
        tc = json.load(f)
    
    clf = SentimentClassifier()
    print(f"Model: {clf.model_name}")
    print(f"id2label: {clf.id2label}\n")
    print("=" * 100)
    
    for i, item in enumerate(tc, 1):
        text = item["text"]
        expected = item["sentiment"]
        p = preprocess(text)
        
        # Get raw pipeline output
        if clf.pipeline:
            raw = clf.pipeline(p)
            print(f"\n[{i}] {text}")
            print(f"    Expected: {expected}")
            print(f"    Raw pipeline output: {raw}")
            
            # Also show our classifier output
            out = clf.classify(p)
            print(f"    Our classifier output: {out}")

if __name__ == "__main__":
    diagnose()
