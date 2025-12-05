import json
from sentiment import SentimentClassifier
from preprocess import preprocess


def load_testcases(path="test_cases.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate():
    tc = load_testcases()
    clf = SentimentClassifier()
    correct = 0
    total = len(tc)
    results = []
    for item in tc:
        text = item["text"]
        expected = item["sentiment"]
        p = preprocess(text)
        out = clf.classify(p)
        pred = out.get("label", "NEUTRAL")
        ok = pred == expected
        if ok:
            correct += 1
        results.append({"text": text, "expected": expected, "pred": pred, "score": out.get("score")})

    acc = correct / total * 100.0
    print(f"Accuracy: {acc:.1f}% ({correct}/{total})")
    for r in results:
        print(f"[{r['expected']}] -> [{r['pred']}] ({r['text']}) score={r['score']}")


if __name__ == "__main__":
    evaluate()
