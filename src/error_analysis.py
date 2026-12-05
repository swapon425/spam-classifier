"""Step 5: look at the messages the models got wrong."""
from pathlib import Path

import pandas as pd

from preprocess import tokenize
from train import split_data, train_all

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

X_train, X_test, y_train, y_test = split_data()
rows = []
for name, pipe in train_all(X_train, y_train).items():
    vocab = pipe["tfidf"].vocabulary_
    for text, actual, predicted in zip(X_test, y_test, pipe.predict(X_test)):
        if actual != predicted:
            tokens = tokenize(text)
            rows.append({
                "model": name,
                "actual": actual,
                "predicted": predicted,
                "unknown_words": sum(t not in vocab for t in tokens),
                "total_words": len(tokens),
                "text": text,
            })

errors = pd.DataFrame(rows, columns=["model", "actual", "predicted",
                                     "unknown_words", "total_words", "text"])
errors.to_csv(OUT_DIR / "errors.csv", index=False)
print(errors.groupby(["model", "actual"]).size())
print(errors.head(10).to_string(index=False))
