"""Step 4: which words matter most for each class?"""
import numpy as np

from train import split_data, train_all

X_train, X_test, y_train, y_test = split_data()

for name, pipe in train_all(X_train, y_train).items():
    words = pipe["tfidf"].get_feature_names_out()
    model = pipe["model"]
    if hasattr(model, "coef_"):
        # negative weight -> ham, positive weight -> spam
        scores = model.coef_[0]
    else:
        # Naive Bayes: difference of log probabilities (spam - ham)
        scores = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    order = np.argsort(scores)
    print(f"\n=== {name} ===")
    print("ham :", ", ".join(words[order[:15]]))
    print("spam:", ", ".join(words[order[-15:][::-1]]))
