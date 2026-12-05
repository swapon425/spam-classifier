"""Step 3: TF-IDF + three models, compared fairly."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocess import load_data, tokenize

MODELS = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Linear SVM": LinearSVC(class_weight="balanced"),
}


def split_data():
    df = load_data()
    # stratify keeps the same spam/ham ratio in train and test
    return train_test_split(df["text"], df["label"], test_size=0.2,
                            random_state=42, stratify=df["label"])


def train_all(X_train, y_train):
    trained = {}
    for name, model in MODELS.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(tokenizer=tokenize, token_pattern=None)),
            ("model", model),
        ])
        trained[name] = pipe.fit(X_train, y_train)
    return trained


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split_data()
    for name, pipe in train_all(X_train, y_train).items():
        pred = pipe.predict(X_test)
        print(f"\n=== {name} ===")
        print("Spam F1:", round(f1_score(y_test, pred, pos_label="spam"), 3))
        print(classification_report(y_test, pred, zero_division=0))
