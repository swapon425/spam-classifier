"""Step 2: load the data and clean the text."""
import csv
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "SMSSpamCollection"


def load_data(path=DATA_FILE):
    # Tab-separated file with no header: label <TAB> message
    df = pd.read_csv(path, sep="\t", names=["label", "text"], quoting=csv.QUOTE_NONE)
    return df.dropna().drop_duplicates().reset_index(drop=True)


def tokenize(text):
    """Lowercase, split into words, remove stop words."""
    words = re.findall(r"[a-z0-9']+", text.lower())
    return [w for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 1]


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df["label"].value_counts())
    print("Tokens:", tokenize(df["text"][0]))
