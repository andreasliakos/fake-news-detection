import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer


class FeatureEngineer:
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range
        )

    # nai
    def fit_transform(self, texts):
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts):
        return self.vectorizer.transform(texts)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.vectorizer, f)

    def load(self, path):
        with open(path, "rb") as f:
            self.vectorizer = pickle.load(f)


def load_dataset(path):
    df = pd.read_csv(path)
    return df["cleaned_text"], df["label"]
