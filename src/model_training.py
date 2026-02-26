import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from src.feature_engineering import FeatureEngineer, load_dataset

# Ensure models folder exists
if not os.path.exists("models"):
    os.makedirs("models")


def train_model(data_path):
    X, y = load_dataset(data_path)
    # nai
    X = X.fillna("empty")
    y = y.dropna()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Feature Engineering
    fe = FeatureEngineer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = fe.fit_transform(X_train)
    X_test_tfidf = fe.transform(X_test)

    # Train model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_tfidf, y_train)

    # Save trained model
    model_path = os.path.join("models", "fake_news_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    fe.save(os.path.join("models", "tfidf_vectorizer.pkl"))

    print(f"Model saved to: {model_path}")
    print("TF-IDF vectorizer saved to: models/tfidf_vectorizer.pkl")

    return model, fe, X_test_tfidf, y_test
