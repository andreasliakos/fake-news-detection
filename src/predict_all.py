import pandas as pd
import pickle
from src.feature_engineering import FeatureEngineer


def predict_all(data_path):
    # nai
    # Load data
    df = pd.read_csv(data_path)

    # Fill NaN in text
    df["cleaned_text"] = df["cleaned_text"].fillna("empty")

    # Load model
    with open("models/fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)

    # Load TF-IDF vectorizer
    fe = FeatureEngineer()
    fe.load("models/tfidf_vectorizer.pkl")

    # Transform all text
    X_tfidf = fe.transform(df["cleaned_text"])

    # Predict all rows
    df["predicted"] = model.predict(X_tfidf)

    # Save predictions
    df.to_csv("data/processed/predicted_news.csv", index=False)
    print("Predictions completed and saved to data/processed/predicted_news.csv")

    return df
