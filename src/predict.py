import pickle
from src.data_preprocessing import TextPreprocessor


def load_model():
    with open("models/fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("models/tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


# nai
def predict_news(text):
    model, vectorizer = load_model()

    preprocessor = TextPreprocessor()
    cleaned = preprocessor.preprocess(text)

    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)[0]

    return prediction
