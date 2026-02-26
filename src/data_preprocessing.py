import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("punkt")


class TextPreprocessor:
    def __init__(self):
        self.stop_words = set(stopwords.words("english"))
        self.lemmatizer = WordNetLemmatizer()

    # nai
    def clean_text(self, text):
        text = str(text).lower()
        text = re.sub(r"http\S+|www\S+|https\S+", "", text)
        text = re.sub(r"<.*?>", "", text)
        text = re.sub(r"\d+", "", text)
        text = text.translate(str.maketrans("", "", string.punctuation))
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def preprocess(self, text):
        text = self.clean_text(text)
        tokens = nltk.word_tokenize(text)
        filtered = [
            self.lemmatizer.lemmatize(word)
            for word in tokens
            if word not in self.stop_words and len(word) > 2
        ]
        return " ".join(filtered)


def preprocess_dataset(input_path, output_path):
    df = pd.read_csv(input_path)

    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")

    df = df.rename(columns={"class": "label"})

    preprocessor = TextPreprocessor()
    df["cleaned_text"] = df["content"].apply(preprocessor.preprocess)

    df["cleaned_text"] = df["cleaned_text"].replace("", "empty")
    df = df.dropna(subset=["cleaned_text", "label"])

    df = df[["cleaned_text", "label"]]
    df.to_csv(output_path, index=False)

    print("Preprocessing completed successfully!")
