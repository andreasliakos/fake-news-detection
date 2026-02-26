from sklearn.metrics import classification_report
from src.data_preprocessing import preprocess_dataset
from src.model_training import train_model
from src.evaluation import evaluate
from src.plot_confusion import plot_confusion
from src.predict_all import predict_all

preprocess_dataset(
    input_path="data/raw/news.csv", output_path="data/processed/cleaned_news.csv"
)

model, fe, X_test, y_test = train_model("data/processed/cleaned_news.csv")

df_all = predict_all("data/processed/cleaned_news.csv")
# nai

evaluate(model, X_test, y_test)

y_pred = model.predict(X_test)
print(classification_report(df_all["label"], df_all["predicted"]))
plot_confusion(df_all["label"], df_all["predicted"], classes=["REAL", "FAKE"])
