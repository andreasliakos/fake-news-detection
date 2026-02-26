from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate(model, X_test, y_test):

    predictions = model.predict(X_test)
    # nai
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("\nClassification Report:\n")
    print(classification_report(y_test, predictions))
    print("\nConfusion Matrix:\n")
    print(confusion_matrix(y_test, predictions))
