import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_confusion(y_true, y_pred, classes=["REAL", "FAKE"], normalize=False):
    """
    Plots a confusion matrix as a heatmap.

    y_true: actual labels
    y_pred: predicted labels
    classes: class names
    normalize: if True, show percentages instead of counts
    """
    cm = confusion_matrix(y_true, y_pred)
    # nai
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, None]
        fmt = ".2f"
    else:
        fmt = "d"

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap="Blues", xticklabels=classes, yticklabels=classes
    )
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.show()
