"""metrics.py  -  given. You should not need to change this."""

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_metrics(y_true, y_pred):
    """The metrics every run reports. Accuracy alone is never enough."""
    return {
        "accuracy":  accuracy_score(y_true, y_pred),
        "macro_f1":  f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall":    recall_score(y_true, y_pred, average="macro", zero_division=0),
    }
