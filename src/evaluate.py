"""Đánh giá mô hình phát hiện phàn nàn."""
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate(
    model,
    X,
    y_true,
    split_name: str = "test",
    show_plot: bool = True,
    save_path: Path = None,
):
    """Đánh giá mô hình trên (X, y_true) và trả về dict chỉ số + confusion matrix."""
    y_pred = model.predict(X)
    cm = confusion_matrix(y_true, y_pred)
    labels_txt = ["0 - Không phàn nàn", "1 - Phàn nàn"]

    metrics = {
        "split": split_name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "confusion_matrix": cm,
    }

    print(classification_report(y_true, y_pred, target_names=labels_txt, digits=4))

    if show_plot or save_path is not None:
        fig, ax = plt.subplots(figsize=(5, 4))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels_txt)
        disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"Confusion Matrix ({split_name})")
        plt.tight_layout()
        if save_path is not None:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
        if show_plot:
            plt.show()
        else:
            plt.close(fig)

    return metrics
