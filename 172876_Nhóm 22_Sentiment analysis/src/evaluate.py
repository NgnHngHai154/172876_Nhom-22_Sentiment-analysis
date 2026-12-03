def evaluate(model, X, y_true, split_name="test", show_plot=True):
    """Đánh giá mô hình trên (X, y_true).

    Trả về dict:
      {
        "split": split_name,
        "accuracy": float,
        "precision": float,   # lớp 1 (tiêu cực)
        "recall": float,      # lớp 1
        "f1": float,          # lớp 1
        "f1_macro": float,
        "confusion_matrix": np.ndarray,   # [[TN, FP], [FN, TP]]
      }
    show_plot=True thì vẽ confusion matrix.
    """
    raise NotImplementedError  # Dương Mai