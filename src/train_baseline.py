"""Train and evaluate a TF-IDF + Logistic Regression BANKING77 baseline."""

from pathlib import Path

import joblib
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline


def main():
    # Resolve output paths from the project root so this script works from any cwd.
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "tfidf_logistic_regression.joblib"
    metrics_path = project_root / "reports" / "baseline_metrics.txt"

    # Load the dataset and use its predefined training and test splits.
    dataset = load_dataset("PolyAI/banking77")
    train = dataset["train"]
    test = dataset["test"]

    x_train = train["text"]
    y_train = train["label"]
    x_test = test["text"]
    y_test = test["label"]

    # Preserve the dataset's label order so every class appears in the report.
    label_names = train.features["label"].names
    label_ids = list(range(len(label_names)))

    # Build a simple, reproducible baseline pipeline.
    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer()),
            (
                "logistic_regression",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )

    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(y_test, predictions, average="macro", zero_division=0)
    report = classification_report(
        y_test,
        predictions,
        labels=label_ids,
        target_names=label_names,
        zero_division=0,
    )

    # Ensure output folders exist, then save the model and human-readable results.
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    metrics_text = (
        f"Accuracy: {accuracy:.4f}\n"
        f"Macro F1-score: {macro_f1:.4f}\n\n"
        "Classification report:\n"
        f"{report}"
    )
    metrics_path.write_text(metrics_text, encoding="utf-8")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")


if __name__ == "__main__":
    main()
