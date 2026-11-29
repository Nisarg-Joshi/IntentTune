"""Fine-tune DistilBERT for BANKING77 intent classification."""

from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def main():
    # Keep outputs anchored to the project so the script also works from Colab
    # after the project folder has been copied or mounted there.
    project_root = Path(__file__).resolve().parent.parent
    model_dir = project_root / "models" / "distilbert-banking77"
    metrics_path = project_root / "reports" / "distilbert_metrics.txt"
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    # The dataset's ClassLabel feature provides the canonical label names/order.
    dataset = load_dataset("PolyAI/banking77")
    train_dataset = dataset["train"]
    eval_dataset = dataset["test"]
    label_names = train_dataset.features["label"].names
    label2id = {name: label_id for label_id, name in enumerate(label_names)}
    id2label = {label_id: name for name, label_id in label2id.items()}

    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Truncate long messages; padding is added dynamically per batch below.
    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    tokenized_train = train_dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
    )
    tokenized_eval = eval_dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["text"],
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )

    # Trainer automatically uses CUDA when available (for example, in Colab)
    # and falls back to CPU without requiring a local PyTorch configuration.
    training_args = TrainingArguments(
        output_dir=str(model_dir),
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        learning_rate=2e-5,
        weight_decay=0.01,
        optim="adamw_torch",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        seed=42,
        data_seed=42,
        report_to="none",
    )

    def compute_metrics(eval_prediction):
        logits, labels = eval_prediction
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(
                labels, predictions, average="macro", zero_division=0
            ),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    evaluation_metrics = trainer.evaluate()

    # Save the final fine-tuned weights and tokenizer for later inference.
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    # Store the evaluation results in a simple text file for the project report.
    metrics_text = "Evaluation metrics (BANKING77 test split)\n"
    metrics_text += "\n".join(
        f"{name}: {value}" for name, value in evaluation_metrics.items()
    )
    metrics_path.write_text(metrics_text + "\n", encoding="utf-8")

    print(f"Accuracy: {evaluation_metrics['eval_accuracy']:.4f}")
    print(f"Macro F1-score: {evaluation_metrics['eval_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
