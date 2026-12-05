Live demo: https://intenttune-xvbeq7xuap2knpvmofmcy5.streamlit.app/

# IntentTune: Banking Support Intent Classifier

IntentTune is a portfolio project for classifying customer banking support messages into fine-grained intent categories. It compares a TF-IDF and Logistic Regression baseline with a fine-tuned DistilBERT model and provides a Streamlit app for interactive predictions.

## Dataset

The project uses [BANKING77](https://huggingface.co/datasets/PolyAI/banking77), a banking-domain intent classification dataset of short customer-service queries. It contains 10,003 training samples, 3,080 test samples, and 77 intent classes.

## Models

- **TF-IDF + Logistic Regression:** A scikit-learn text-classification pipeline used as the baseline.
- **Fine-tuned DistilBERT:** `distilbert-base-uncased` configured for BANKING77's 77 intent labels.

DistilBERT training configuration:

- Epochs: 3
- Per-device batch size: 16
- Learning rate: `2e-5`
- Maximum sequence length: 128 tokens

## Evaluation results

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| TF-IDF + Logistic Regression | 87.69% | 87.69% |
| Fine-tuned DistilBERT | 85.10% | 84.20% |

In this experiment, the TF-IDF + Logistic Regression baseline outperformed DistilBERT on both accuracy and macro F1. These results describe this evaluation run.

## Example Prediction

- **Model:** TF-IDF + Logistic Regression
- **Customer message:** "My card PIN has been blocked after I entered the wrong PIN three times."
- **Predicted intent:** `pin_blocked`
- **Prediction confidence:** 76.3%

## Setup and run the application

From the project root in Windows PowerShell, create a virtual environment if needed and install the dependencies:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install datasets scikit-learn joblib numpy transformers torch streamlit
```

Start the Streamlit app from the project root:

```powershell
.venv\Scripts\python.exe -m streamlit run src\app.py
```

The app loads trained artifacts from `models/`. Train the corresponding model before selecting it if its artifact is not present. The app performs inference only; it does not train models or download datasets at runtime.

## Project structure

```text
IntentTune/
|-- data/
|-- models/
|   |-- tfidf_logistic_regression.joblib
|   +-- distilbert-banking77/
|-- reports/
|   |-- baseline_metrics.txt
|   +-- distilbert_metrics.txt
|-- src/
|   |-- app.py
|   |-- inspect_dataset.py
|   |-- train_baseline.py
|   +-- train_distilbert.py
+-- README.md
```

## Technologies

- Python
- Hugging Face Datasets and Transformers
- PyTorch
- scikit-learn
- Joblib
- Streamlit
