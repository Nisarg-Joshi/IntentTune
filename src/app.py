"""Streamlit demo for the IntentTune BANKING77 intent classifiers."""

from pathlib import Path

import joblib
import streamlit as st


# BANKING77's ClassLabel order, used by the baseline model's numeric classes.
BANKING77_LABELS = [
    "activate_my_card",
    "age_limit",
    "apple_pay_or_google_pay",
    "atm_support",
    "automatic_top_up",
    "balance_not_updated_after_bank_transfer",
    "balance_not_updated_after_cheque_or_cash_deposit",
    "beneficiary_not_allowed",
    "cancel_transfer",
    "card_about_to_expire",
    "card_acceptance",
    "card_arrival",
    "card_delivery_estimate",
    "card_linking",
    "card_not_working",
    "card_payment_fee_charged",
    "card_payment_not_recognised",
    "card_payment_wrong_exchange_rate",
    "card_swallowed",
    "cash_withdrawal_charge",
    "cash_withdrawal_not_recognised",
    "change_pin",
    "compromised_card",
    "contactless_not_working",
    "country_support",
    "declined_card_payment",
    "declined_cash_withdrawal",
    "declined_transfer",
    "direct_debit_payment_not_recognised",
    "disposable_card_limits",
    "edit_personal_details",
    "exchange_charge",
    "exchange_rate",
    "exchange_via_app",
    "extra_charge_on_statement",
    "failed_transfer",
    "fiat_currency_support",
    "get_disposable_virtual_card",
    "get_physical_card",
    "getting_spare_card",
    "getting_virtual_card",
    "lost_or_stolen_card",
    "lost_or_stolen_phone",
    "order_physical_card",
    "passcode_forgotten",
    "pending_card_payment",
    "pending_cash_withdrawal",
    "pending_top_up",
    "pending_transfer",
    "pin_blocked",
    "receiving_money",
    "Refund_not_showing_up",
    "request_refund",
    "reverted_card_payment?",
    "supported_cards_and_currencies",
    "terminate_account",
    "top_up_by_bank_transfer_charge",
    "top_up_by_card_charge",
    "top_up_by_cash_or_cheque",
    "top_up_failed",
    "top_up_limits",
    "top_up_reverted",
    "topping_up_by_card",
    "transaction_charged_twice",
    "transfer_fee_charged",
    "transfer_into_account",
    "transfer_not_received_by_recipient",
    "transfer_timing",
    "unable_to_verify_identity",
    "verify_my_identity",
    "verify_source_of_funds",
    "verify_top_up",
    "virtual_card_not_working",
    "visa_or_mastercard",
    "why_verify_identity",
    "wrong_amount_of_cash_received",
    "wrong_exchange_rate_for_cash_withdrawal",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TFIDF_MODEL_PATH = PROJECT_ROOT / "models" / "tfidf_logistic_regression.joblib"
DISTILBERT_MODEL_PATH = PROJECT_ROOT / "models" / "distilbert-banking77"


@st.cache_resource
def load_tfidf_model(model_path: str):
    """Load the trained baseline pipeline once per Streamlit process."""
    return joblib.load(model_path)


@st.cache_resource
def load_distilbert_model(model_path: str):
    """Load local DistilBERT files without making any network requests."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, tokenizer, device


def predict_tfidf(model, message: str):
    """Return the baseline model's intent name and probability."""
    prediction_id = int(model.predict([message])[0])
    probabilities = model.predict_proba([message])[0]
    predicted_column = list(model.classes_).index(prediction_id)
    intent = (
        BANKING77_LABELS[prediction_id]
        if 0 <= prediction_id < len(BANKING77_LABELS)
        else f"Class {prediction_id}"
    )
    return intent, float(probabilities[predicted_column])


def predict_distilbert(model, tokenizer, device, message: str):
    """Return the DistilBERT model's intent name and probability."""
    import torch

    inputs = tokenizer(
        message,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )
    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=-1)[0]

    prediction_id = int(torch.argmax(probabilities).item())
    confidence = float(probabilities[prediction_id].item())
    intent = model.config.id2label.get(
        prediction_id,
        model.config.id2label.get(str(prediction_id), f"Class {prediction_id}"),
    )
    return intent, confidence


def main():
    st.set_page_config(page_title="IntentTune", page_icon="💬", layout="centered")
    st.title("IntentTune: Banking Support Intent Classifier")
    st.write(
        "Enter a banking support message to predict its intent with one of the "
        "project's trained models."
    )

    model_choice = st.selectbox(
        "Choose a model",
        ["TF-IDF + Logistic Regression", "Fine-tuned DistilBERT"],
    )
    message = st.text_area(
        "Customer message",
        placeholder="For example: My card has not arrived yet.",
        height=120,
    )

    if st.button("Classify message", type="primary"):
        if not message.strip():
            st.warning("Enter a customer message before classifying it.")
            return

        try:
            if model_choice == "TF-IDF + Logistic Regression":
                if not TFIDF_MODEL_PATH.is_file():
                    st.error(
                        "The TF-IDF model was not found. Train the baseline model "
                        "first to create models/tfidf_logistic_regression.joblib."
                    )
                    return
                model = load_tfidf_model(str(TFIDF_MODEL_PATH))
                intent, confidence = predict_tfidf(model, message.strip())
            else:
                if not DISTILBERT_MODEL_PATH.is_dir():
                    st.error(
                        "The DistilBERT model folder was not found. Fine-tune the "
                        "model first to create models/distilbert-banking77/."
                    )
                    return
                model, tokenizer, device = load_distilbert_model(
                    str(DISTILBERT_MODEL_PATH)
                )
                intent, confidence = predict_distilbert(
                    model, tokenizer, device, message.strip()
                )
        except Exception as error:
            st.error(f"Could not load or run the selected model: {error}")
            return

        st.subheader("Prediction")
        st.success(intent)
        st.metric("Prediction confidence", f"{confidence:.1%}")


if __name__ == "__main__":
    main()
