# Doctor-Patient Conversation Chatbot Dataset

This is a **synthetic educational dataset** containing 1,000 generated doctor-patient conversation records. It is intended for learning NLP intent classification and chatbot prototyping; it is not real patient data and does not represent a clinical system.

## Files
- `doctor_patient_chatbot_1000.csv` — 1,000 labeled patient-message records with doctor-style responses
- `train_chatbot.py` — TF-IDF + Logistic Regression training, evaluation, and terminal chatbot
- `doctor_patient_intent_model.joblib` — trained intent classification pipeline
- `doctor_responses.joblib` — response lookup by intent

## Columns
- `record_id`: unique row identifier
- `patient_message`: patient message text
- `intent`: target label for intent classification
- `doctor_response`: example doctor-style reply associated with the intent
- `category`: dataset domain
- `language`: message language

## Intents
symptom_advice, appointment, medication_information, lab_results, general_health, emergency_symptoms, follow_up, medical_history, doctor_contact, nutrition.

## Run
```bash
pip install pandas scikit-learn joblib
python train_chatbot.py
```

The chatbot predicts an intent and returns a representative general response. It does not diagnose, prescribe, interpret results as a clinician, or replace professional care. Emergency symptoms should be directed to local emergency services. The dataset is synthetic and template-based, so evaluation scores may be optimistic.
