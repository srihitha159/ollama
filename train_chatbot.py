"""
Doctor-Patient Conversation Chatbot using NLP + Machine Learning
Dataset: doctor_patient_chatbot_1000.csv

Install:
    pip install pandas scikit-learn joblib

Run:
    python train_chatbot.py
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

DATASET_PATH = "doctor_patient_chatbot_1000.csv"

# 1. Load the dataset
df = pd.read_csv(DATASET_PATH)
df = df.dropna(subset=["patient_message", "intent", "doctor_response"])

# 2. Separate input text and target intent
X = df["patient_message"]
y = df["intent"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Build an NLP machine-learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 5. Train the model
model.fit(X_train, y_train)

# 6. Evaluate the model
predictions = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("\nClassification report:\n")
print(classification_report(y_test, predictions))

# 7. Save the trained model and response lookup
joblib.dump(model, "doctor_patient_intent_model.joblib")
response_lookup = (
    df.groupby("intent")["doctor_response"]
      .agg(lambda values: values.mode().iloc[0])
      .to_dict()
)
joblib.dump(response_lookup, "doctor_responses.joblib")

print("\nModel saved successfully.")

# 8. Doctor-Patient conversation
print("\nDoctor-Patient Conversation Chatbot")
print("Ask about symptoms, appointments, medicines, lab results, follow-ups or general health.")
print("This educational chatbot does not diagnose or replace a clinician.")
print("Type 'exit' to stop.")

while True:
    message = input("\nPatient: ").strip()
    if message.lower() in {"exit", "quit", "bye"}:
        print("Doctor: Thank you for reaching out. Please take care.")
        break

    if not message:
        print("Doctor: Please describe your concern.")
        continue

    probabilities = model.predict_proba([message])[0]
    best_index = probabilities.argmax()
    intent = model.classes_[best_index]
    confidence = probabilities[best_index]

    # Emergency phrases are routed to the emergency guidance response.
    emergency_terms = ["chest pain", "can't breathe", "cannot breathe",
                       "difficulty breathing", "unconscious", "heavy bleeding",
                       "seizure", "stroke", "throat swelling"]
    if any(term in message.lower() for term in emergency_terms):
        intent = "emergency_symptoms"
        confidence = 1.0

    if confidence < 0.25:
        print("Doctor: I’m not sure I understood. Could you explain your concern differently?")
    else:
        print(f"Doctor [{intent}, confidence={confidence:.2f}]: {response_lookup[intent]}")
