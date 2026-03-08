from flask import Flask, request, jsonify
import pickle
import re

# Load saved model & vectorizer
with open('phishing_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Function to clean email text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

# Create Flask app
app = Flask(__name__)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    email_clean = clean_text(data['email'])
    email_vector = vectorizer.transform([email_clean])
    prediction = model.predict(email_vector)[0]
    probability = model.predict_proba(email_vector)[0][prediction]
    
    return jsonify({
        'prediction': 'phishing' if prediction == 1 else 'legitimate',
        'probability': round(probability*100, 2)
    })

import os

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))