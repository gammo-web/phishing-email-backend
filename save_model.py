import pickle
from main import model, vectorizer  #  trained model & vectorizer

# Save trained model
with open('phishing_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Save TF-IDF vectorizer
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)