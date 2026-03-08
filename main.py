import re

import pandas as pd

def clean_text(text):
    text = text.lower()                 # lowercase
    text = re.sub(r'[^a-z\s]', '', text) # remove numbers and punctuation
    return text


df = pd.read_csv("Phishing-Email-Dataset/CEAS_08.csv", encoding="latin1")

df['body'] = df['body'].apply(clean_text)

print(df.head())
# print(df.info())
# print(df['label'].value_counts())
# print(df.columns)
# print(df['label'].value_counts())

phishing_emails=df[df['label']==1]
print(phishing_emails.head())

print(df['body'].head())


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X = df['body']
y = df['label']

vectorizer = TfidfVectorizer()

X_vectorized = vectorizer.fit_transform(X)

print("TF-IDF conversion complete")
print(X_vectorized.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X_vectorized,
    y,                                      #splitting training and testing data
    test_size=0.2,
    random_state=42
)


model = LogisticRegression()
                                        #training the model
model.fit(X_train, y_train)             #


predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)




# training code above

if __name__ == "__main__":
    email = input("Paste the email text to analyze: ")
    email_clean = clean_text(email)
    email_vector = vectorizer.transform([email_clean])
    prediction = model.predict(email_vector)

    if prediction[0] == 1:
        print("This email is phishing")
    else:
        print("This email is legitimate")