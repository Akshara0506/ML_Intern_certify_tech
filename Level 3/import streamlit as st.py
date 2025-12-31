import streamlit as st
import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('stopwords')

# Training dataset
data = {
    "text": [
        "I love this product", "This is amazing", "Very bad experience",
        "I hate this service", "Not good", "Worst ever",
        "It is okay", "Average quality", "Nothing special",
        "Excellent service", "Terrible performance", "Happy with purchase"
    ],
    "label": [
        "positive","positive","negative","negative","negative","negative",
        "neutral","neutral","neutral","positive","negative","positive"
    ]
}

df = pd.DataFrame(data)

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = "".join([ch for ch in text if ch not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df['clean_text'] = df['text'].apply(clean_text)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

model = LogisticRegression()
model.fit(X, y)

# -------- Streamlit UI --------
st.title("Real-Time Sentiment Analysis System")

user_input = st.text_area("Enter your sentence:")

if st.button("Analyze Sentiment"):
    clean = clean_text(user_input)
    vect = vectorizer.transform([clean])
    prediction = model.predict(vect)[0]
    st.success(f"Predicted Sentiment: {prediction.upper()}")
