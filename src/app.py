import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("../dataset/imdb_dataset.csv")

X = df['review']
y = df['sentiment']

# Train model (quick training for demo)
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_tfidf = vectorizer.fit_transform(X)

model = LogisticRegression(max_iter=1000)
model.fit(X_tfidf, y)

# UI
st.title("Real-Time Movie Review Sentiment Analysis")

user_input = st.text_area("Enter a movie review:")

if st.button("Predict Sentiment"):
    if user_input.strip():
        user_vec = vectorizer.transform([user_input])
        prediction = model.predict(user_vec)[0]
        st.success(f"Predicted Sentiment: {prediction.upper()}")
    else:
        st.warning("Please enter a review.")
