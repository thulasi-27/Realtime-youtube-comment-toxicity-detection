import streamlit as st
import pickle
import re
import nltk
from nltk.corpus import stopwords

# Load saved model and vectorizer
model = pickle.load(open("toxicity_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = set(stopwords.words("english"))

# Text cleaning function
def clean_text(text):
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# App UI
st.title("💬 YouTube Comment Toxicity Detector")
st.write("AI model that detects toxic comments using NLP & Web Mining")

comment = st.text_area("Enter a YouTube Comment")

if st.button("Analyze"):
    if comment:
        cleaned = clean_text(comment)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == 1:
            st.error("🚨 Toxic Comment Detected")
        else:
            st.success("✅ This Comment is Not Toxic")
    else:
        st.warning("Please enter a comment")
