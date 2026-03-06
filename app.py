# app.py

import streamlit as st
from model import predict_sentiment, accuracy

st.set_page_config(page_title="Tweet Sentiment Analysis")

st.title("📊 Tweet Sentiment Analysis")
st.write("Enter text below to analyze sentiment")

# st.markdown(f"### 📊 Model Accuracy: **{accuracy*100:.2f}%**")

text = st.text_area("Enter your text:")

if st.button("Analyze"):
    if text.strip() == "":
        st.warning("Please enter text.")
    else:
        result = predict_sentiment(text)

        if result == "positive":
            st.success("Sentiment: Positive 😊")
        elif result == "negative":
            st.error("Sentiment: Negative 😞")
        else:
            st.info("Sentiment: Neutral 😐")