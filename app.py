# app.py

import streamlit as st
import pandas as pd
from model import predict_sentiment, predict_sentiments, accuracy

MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_UPLOAD_ROWS = 5000
TEXT_COLUMN_CANDIDATES = (
    "text",
    "tweet",
    "tweet_text",
    "full_text",
    "content",
    "body",
)

def find_text_column(columns):
    normalized_columns = {
        str(column).strip().lower(): column
        for column in columns
    }

    for column in TEXT_COLUMN_CANDIDATES:
        if column in normalized_columns:
            return normalized_columns[column]

    return None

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

st.subheader("Batch analyze a tweet CSV")
uploaded_file = st.file_uploader("Upload a CSV export", type=["csv"])

if uploaded_file is not None:
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        st.error("CSV file is too large. Upload a file under 2 MB.")
    else:
        try:
            csv_data = pd.read_csv(uploaded_file, nrows=MAX_UPLOAD_ROWS + 1)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            st.error("Could not read the CSV. Upload a valid UTF-8 CSV file.")
        else:
            if len(csv_data) > MAX_UPLOAD_ROWS:
                st.error("CSV row limit is 5000 rows. Upload a smaller file.")
            else:
                text_column = find_text_column(csv_data.columns)

                if text_column is None:
                    st.error("CSV must include text, tweet, tweet_text, full_text, content, or body.")
                else:
                    results = csv_data.copy()
                    results["predicted_sentiment"] = predict_sentiments(results[text_column])
                    st.dataframe(
                        results[[text_column, "predicted_sentiment"]].head(100),
                        use_container_width=True,
                    )
                    st.download_button(
                        "Download Predictions",
                        results.to_csv(index=False).encode("utf-8"),
                        "tweet_sentiment_predictions.csv",
                        "text/csv",
                    )
