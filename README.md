# Tweet Sentiment Analysis

A Streamlit app that predicts tweet sentiment as positive, negative, or neutral
with NLP preprocessing, TF-IDF features, and Logistic Regression.

## Features

- Analyze a single tweet or short text input.
- Upload a saved tweet CSV and score each row.
- Detect common tweet text columns such as `text`, `tweet`, `tweet_text`,
  `full_text`, `content`, and `body`.
- Download CSV results with a `predicted_sentiment` column.
- Show the trained model accuracy inside the app.

## CSV batch prediction

Use **Batch analyze a tweet CSV** to score exported tweet data from TweetClaw or
another source. Uploads are limited to 2 MB and 5000 rows so the Streamlit app
stays responsive.

## Technologies Used

- Python
- Streamlit
- Pandas
- NLTK
- Scikit-learn

## How To Run

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Ensure `twitter.csv` exists in the project root with `tweet` and `label`
   columns.

3. Start the app:

   ```bash
   streamlit run app.py
   ```
