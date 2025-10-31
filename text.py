import tkinter as tk
from tkinter import messagebox
import pandas as pd
import re
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Download VADER lexicon for sentiment analysis
nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

# Load Emoji Sentiment Dataset
emoji_sentiment_path = "C:/Users/user/Desktop/Emoji_Sentiment_Data_v1.0.csv"
emoji_sentiment = pd.read_csv(emoji_sentiment_path)

# Map emoji sentiments
emoji_map = emoji_sentiment.set_index('Emoji')[['Negative', 'Neutral', 'Positive']].to_dict(orient='index')

# Emoji extraction function
emoji_pattern = re.compile(r'[\U00010000-\U0010ffff]', flags=re.UNICODE)


def extract_emoji_features(text):
    emojis = emoji_pattern.findall(text)
    sentiments = {'Negative': 0, 'Neutral': 0, 'Positive': 0}
    for emoji in emojis:
        if emoji in emoji_map:
            sentiments['Negative'] += emoji_map[emoji]['Negative']
            sentiments['Neutral'] += emoji_map[emoji]['Neutral']
            sentiments['Positive'] += emoji_map[emoji]['Positive']
    return sentiments


# Preprocess text function (cleaning)
def preprocess_text(text):
    return re.sub(r'[^a-zA-Z0-9\s]', '', text).lower()


# Sentiment Analysis Function
def analyze_sentiment():
    text = text_entry.get()
    if not text:
        messagebox.showerror("Input Error", "Please enter some text with emojis!")
        return

    # Text-Based Sentiment Analysis (VADER)
    text_sentiment = sia.polarity_scores(text)
    text_sentiment_label = "Positive" if text_sentiment['compound'] > 0 else "Negative" if text_sentiment[
                                                                                               'compound'] < 0 else "Neutral"

    # Emoji-Based Sentiment Analysis
    emoji_features = extract_emoji_features(text)
    emoji_sentiments = [emoji_features['Negative'], emoji_features['Neutral'], emoji_features['Positive']]
    emoji_sentiment_label = "Neutral"
    if sum(emoji_sentiments) > 0:
        emoji_sentiment_label = "Positive" if emoji_sentiments[2] > max(emoji_sentiments[:2]) else "Negative"

    # Combined Sentiment Decision
    combined_label = "Neutral"
    if text_sentiment_label == emoji_sentiment_label:
        combined_label = text_sentiment_label
    elif text_sentiment_label == "Positive" and emoji_sentiment_label == "Neutral":
        combined_label = "Positive"
    elif text_sentiment_label == "Negative" and emoji_sentiment_label == "Neutral":
        combined_label = "Negative"

    # Display Result
    result_label.config(
        text=f"Text Sentiment: {text_sentiment_label}\nEmoji Sentiment: {emoji_sentiment_label}\nFinal Sentiment: {combined_label}",
        fg="blue")


# Create Tkinter Window
root = tk.Tk()
root.title("Sentiment Analyzer (Text + Emoji)")
root.geometry("500x300")

# GUI Elements
tk.Label(root, text="Enter text with emojis:", font=("Arial", 12)).pack(pady=10)
text_entry = tk.Entry(root, width=50, font=("Arial", 12))
text_entry.pack(pady=5)

analyze_button = tk.Button(root, text="Analyze Sentiment", command=analyze_sentiment, font=("Arial", 12),
                           bg="lightblue")
analyze_button.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

# Run Tkinter Event Loop
root.mainloop()
