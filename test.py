import tkinter as tk
from tkinter import messagebox
import pandas as pd
import numpy as np
import re

emoji_sentiment_path = "C:\\Users\\user\\Desktop\\Emoji_Sentiment_Data_v1.0.csv"
emoji_sentiment = pd.read_csv(emoji_sentiment_path)

emoji_map = emoji_sentiment.set_index('Emoji')[['Negative', 'Neutral', 'Positive']].to_dict(orient='index')


def extract_emoji_features(text):
    emojis = re.findall(r'[\U00010000-\U0010ffff]', text)
    sentiments = {'Negative': 0, 'Neutral': 0, 'Positive': 0}
    for emoji in emojis:
        if emoji in emoji_map:
            sentiments['Negative'] += emoji_map[emoji]['Negative']
            sentiments['Neutral'] += emoji_map[emoji]['Neutral']
            sentiments['Positive'] += emoji_map[emoji]['Positive']
    return sentiments


def preprocess_text(text):
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text.lower()


def predict_sentiment_with_emojis():
    text = text_entry.get()
    if not text:
        messagebox.showerror("Input Error", "Please enter some text with emojis!")
        return

    emoji_features = extract_emoji_features(text)
    emoji_sentiments = np.array([emoji_features['Negative'], emoji_features['Neutral'], emoji_features['Positive']])

    # Determine sentiment based on emoji scores
    sentiment = "Neutral"
    if emoji_sentiments.sum() > 0:
        sentiment = "Positive" if emoji_sentiments[2] > max(emoji_sentiments[:2]) else "Negative"

    result_label.config(text=f"Predicted Sentiment: {sentiment}", fg="blue")


# Create Tkinter window
root = tk.Tk()
root.title("Emoji Sentiment Analyzer")
root.geometry("400x250")

# GUI Elements
tk.Label(root, text="Enter text with emojis:", font=("Arial", 12)).pack(pady=10)
text_entry = tk.Entry(root, width=50, font=("Arial", 12))
text_entry.pack(pady=5)

analyze_button = tk.Button(root, text="Analyze Sentiment", command=predict_sentiment_with_emojis, font=("Arial", 12),
                           bg="lightblue")
analyze_button.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

# Run the Tkinter event loop
root.mainloop()


