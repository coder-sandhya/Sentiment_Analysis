import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from wordcloud import WordCloud

# Load the dataset
df = pd.read_csv("Sentiment_Analysis .csv")

# Define the sentiment analysis function
def get_sentiment(text):
  meaning = TextBlob(text)
  if meaning.sentiment.polarity > 0:
    return "Positive"
  elif meaning.sentiment.polarity < 0:
    return "Negative"
  else:
    return "Neutral"

# Apply sentiment analysis to the 'Sentences' column
df["Sentiment"] = df["Sentences"].apply(get_sentiment)

# Count sentiment occurrences
sentiment_count = df["Sentiment"].value_counts()
print("Sentiment Counts:\n", sentiment_count)

# Plot sentiment distribution
plt.figure(figsize=(4, 5))
plt.pie(sentiment_count, labels=sentiment_count.index, autopct="%.2f%%")
plt.title("Sentiment Count")
plt.show()

# Filter only Negative reviews
negative_reviews_df = df[df["Sentiment"] == "Negative"]

# Combine all negative sentences into one single string
all_negative_text = " ".join(negative_reviews_df["Sentences"])

# Create the Word Cloud for negative reviews
word_cloud_view = WordCloud(width=800, height=400, background_color="black").generate(all_negative_text)

# Plot the word cloud
plt.figure(figsize=(10, 5))
plt.imshow(word_cloud_view, interpolation="bilinear")
plt.title("Most Common words in Negative Reviews")
plt.axis("off")
plt.show()

# Optional: Save the DataFrame with sentiment labels
df.to_csv("Sentiment_Labeled.csv", index=False)
