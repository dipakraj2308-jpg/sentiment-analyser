from textblob import TextBlob
import flask, pandas, sklearn, nltk
print("All libraries imported successfully!")

blob = TextBlob("This movie was amazing!")
print("Sentiment polarity:", blob.sentiment.polarity)