import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    return ' '.join(tokens)

df = pd.read_csv('IMDB Dataset.csv')
print("Cleaning... this takes ~1 minute")
df['cleaned'] = df['review'].apply(clean_text)
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})
df.to_csv('cleaned_data.csv', index=False)
print("Done! Saved as cleaned_data.csv")
print("\nSample cleaned review:")
print(df['cleaned'][0][:200])