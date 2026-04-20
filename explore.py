import pandas as pd

df = pd.read_csv('IMDB Dataset.csv')
print("Shape:", df.shape)
print("\nFirst 3 rows:")
print(df.head(3))
print("\nSentiment counts:")
print(df['sentiment'].value_counts())