import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from textblob import TextBlob
import pickle

print("Loading data...")
df = pd.read_csv('cleaned_data.csv')
df = df.dropna(subset=['cleaned', 'label'])

X = df['cleaned']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

print("\nTraining Logistic Regression model...")
vectorizer = TfidfVectorizer(max_features=10000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_vec, y_train)
lr_preds = lr_model.predict(X_test_vec)

lr_acc = accuracy_score(y_test, lr_preds)
lr_prec = precision_score(y_test, lr_preds)
lr_rec = recall_score(y_test, lr_preds)
lr_f1 = f1_score(y_test, lr_preds)

print("\nEvaluating TextBlob model...")
def textblob_predict(text):
    return 1 if TextBlob(str(text)).sentiment.polarity >= 0 else 0

tb_preds = X_test.apply(textblob_predict)
tb_acc = accuracy_score(y_test, tb_preds)
tb_prec = precision_score(y_test, tb_preds)
tb_rec = recall_score(y_test, tb_preds)
tb_f1 = f1_score(y_test, tb_preds)

print("\n" + "="*55)
print(f"{'Metric':<20} {'Logistic Regression':>18} {'TextBlob':>12}")
print("="*55)
print(f"{'Accuracy':<20} {lr_acc*100:>17.2f}% {tb_acc*100:>11.2f}%")
print(f"{'Precision':<20} {lr_prec*100:>17.2f}% {tb_prec*100:>11.2f}%")
print(f"{'Recall':<20} {lr_rec*100:>17.2f}% {tb_rec*100:>11.2f}%")
print(f"{'F1 Score':<20} {lr_f1*100:>17.2f}% {tb_f1*100:>11.2f}%")
print("="*55)

print("\nSaving model and vectorizer...")
with open('model.pkl', 'wb') as f:
    pickle.dump(lr_model, f)
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)
print("Saved: model.pkl and vectorizer.pkl")

print("\nQuick test:")
test_reviews = [
    "This movie was absolutely fantastic!",
    "Worst film I have ever seen. Complete waste of time.",
    "It was okay, nothing special."
]
for review in test_reviews:
    vec = vectorizer.transform([review])
    pred = lr_model.predict(vec)[0]
    label = "POSITIVE" if pred == 1 else "NEGATIVE"
    print(f"  '{review[:45]}...' -> {label}")