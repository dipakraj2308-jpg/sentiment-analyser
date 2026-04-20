import pytesseract
import fitz
from PIL import Image
import io

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
import pickle
import re
from flask import Flask, request, jsonify, render_template
from textblob import TextBlob
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    return ' '.join(tokens)

def get_sentiment_label(prediction, polarity=None):
    if polarity is not None:
        if polarity > 0.1:
            return 'Positive'
        elif polarity < -0.1:
            return 'Negative'
        else:
            return 'Neutral'
    return 'Positive' if prediction == 1 else 'Negative'

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')
    if not text.strip():
        return jsonify({'error': 'No text provided'}), 400

    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    lr_pred = model.predict(vec)[0]
    lr_prob = model.predict_proba(vec)[0]
    lr_confidence = round(max(lr_prob) * 100, 2)
    lr_sentiment = get_sentiment_label(lr_pred)

    blob = TextBlob(text)
    tb_polarity = blob.sentiment.polarity
    tb_sentiment = get_sentiment_label(None, tb_polarity)

    return jsonify({
        'text': text,
        'lr_sentiment': lr_sentiment,
        'lr_confidence': lr_confidence,
        'tb_sentiment': tb_sentiment,
        'tb_polarity': round(tb_polarity, 3)
    })

@app.route('/batch', methods=['POST'])
def batch():
    data = request.get_json()
    texts = data.get('texts', [])
    results = []
    counts = {'Positive': 0, 'Negative': 0, 'Neutral': 0}

    for text in texts:
        cleaned = clean_text(text)
        vec = vectorizer.transform([cleaned])
        lr_pred = model.predict(vec)[0]
        sentiment = get_sentiment_label(lr_pred)
        counts[sentiment] += 1
        results.append({'text': text[:60], 'sentiment': sentiment})

    return jsonify({'results': results, 'counts': counts})

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    filename = file.filename.lower()
    text = ''

    try:
        if filename.endswith('.pdf'):
            pdf_bytes = file.read()
            doc = fitz.open(stream=pdf_bytes, filetype='pdf')
            for page in doc:
                text += page.get_text()

        elif filename.endswith('.txt'):
            text = file.read().decode('utf-8')

        elif filename.endswith(('.png', '.jpg', '.jpeg')):
            img = Image.open(file)
            text = pytesseract.image_to_string(img)

        else:
            return jsonify({'error': 'Unsupported file type. Use PNG, JPG, PDF or TXT'}), 400

        text = text.strip()
        if not text:
            return jsonify({'error': 'No text found in file'}), 400

        cleaned = clean_text(text)
        vec = vectorizer.transform([cleaned])
        lr_pred = model.predict(vec)[0]
        lr_prob = model.predict_proba(vec)[0]
        lr_confidence = round(max(lr_prob) * 100, 2)
        lr_sentiment = get_sentiment_label(lr_pred)

        blob = TextBlob(text)
        tb_polarity = blob.sentiment.polarity
        tb_sentiment = get_sentiment_label(None, tb_polarity)

        return jsonify({
            'text': text[:300],
            'lr_sentiment': lr_sentiment,
            'lr_confidence': lr_confidence,
            'tb_sentiment': tb_sentiment,
            'tb_polarity': round(tb_polarity, 3)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)