from flask import Flask, request, jsonify
import pickle
import os
from flask_cors import CORS
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model_multi.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'vectorizer_multi.pkl')

# Load model and vectorizer
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
with open(VECTORIZER_PATH, 'rb') as f:
    tfidf = pickle.load(f)

# NLTK setup
nltk.download('punkt')
nltk.download('stopwords')
ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

# Preprocessing
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = [i for i in text if i.isalnum()]
    y = [i for i in y if i not in stop_words and i not in string.punctuation]
    y = [ps.stem(i) for i in y]
    return " ".join(y)

# Extract URLs
def extract_urls(text):
    urls = re.findall(r'(https?://\S+)', text)
    return urls

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        text = data.get('text', '')
        if not text:
            return jsonify({'error': 'No text provided'}), 400

        transformed_text = transform_text(text)
        vector_input = tfidf.transform([transformed_text])

        prediction = model.predict(vector_input)[0]
        prediction_probs = model.predict_proba(vector_input)[0]

        classes = model.classes_.tolist()
        prob_dict = {c: round(float(p), 4) for c, p in zip(classes, prediction_probs)}

        # Highlight suspicious words (common spam triggers)
        spam_keywords = ['win', 'free', 'prize', 'urgent', 'offer', 'click', 'buy', 'cash']
        text_words = text.split()
        highlighted = []
        for w in text_words:
            if any(k in w.lower() for k in spam_keywords):
                highlighted.append(f"<mark>{w}</mark>")
            elif re.match(r'https?://', w):
                highlighted.append(f"<mark style='background:#ffcccb'>{w}</mark>")
            else:
                highlighted.append(w)
        highlighted_text = " ".join(highlighted)

        # Compute spam score (max probability of spam categories)
        spam_score = max(prediction_probs) * 100

        return jsonify({
            'prediction': prediction,
            'probabilities': prob_dict,
            'highlighted_text': highlighted_text,
            'spam_score': round(spam_score,2)
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    try:
        if 'file' not in request.files:
            return jsonify({'error':'No file uploaded'}), 400
        file = request.files['file']
        if not file.filename.endswith(('.txt','.csv')):
            return jsonify({'error':'Only .txt or .csv files supported'}), 400

        if file.filename.endswith('.txt'):
            lines = file.read().decode('utf-8').splitlines()
            df = pd.DataFrame({'text': lines})
        else:
            df = pd.read_csv(file)
            if 'text' not in df.columns:
                return jsonify({'error':'CSV must have a "text" column'}), 400

        predictions = []
        for text in df['text']:
            transformed_text = transform_text(str(text))
            vector_input = tfidf.transform([transformed_text])
            pred = model.predict(vector_input)[0]
            pred_probs = model.predict_proba(vector_input)[0]
            classes = model.classes_.tolist()
            prob_dict = {c: round(float(p), 4) for c, p in zip(classes, pred_probs)}
            spam_score = max(pred_probs)*100
            predictions.append({
                'text': str(text),
                'prediction': pred,
                'probabilities': prob_dict,
                'spam_score': round(spam_score,2)
            })

        return jsonify({'predictions': predictions})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
