import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import pickle
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import string

# Download NLTK data if not already done
nltk.download('punkt')
nltk.download('stopwords')

# Load your dataset
df = pd.read_csv('spam_multi.csv', encoding='latin-1')  # v1 = label, v2 = message
df.columns = ['label', 'text']  # v1 -> label, v2 -> text

# Preprocessing
ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = [i for i in text if i.isalnum()]
    y = [i for i in y if i not in stopwords.words('english') and i not in string.punctuation]
    y = [ps.stem(i) for i in y]
    return " ".join(y)

df['transformed_text'] = df['text'].apply(transform_text)

# TF-IDF Vectorizer
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(df['transformed_text']).toarray()
y = df['label']  # ✅ this must be the category, not the message

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Save files
pickle.dump(tfidf, open('vectorizer_multi.pkl', 'wb'))
pickle.dump(model, open('model_multi.pkl', 'wb'))

print("✅ Training complete! New model_multi.pkl and vectorizer_multi.pkl created successfully.")
