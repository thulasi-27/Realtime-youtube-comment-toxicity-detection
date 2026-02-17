import pandas as pd
import re
import nltk
import pickle
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Download stopwords once
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# 1️⃣ Load dataset
df = pd.read_csv("train.csv")

# 2️⃣ Keep relevant columns
df = df[['comment_text','toxic','severe_toxic','obscene','threat','insult','identity_hate']]

# 3️⃣ Create single label: 1 if any toxicity category is positive
df['label'] = df[['toxic','severe_toxic','obscene','threat','insult','identity_hate']].max(axis=1)

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www.\S+', '', text)  # remove URLs
    text = re.sub(r'[^a-zA-Z\s]', '', text)       # remove non-letters
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

df['clean_comment'] = df['comment_text'].apply(clean_text)

# 4️⃣ Convert text into numeric features
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['clean_comment'])
y = df['label']

print("Data shapes:", X.shape, y.shape)

# 5️⃣ Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6️⃣ Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 7️⃣ Evaluate
pred = model.predict(X_test)
print(classification_report(y_test, pred))

# 8️⃣ Save model & vectorizer
pickle.dump(model, open("toxicity_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Model training complete and saved!")


