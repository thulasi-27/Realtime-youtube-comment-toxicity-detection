import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Load comments file
df = pd.read_csv("youtube_comments.csv")

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r"http\S+", "", text)  # remove links
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # remove special chars
    words = text.split()
    words = [w for w in words if w not in stop_words]  # remove stopwords
    return " ".join(words)

df["cleaned_comment"] = df["Comment"].astype(str).apply(clean_text)

df.to_csv("cleaned_comments.csv", index=False)

print("Text cleaning done!")
print(df.head())
