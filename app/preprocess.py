# app/preprocess.py
import re, os
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Auto-download NLTK data once
if os.environ.get("NLTK_AUTO_DOWNLOAD", "1") == "1":
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)

STOP = set(stopwords.words("english"))
STOP.update({"br", "product", "item", "amazon", "store", "order"})
LEMM = WordNetLemmatizer()


def clean_review(text: str) -> str:
    txt = BeautifulSoup(str(text), "html.parser").get_text()
    txt = re.sub("[^A-Za-z]", " ", txt)
    words = txt.lower().split()
    words = [LEMM.lemmatize(w) for w in words if w not in STOP]
    return " ".join(words)
