# app/train.py
import os, json, joblib
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from gensim.models import Word2Vec

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Embedding, LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.initializers import Constant
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

from app.preprocess import clean_review

# ---------- Paths & knobs ----------
DATA_CSV = os.getenv("DATA_CSV", "data/Reviews.csv")
ART_DIR = os.getenv("ART_DIR", "artifacts")
SUBSET = int(os.getenv("SUBSET", "10000"))  # total rows (balanced 50/50)
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "20000"))
MAX_LEN = int(os.getenv("MAX_LEN", "100"))  # shorter seq for speed
EMB_DIM = int(os.getenv("EMB_DIM", "150"))  # smaller w2v for speed
LSTM_UNITS = int(os.getenv("LSTM_UNITS", "64"))
EPOCHS = int(os.getenv("EPOCHS", "8"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "256"))

os.makedirs(ART_DIR, exist_ok=True)

print(f"🧾 Reading: {DATA_CSV}")
df = pd.read_csv(DATA_CSV)
df = (
    df[["Text", "Score"]]
    .rename(columns={"Text": "review", "Score": "rating"})
    .drop_duplicates()
)
df["sentiment"] = df["rating"].apply(lambda x: 1 if x > 3 else 0)
df["cleaned_review"] = df["review"].astype(str).apply(clean_review)

# ---------- Balance & sub-sample ----------
half = SUBSET // 2
pos = df[df.sentiment == 1].sample(
    n=min(half, (df.sentiment == 1).sum()), random_state=42
)
neg = df[df.sentiment == 0].sample(
    n=min(half, (df.sentiment == 0).sum()), random_state=42
)
df_small = pd.concat([pos, neg], ignore_index=True).sample(frac=1, random_state=42)
print(f"✅ Using subset: {df_small.shape[0]} rows (balanced)")

# ---------- Prepare sentences for Word2Vec ----------
sentences = [r.split() for r in df_small["cleaned_review"].tolist()]

print("🔧 Training Word2Vec…")
w2v = Word2Vec(
    sentences=sentences,
    vector_size=EMB_DIM,
    window=8,
    min_count=3,
    workers=4,
    sample=1e-5,
    hs=1,
    negative=5,
    epochs=10,
)
w2v_path = os.path.join(ART_DIR, "w2v.kv")
w2v.save(w2v_path)
print(f"💾 Saved Word2Vec to {w2v_path}")

# ---------- Tokenize & pad ----------
tok = Tokenizer(num_words=MAX_TOKENS, oov_token=None)
tok.fit_on_texts(df_small["cleaned_review"])
vocab_size = min(MAX_TOKENS, len(tok.word_index) + 1)

seqs = tok.texts_to_sequences(df_small["cleaned_review"])
X = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")
y = to_categorical(df_small["sentiment"].values, num_classes=2)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.15, random_state=42)

# ---------- Build embedding matrix ----------
embed_matrix = np.zeros((vocab_size, EMB_DIM), dtype=np.float32)
for word, i in tok.word_index.items():
    if i >= vocab_size:
        continue
    if word in w2v.wv:
        embed_matrix[i] = w2v.wv[word]
    elif word.lower() in w2v.wv:
        embed_matrix[i] = w2v.wv[word.lower()]

# ---------- Model (smaller & faster) ----------
model = Sequential()
model.add(
    Embedding(
        input_dim=vocab_size,
        output_dim=EMB_DIM,
        input_length=MAX_LEN,
        embeddings_initializer=Constant(embed_matrix),
        mask_zero=True,
        trainable=False,
    )
)
model.add(
    Bidirectional(
        LSTM(LSTM_UNITS, return_sequences=False, dropout=0.2, recurrent_dropout=0.2)
    )
)
model.add(Dense(32, activation="relu"))
model.add(Dropout(0.3))
model.add(Dense(2, activation="softmax"))
model.compile(
    optimizer=Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-5),
]

print("🏃 Training…")
model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1,
)

# ---------- Save artifacts ----------
model_path = os.path.join(ART_DIR, "sentiment_model.h5")
tok_path = os.path.join(ART_DIR, "tokenizer.pkl")
lbl_path = os.path.join(ART_DIR, "label_map.json")

model.save(model_path)
joblib.dump(tok, tok_path)
with open(lbl_path, "w") as f:
    json.dump({"0": "negative", "1": "positive"}, f)

print("✅ Saved:")
print("  ", model_path)
print("  ", tok_path)
print("  ", lbl_path)
print("🎉 Done.")
