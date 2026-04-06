from fastapi import FastAPI
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = FastAPI()

# Load model
model = tf.keras.models.load_model("sentiment_model.h5")

# Word index mapping
word_index = tf.keras.datasets.imdb.get_word_index()
word_index = {k: (v + 3) for k, v in word_index.items()}
word_index["<PAD>"] = 0
word_index["<START>"] = 1
word_index["<OOV>"] = 2
word_index["<UNUSED>"] = 3

@app.get("/")
def home():
    return {"message": "Sentiment API running 🚀"}

@app.get("/predict")
def predict(text: str):
    sequence = [word_index.get(word, 2) for word in text.lower().split()]
    padded = pad_sequences([sequence], maxlen=100)

    prediction = model.predict(padded)[0][0]
    sentiment = "Positive" if prediction > 0.5 else "Negative"

    return {"text": text, "prediction": sentiment}