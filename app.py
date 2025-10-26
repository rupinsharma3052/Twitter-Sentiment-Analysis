import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

#load saved model
model = tf.keras.models.load_model('sentiment_model.h5')
#load tokenizer
tokenizer = Tokenizer(num_words=10000)

# Define the maximum sequence length (you should use the same value used during training)
max_length = 100  # Adjust this value based on your training data

# Create a function to predict sentiment
def predict_sentiment(text):
    # Tokenize and pad the input text
    sequences = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(sequences, maxlen=max_length, truncating='post')

    # Predict the sentiment
    prediction = model.predict(padded)

    return prediction

#streamlit app
st.title("Sentiment Analysis App with LSTM")

#input text
input_user = st.text_area("Enter your text here:")


if st.button("Predict"):
    if input_user:
        prediction=predict_sentiment(input_user)
        sentiment=['Negative','Neutral','Positive'][prediction.argmax()]
        st.write(f"Sentiment: {sentiment}")
    else:
        st.warning('Please enter some text for analysis')