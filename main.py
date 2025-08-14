# Import Libraries
import numpy as np

# Import with type: ignore to suppress VS Code warnings
import tensorflow as tf  # type: ignore
from tensorflow.keras.datasets import imdb  # type: ignore
from tensorflow.keras.utils import pad_sequences  # type: ignore
from tensorflow.keras.models import load_model  # type: ignore
import streamlit as st  # type: ignore

#Load the IMDB Dataset word index
word_index = imdb.get_word_index()
reverse_word_index = {value : key for key, value in word_index.items()}

#Load the pre-trained model with Relu Activation
model = load_model('simple_rnn_imdb_fixed.h5')

#Function to decode Reviews
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in encoded_review])

#Function to preprocess user input
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = pad_sequences([encoded_review], maxlen = 500)
    return padded_review

#Prediction Function
def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)

    prediction = model.predict(preprocessed_input)

    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

    return sentiment, prediction[0][0]

st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative')

#user input
user_input = st.text_area('Movie Review')

if st.button('Classify'):
    preprocessed_input = preprocess_text(user_input)

    ## Make Prediction
    prediction = model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

    ## Display the result
    st.write(f"Sentiment : {sentiment}")
    st.write(f"Prediction Score : {prediction[0][0]}")
else :
    st.write('Please enter a movie review')