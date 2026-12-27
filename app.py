#!/usr/bin/env python3
"""MedBot - Healthcare Chatbot Web Application (Streamlit)

Intelligent healthcare chatbot using NLP with NLTK and TensorFlow/Keras classification.
Provides symptom detection, prevention guidance, and consultation links.

Author: Health-Care-Chatbot Team
"""

import streamlit as st
import nltk
import random
import numpy as np
import json
import pickle
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model

# Download NLTK resources
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Load resources
lemmatizer = WordNetLemmatizer()

with open('intents.json') as json_file:
    intents = json.load(json_file)

words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))
model = load_model('chatbot_model.model/saved_model.pb' if False else 'chatbotmodel.h5')

# Try loading from SavedModel format first, fallback to H5
import os
saved_model_path = 'chatbot_model.model'
if os.path.exists(os.path.join(saved_model_path, 'saved_model.pb')):
    from tensorflow.keras.models import load_model as keras_load
    model = keras_load(saved_model_path)
    MODEL_TYPE = "SavedModel"
else:
    MODEL_TYPE = "Keras H5"


def clean_up_sentence(sentence):
    """Tokenize and lemmatize user input."""
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word) for word in sentence_words]
    return sentence_words


def bag_of_words(sentence):
    """Convert sentence to bag-of-words vector."""
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1
    return np.array(bag)


def predict_class(sentence):
    """Predict intent class from user sentence."""
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]), verbose=0)[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)

    return_list = []
    for r in results:
        return_list.append({
            'intent': classes[r[0]],
            'probability': str(r[1])
        })
    return return_list


def get_response(intents_list, intents_json):
    """Get response based on predicted intent."""
    if not intents_list:
        return "I'm sorry, I didn't understand that. Could you please rephrase?"

    tag = intents_list[0]['intent']
    list_of_intents = intents_json['intents']

    for i in list_of_intents:
        if i['tag'] == tag:
            result = random.choice(i['responses'])
            break
    else:
        result = "I'm sorry, I don't have a response for that intent."

    return result


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="MedBot - Healthcare Assistant",
        page_icon="🤖",
        layout="centered",
        initial_sidebar_state="expanded"
    )

    # Custom CSS
    st.markdown("""
    <style>
    .main {
        max-width: 800px;
        margin: 0 auto;
    }
    .stTextInput > div > div > input {
        font-size: 16px;
        padding: 10px;
    }
    .stButton > button {
        font-size: 16px;
        padding: 10px 24px;
    }
    .medbot-response {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .user-message {
        background-color: #dcffef;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    </style>
    """, unsafe_allow_html=True)

    # Header
    st.title("🤖 MedBot - Healthcare Assistant")
    st.markdown("*Intelligent symptom detection and medical FAQ chatbot*")
    st.markdown("---")

    # Initialize session state for chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    # Chat display area
    st.markdown("### Conversation")

    # Display chat history
    chat_container = st.container()
    with chat_container:
        for role, message in st.session_state.chat_history:
            if role == "user":
                st.markdown(f'<div class="user-message"><strong>You:</strong> {message}</div>',
                           unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="medbot-response"><strong>MedBot:</strong> {message}</div>',
                           unsafe_allow_html=True)

    # Input area
    st.markdown("---")
    col1, col2, col3 = st.columns([6, 1, 1])

    with col1:
        user_input = st.text_input("Type your message here...",
                                  placeholder="e.g., I have a fever and cough",
                                  key="user_input",
                                  label_visibility="collapsed")

    with col2:
        send_btn = st.button("Send", use_container_width=True)

    with col3:
        clear_btn = st.button("Clear", use_container_width=True)

    # Handle button clicks
    if send_btn and user_input.strip():
        # Add user message to chat history
        st.session_state.chat_history.append(("user", user_input.strip()))

        # Get bot response
        ints = predict_class(user_input.strip())
        resp = get_response(ints, intents)

        # Add bot response to chat history
        st.session_state.chat_history.append(("bot", resp))

        # Clear input
        st.session_state.user_input = ""

        st.rerun()

    if clear_btn:
        st.session_state.chat_history = []
        st.session_state.user_input = ""
        st.rerun()


if __name__ == "__main__":
    main()