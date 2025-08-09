# predict_api.py
from flask import Flask, request, jsonify
import numpy as np
import pickle
import os
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Configuration
MODEL_PATH = 'next_word_model.h5'
TOKENIZER_PATH = 'tokenizer.pickle'
SEQUENCE_LENGTH = 5  # Should match what was used in training

def preprocess_text(text):
    """
    Preprocess text by:
    1. Converting to lowercase
    2. Removing special characters and keeping only alphanumeric and basic punctuation
    3. Normalizing whitespace
    """
    # Convert to lowercase
    text = text.lower()

    # Replace quotes with standard quotes
    text = text.replace('"', ' " ').replace('"', ' " ').replace(''', "'").replace(''', "'")

    # Add spaces around punctuation to treat them as separate tokens
    text = re.sub(r'([.,!?;:])', r' \1 ', text)

    # Remove other special characters
    text = re.sub(r'[^a-z0-9.,!?;:\'\s]', ' ', text)

    # Normalize whitespace (replace multiple spaces with single space)
    text = re.sub(r'\s+', ' ', text).strip()

    return text

class NextWordPredictor:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.sequence_length = SEQUENCE_LENGTH
        self.load_model_and_tokenizer()

    def load_model_and_tokenizer(self):
        """Load model and tokenizer from disk"""
        if not os.path.exists(MODEL_PATH):
            print(f"Warning: Model file {MODEL_PATH} not found")
            return False

        if not os.path.exists(TOKENIZER_PATH):
            print(f"Warning: Tokenizer file {TOKENIZER_PATH} not found")
            return False

        try:
            self.model = load_model(MODEL_PATH)
            with open(TOKENIZER_PATH, 'rb') as handle:
                self.tokenizer = pickle.load(handle)
            print("Model and tokenizer loaded successfully")
            return True
        except Exception as e:
            print(f"Error loading model or tokenizer: {str(e)}")
            return False

    def predict_next_word(self, text, num_predictions=3):
        """Predict the next word based on the input text"""
        if not self.model or not self.tokenizer:
            return {"error": "Model or tokenizer not loaded. Please train the model first."}

        # Preprocess the input text (same preprocessing as during training)
        text = preprocess_text(text)

        # Tokenize the input text
        words = text.split()

        # Take the last sequence_length words or pad if there are fewer
        if len(words) < self.sequence_length:
            sequence = [''] * (self.sequence_length - len(words)) + words
        else:
            sequence = words[-self.sequence_length:]

        # Convert to sequence
        sequence_text = ' '.join(sequence)
        token_sequence = self.tokenizer.texts_to_sequences([sequence_text])

        # Check if sequence is empty (meaning no words were recognized)
        if not token_sequence[0]:
            return [{"word": "the", "probability": 0.0, "note": "No recognized words in input"}]

        sequence = token_sequence[0]

        # Pad sequence
        sequence = pad_sequences([sequence], maxlen=self.sequence_length)

        # Predict
        predictions = self.model.predict(sequence)[0]

        # Get top N predictions
        top_indices = predictions.argsort()[-num_predictions:][::-1]

        # Convert indices to words
        result = []
        for idx in top_indices:
            for word, index in self.tokenizer.word_index.items():
                if index == idx:
                    result.append({"word": word, "probability": float(predictions[idx])})
                    break

        return result

# Initialize predictor
predictor = NextWordPredictor()

@app.route('/predict', methods=['POST'])
def predict():
    """Predict the next word based on the input text"""
    if not request.json or 'text' not in request.json:
        return jsonify({"error": "Please provide text data in the request body"}), 400

    text = request.json['text']
    num_predictions = request.json.get('num_predictions', 3)

    try:
        result = predictor.predict_next_word(text, num_predictions=num_predictions)
        return jsonify({"predictions": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/status', methods=['GET'])
def status():
    """Check if the model and tokenizer are loaded"""
    status = {
        "model_loaded": predictor.model is not None,
        "tokenizer_loaded": predictor.tokenizer is not None,
        "sequence_length": predictor.sequence_length
    }
    return jsonify(status)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
