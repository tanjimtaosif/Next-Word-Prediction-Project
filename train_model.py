# train_model.py
import numpy as np
import pickle
import os
import re
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.utils import to_categorical

# Configuration
MODEL_PATH = 'next_word_model.h5'
TOKENIZER_PATH = 'tokenizer.pickle'
SEQUENCE_LENGTH = 5  # Number of previous words to consider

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

def train_model(text_data, epochs=50, batch_size=64, sequence_length=SEQUENCE_LENGTH, max_vocab_size=10000):
    """
    Train a next word prediction model using the provided text data

    Parameters:
    - text_data: String containing the text corpus to train on
    - epochs: Number of training epochs
    - batch_size: Batch size for training
    - sequence_length: Number of previous words to use for prediction
    - max_vocab_size: Maximum vocabulary size to use (prevents memory issues)

    Returns:
    - Dictionary with training statistics
    """
    # Preprocess the text data
    text_data = preprocess_text(text_data)

    # Create and fit tokenizer (with custom filters to keep basic punctuation)
    # Limit vocabulary size to prevent memory issues
    tokenizer = Tokenizer(lower=True, filters='#$%&*+-<=>@[\\]^_`{|}~\t\n', num_words=max_vocab_size)
    tokenizer.fit_on_texts([text_data])

    # Save tokenizer
    with open(TOKENIZER_PATH, 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # Total number of words in the dataset (limited to max_vocab_size)
    total_words = min(len(tokenizer.word_index) + 1, max_vocab_size)
    print(f"Total unique words (limited to max_vocab_size): {total_words}")

    # Create input sequences
    input_sequences = []
    words = text_data.split()
    print(f"Total words in corpus: {len(words)}")

    for i in range(sequence_length, len(words)):
        sequence = words[i-sequence_length:i]
        input_sequences.append(' '.join(sequence))

    print(f"Total sequences created: {len(input_sequences)}")

    # Create predictors and label
    X = tokenizer.texts_to_sequences(input_sequences)
    X = pad_sequences(X, maxlen=sequence_length)

    # The next word is the label
    y = []
    for i in range(sequence_length, len(words)):
        word = words[i].lower()  # Convert to lowercase to match tokenizer
        if word in tokenizer.word_index and tokenizer.word_index[word] < max_vocab_size:
            y.append(tokenizer.word_index[word])
        else:
            # Out of vocabulary or beyond max_vocab_size
            print(f"Warning: Word '{word}' not in limited vocabulary, skipping sequence")
            # Remove the corresponding X entry as well
            X = np.delete(X, len(y), axis=0)
            continue

    y = np.array(y)

    # Create the model
    model = Sequential()
    model.add(Embedding(total_words, 100, input_length=sequence_length))
    model.add(LSTM(150, return_sequences=True))
    model.add(LSTM(100))
    model.add(Dense(total_words, activation='softmax'))

    # Compile model (using sparse_categorical_crossentropy to avoid one-hot encoding)
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.summary()

    # Model checkpoint to save the best model
    checkpoint = ModelCheckpoint(MODEL_PATH, monitor='loss', verbose=1, save_best_only=True)

    # Train the model
    history = model.fit(X, y, epochs=epochs, batch_size=batch_size, callbacks=[checkpoint])

    # Save the final model
    model.save(MODEL_PATH)

    return {
        "message": "Model trained successfully",
        "vocab_size": total_words,
        "training_samples": len(X),
        "final_accuracy": float(history.history['accuracy'][-1]),
        "final_loss": float(history.history['loss'][-1])
    }

if __name__ == "__main__":
    # Example usage
    import argparse

    parser = argparse.ArgumentParser(description='Train a next word prediction model')
    parser.add_argument('--file', type=str, required=True, help='Path to text file for training')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size for training')
    parser.add_argument('--sequence_length', type=int, default=SEQUENCE_LENGTH,
                        help='Number of previous words to use for prediction')
    parser.add_argument('--max_vocab', type=int, default=10000,
                        help='Maximum vocabulary size (to prevent memory issues)')

    args = parser.parse_args()

    # Load training data
    with open(args.file, 'r', encoding='utf-8') as f:
        text_data = f.read()

    # Train model
    import time
    start_time = time.time()

    result = train_model(
        text_data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        max_vocab_size=args.max_vocab
    )

    training_time = time.time() - start_time

    print("\nTraining completed with the following results:")
    for key, value in result.items():
        print(f"{key}: {value}")

    print(f"\nTotal training time: {training_time:.2f} seconds ({training_time/60:.2f} minutes)")
