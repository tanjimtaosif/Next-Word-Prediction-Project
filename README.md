# README.md

# Next Word Prediction with Machine Learning

A simple next word prediction system with separate components for training and prediction. This system uses LSTM neural networks to learn word patterns from your text data and predict the most likely next word in a sequence.

## Files

-   `train_model.py`: Script to train the model with your text data
-   `predict_api.py`: Flask REST API for making predictions using the trained model

## Setup

1. Install the required packages:

```bash
pip install numpy tensorflow flask pandas scikit-learn
```

## Training the Model

Use the training script with your own text data:

```bash
python train_model.py --file your_text_file.txt --epochs 20 --batch_size 128 --max_vocab 10000
```

Parameters:

-   `--file`: Path to your text file (required)
-   `--epochs`: Number of training epochs (default: 20)
-   `--batch_size`: Batch size for training (default: 128)
-   `--sequence_length`: Number of words to consider for context (default: 5)
-   `--max_vocab`: Maximum vocabulary size (default: 10000) - Reduce if memory errors occur

### Notes on Memory Usage

The model uses sparse categorical crossentropy instead of one-hot encoding to significantly reduce memory usage. This allows training with larger datasets on computers with limited RAM.

## Running the Prediction API

Start the prediction API service:

```bash
python predict_api.py
```

This will start a Flask server on port 5000.

## API Endpoints

### 1. Predict Next Words

**Endpoint**: `POST /predict`

**Request body**:

```json
{
    "text": "This is an example",
    "num_predictions": 3
}
```

**Response**:

```json
{
    "predictions": [
        {
            "word": "of",
            "probability": 0.3421
        },
        {
            "word": "sentence",
            "probability": 0.1234
        },
        {
            "word": "text",
            "probability": 0.0987
        }
    ]
}
```

### 2. Check API Status

**Endpoint**: `GET /status`

**Response**:

```json
{
    "model_loaded": true,
    "tokenizer_loaded": true,
    "sequence_length": 5
}
```

## How It Works

1. The system processes and tokenizes your text, separating punctuation and words
2. It limits vocabulary size to prevent memory issues during training
3. An LSTM neural network learns to predict the next word given a sequence
4. The trained model is saved to disk for future use
5. The prediction API loads the model and makes predictions based on input text

## CPU Training Tips

If training on a CPU (no GPU):

-   Start with a small number of epochs (5-10) to test
-   Use a larger batch size (128 or 256) to speed up training
-   Limit vocabulary size (5000-10000) to reduce memory usage
-   Expect training to take several hours for large datasets
