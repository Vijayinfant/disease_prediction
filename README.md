# Symptoms Based Disease Prediction System

A machine learning application that predicts potential diseases based on user symptoms. Features a Flask backend and a modern vanilla JS/CSS frontend.

## Features
- **Machine Learning Models**: Uses Random Forest (and others trained) for accurate prediction.
- **Symptom Search**: Easily find symptoms from a comprehensive list.
- **Confidence Score**: Shows the probability of the predicted disease.
- **Responsive Design**: Works on desktop and mobile.

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Train Models**:
    Run the training script to generate the models and symptom list.
    ```bash
    python train_models.py
    ```

3.  **Run Application**:
    Start the Flask server.
    ```bash
    python app.py
    ```

4.  **Usage**:
    Open your browser and navigate to `http://127.0.0.1:5000`. Select your symptoms and click "Analyze Symptoms".

## Dataset
Data is sourced from [Parth Sompura's Repository](https://github.com/parthsompura/Disease-prediction-using-Machine-Learning).
