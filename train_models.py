import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os
import json

# Create models directory
if not os.path.exists('models'):
    os.makedirs('models')

# Load Data
print("Loading data...")
try:
    df_train = pd.read_csv('data/Training.csv')
    df_test = pd.read_csv('data/Testing.csv')
except FileNotFoundError:
    print("Error: Dataset files not found in 'data/' directory.")
    exit(1)

# Preprocessing
X_train = df_train.iloc[:, :-1]
y_train = df_train.iloc[:, -1]
X_test = df_test.iloc[:, :-1]
y_test = df_test.iloc[:, -1]

# Save feature names (symptoms)
symptoms = X_train.columns.tolist()
with open('models/symptoms.json', 'w') as f:
    json.dump(symptoms, f)
print("Saved symptoms list to models/symptoms.json")

# Dictionary to store models
models = {
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100)
}

print("\nTraining and Evaluating Models:")
print("-" * 30)

for name, model in models.items():
    # Train
    model.fit(X_train, y_train)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Evaluate
    acc = accuracy_score(y_test, y_pred)
    
    print(f"{name}: {acc * 100:.2f}%")
    
    # Save model
    filename = f"models/model_{name.lower().replace(' ', '_')}.pkl"
    joblib.dump(model, filename)
    print(f"Saved {name} model to {filename}")

print("-" * 30)
print("Training Complete.")
