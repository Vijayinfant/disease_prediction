from flask import Flask, render_template, request, jsonify
import joblib
import json
import numpy as np
import os
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import shap
import zipfile
import speech_recognition as sr

# Initialize NLTK
nltk_data_dir = os.environ.get('NLTK_DATA', '/tmp/nltk_data')
os.makedirs(nltk_data_dir, exist_ok=True)
nltk.data.path.append(nltk_data_dir)

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
except (LookupError, zipfile.BadZipFile):
    print("NLTK data missing or corrupted. Downloading...")
    nltk.download('punkt', download_dir=nltk_data_dir, force=True)
    nltk.download('stopwords', download_dir=nltk_data_dir, force=True)
    nltk.download('punkt_tab', download_dir=nltk_data_dir, force=True)

app = Flask(__name__)

# Load Models and Symptoms
MODEL_PATHS = {
    'decision_tree': 'models/model_decision_tree.pkl',
    'knn': 'models/model_knn.pkl',
    'naive_bayes': 'models/model_naive_bayes.pkl',
    'random_forest': 'models/model_random_forest.pkl'
}
SYMPTOMS_PATH = 'models/symptoms.json'

models = {}
explainer = None
symptoms_list = []

# Enhanced Synonym Mapping
SYMPTOM_SYNONYMS = {
    # Skin & Surface
    "itch": "itching", "scratch": "itching", "rash": "skin_rash", "spots": "nodal_skin_eruptions",
    "shiver": "shivering", "chill": "chills", "cold": "chills",
    
    # Pain related
    "joint pain": "joint_pain", "knee pain": "knee_pain", "hip pain": "hip_joint_pain", 
    "stomach pain": "stomach_pain", "belly ache": "stomach_pain", "tummy hurting": "stomach_pain", "abdominal pain": "abdominal_pain",
    "headache": "headache", "head hurts": "headache",
    "back pain": "back_pain", "neck pain": "neck_pain",
    "muscle pain": "muscle_pain", "body pain": "muscle_pain",
    "chest pain": "chest_pain", "chest hurting": "chest_pain",
    
    # Digestion / Stomach
    "acidity": "acidity", "gas": "passage_of_gases", "fart": "passage_of_gases",
    "vomit": "vomiting", "puke": "vomiting", "throw up": "vomiting", "nausea": "nausea",
    "diarrhea": "diarrhoea", "loose motion": "diarrhoea", "runny poop": "diarrhoea",
    "constipation": "constipation", "hard stool": "constipation",
    "bloody stool": "bloody_stool", "blood in poop": "bloody_stool",
    
    # General / Systemic
    "fatigue": "fatigue", "tired": "fatigue", "weakness": "fatigue", "lethargy": "lethargy",
    "weight gain": "weight_gain", "weight loss": "weight_loss",
    "anxiety": "anxiety", "nervous": "anxiety", "stress": "anxiety",
    "mood swing": "mood_swings", "depressed": "depression", "sad": "depression",
    "sweat": "sweating", "dehydration": "dehydration", "thirsty": "dehydration",
    
    # Respiratory / ENT
    "cough": "cough", "phlegm": "phlegm", "sputum": "phlegm",
    "sneeze": "continuous_sneezing", "runny nose": "runny_nose",
    "breathless": "breathlessness", "short of breath": "breathlessness", "cant breathe": "breathlessness",
    "throat irritation": "throat_irritation", "sore throat": "throat_irritation",
    "dizzy": "dizziness", "spinning": "spinning_movements",
    
    # Fever
    "fever": "high_fever", "high temp": "high_fever", "temperature": "high_fever",
    "mild fever": "mild_fever",
    
    # Urine
    "dark urine": "dark_urine", "yellow urine": "yellow_urine", "blood in urine": "dark_urine",
    "burning pee": "burning_micturition", "pain while peeing": "burning_micturition",
    
    # Eyes
    "blurry vision": "blurred_and_distorted_vision", "cant see clearly": "blurred_and_distorted_vision",
    "red eyes": "redness_of_eyes",
    
    # Others
    "swollen": "swollen_legs", # General fallback if just swollen
    "swollen legs": "swollen_legs", "swollen glands": "swelled_lymph_nodes",
    "appetite": "loss_of_appetite", "not hungry": "loss_of_appetite",
    "hungry": "excessive_hunger", "starving": "excessive_hunger"
}

def load_resources():
    global models, symptoms_list, explainer
    
    # Load all 4 models
    for model_name, model_path in MODEL_PATHS.items():
        if os.path.exists(model_path):
            models[model_name] = joblib.load(model_path)
            print(f"{model_name} model loaded.")
        else:
            print(f"Model file not found: {model_path}")
    
    # Initialize SHAP Explainer with Random Forest
    if 'random_forest' in models:
        try:
            explainer = shap.TreeExplainer(models['random_forest'])
            print("SHAP Explainer initialized.")
        except Exception as e:
            print(f"Error initializing SHAP: {e}")
            
    if os.path.exists(SYMPTOMS_PATH):
        with open(SYMPTOMS_PATH, 'r') as f:
            symptoms_list = json.load(f)
            # symptoms_list.sort() # Removed sort to match training data order
        print("Symptoms loaded.")
    else:
        print("Symptoms file not found.")

load_resources()

def extract_symptoms_from_text(text):
    """
    Extracts symptoms from free text using simple NLP matching.
    """
    text = text.lower()
    # Basic cleaning
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [w for w in tokens if w not in stop_words]
    
    found_symptoms = []
    
    # 1. Check for multi-word symptoms first (exact substring match)
    for symptom in symptoms_list:
        readable_symptom = symptom.replace('_', ' ')
        if readable_symptom in text:
            found_symptoms.append(symptom)
            
    # 2. Check for Synonyms
    for phrase, mapped_symptom in SYMPTOM_SYNONYMS.items():
        if phrase in text:
            found_symptoms.append(mapped_symptom)
            
    # 3. Basic word overlap (fallback for exact single word matches)
    for word in filtered_tokens:
        if word in symptoms_list:
            found_symptoms.append(word)
    
    return list(set(found_symptoms))

@app.route('/')
def index():
    return render_template('index.html', symptoms=sorted(symptoms_list))

@app.route('/predict', methods=['POST'])
def predict():
    if not models:
        return jsonify({'error': 'Models not loaded'}), 500
        
    data = request.json
    selected_symptoms = data.get('symptoms', [])
    text_input = data.get('text_symptoms', '')
    profile = data.get('profile', {}) # Age, Gender, etc. (For display/logging)
    
    # 1. NLP: Extract symptoms from text if provided
    if text_input:
        extracted = extract_symptoms_from_text(text_input)
        # Combine user selections and extracted symptoms (unique)
        selected_symptoms = list(set(selected_symptoms + extracted))
    
    if not selected_symptoms:
        return jsonify({'error': 'No symptoms selected or detected.'}), 400
    
    # Create input vector
    input_vector = np.zeros(len(symptoms_list))
    
    for symptom in selected_symptoms:
        if symptom in symptoms_list:
            index = symptoms_list.index(symptom)
            input_vector[index] = 1
            
    # Convert to DataFrame to silence warnings and help SHAP
    import pandas as pd
    input_df = pd.DataFrame([input_vector], columns=symptoms_list)

    # Get predictions from all 4 models
    predictions = {}
    confidences = {}
    
    for model_name, model in models.items():
        pred = model.predict(input_df)[0]
        predictions[model_name] = pred
        
        # Get confidence/probability if supported
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(input_df)[0]
            confidences[model_name] = max(probs) * 100
        else:
            confidences[model_name] = 0
    
    # Ensemble voting: get the most common prediction, tie-break by confidence sum
    from collections import Counter
    votes = Counter(predictions.values())
    
    disease_conf_sum = {}
    for mod_name, pred in predictions.items():
        disease_conf_sum[pred] = disease_conf_sum.get(pred, 0) + confidences[mod_name]
        
    sorted_votes = sorted(votes.items(), key=lambda x: (x[1], disease_conf_sum[x[0]]), reverse=True)
    ensemble_prediction = sorted_votes[0][0]
    ensemble_confidence = (sorted_votes[0][1] / len(predictions)) * 100
        
    # 2. Explainability (SHAP) - using Random Forest
    explanation = []
    if 'random_forest' in models and explainer:
        try:
            # Calculate SHAP values for this instance
            shap_values = explainer.shap_values(input_df)
            
            # For classification, shap_values is a list of arrays (one for each class)
            class_idx = list(models['random_forest'].classes_).index(ensemble_prediction)
            
            if isinstance(shap_values, list):
                instance_shap = shap_values[class_idx][0]
            else:
                instance_shap = shap_values[0]

            # Get indices of top contributing features
            top_indices = np.argsort(instance_shap)[::-1]
            
            for idx in top_indices:
                val = instance_shap[idx]
                
                # Robustly convert to float (handles 1-element arrays)
                try:
                    val = float(val)
                except:
                    val = 0.0
                    
                if val > 0.01: # Threshold for relevance
                    symptom_name = symptoms_list[idx]
                    # Check input using dataframe
                    if input_df.iloc[0, idx] == 1:
                        explanation.append({
                            'symptom': symptom_name.replace('_', ' '),
                            'contribution': val 
                        })
                    if len(explanation) >= 3:
                        break
                        
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"SHAP Error: {e}")
            explanation = [{"symptom": "Error generating explanation", "contribution": 0}]

    # Load Disease Info
    disease_info = {}
    if os.path.exists('data/disease_info.json'):
        with open('data/disease_info.json', 'r') as f:
            disease_info = json.load(f)

    # Get details for the predicted disease
    details = disease_info.get(ensemble_prediction, {
        "description": "Description not available.",
        "cures": ["Please consult a doctor for advice."]
    })

    return jsonify({
        'disease': ensemble_prediction,
        'confidence': f"{ensemble_confidence:.2f}%",
        'ensemble_votes': dict(votes),
        'all_predictions': predictions,
        'all_confidences': {k: f"{v:.2f}%" for k, v in confidences.items()},
        'final_symptoms': selected_symptoms,
        'explanation': explanation,
        'profile_received': profile,
        'details': details
    })

@app.route('/listen_and_transcribe', methods=['POST'])
def listen_and_transcribe():
    try:
        # Expecting raw Int16 PCM audio data
        audio_data_bytes = request.data
        sample_rate = int(request.headers.get('X-Sample-Rate', 44100))
        
        if not audio_data_bytes:
            return jsonify({'error': 'No audio data received'}), 400

        # Create AudioData object directly from bytes
        # 2 bytes sample width = 16-bit
        audio = sr.AudioData(audio_data_bytes, sample_rate, 2)
            
        print(f"Recognizing (Sample Rate: {sample_rate}, Bytes: {len(audio_data_bytes)})...")
        text = sr.Recognizer().recognize_google(audio)
        print(f"Transcribed: {text}")
        return jsonify({'text': text})
        
    except sr.UnknownValueError:
        return jsonify({'error': "Could not understand audio"}), 400
    except sr.RequestError as e:
        return jsonify({'error': f"Could not request results; {e}"}), 500
    except Exception as e:
        print(f"Detail error: {e}")
        return jsonify({'error': f"Processing error: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=False)
