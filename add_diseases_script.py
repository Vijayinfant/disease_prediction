import pandas as pd
import json
import os

# Define new diseases and their symptoms
new_diseases = {
    "COVID-19": {
        "symptoms": ["high_fever", "cough", "loss_of_smell", "loss_of_taste", "sore_throat", "breathlessness", "fatigue", "headache", "congestion", "chest_pain"],
        "description": "COVID-19 is an infectious disease caused by the SARS-CoV-2 virus. Most people infected with the virus will experience mild to moderate respiratory illness.",
        "cures": [
            "Isolate yourself",
            "Monitor oxygen levels",
            "Rest and hydration",
            "Seek medical attention if breathing is difficult"
        ]
    },
    "Anemia": {
        "symptoms": ["fatigue", "yellowish_skin", "dizziness", "weakness_in_limbs", "brittle_nails", "palpitations", "cold_hands_and_feets"],
        "description": "Anemia is a condition in which you lack enough healthy red blood cells to carry adequate oxygen to your body's tissues.",
        "cures": [
            "Iron supplements",
            "Vitamin B12 supplements",
            "Diet rich in green leafy vegetables",
            "Treat underlying cause"
        ]
    }
}

DATA_DIR = 'data'
TRAINING_FILE = os.path.join(DATA_DIR, 'Training.csv')
TESTING_FILE = os.path.join(DATA_DIR, 'Testing.csv')
JSON_FILE = os.path.join(DATA_DIR, 'disease_info.json')

def update_csv(file_path, disease_name, symptom_list, samples=1):
    try:
        df = pd.read_csv(file_path)
        existing_columns = df.columns.tolist()[:-1] # Exclude prognosis
        
        # Create a template row with 0s
        new_row = {col: 0 for col in existing_columns}
        
        # Set active symptoms to 1
        for sym in symptom_list:
            if sym in new_row:
                new_row[sym] = 1
            else:
                print(f"Warning: Symptom '{sym}' not found in dataset columns.")
        
        new_row['prognosis'] = disease_name
        
        # Add multiple samples
        rows_to_add = [new_row] * samples
        new_df = pd.DataFrame(rows_to_add)
        
        # Append to existing
        updated_df = pd.concat([df, new_df], ignore_index=True)
        updated_df.to_csv(file_path, index=False)
        print(f"Added {samples} samples of {disease_name} to {file_path}")
        
    except Exception as e:
        print(f"Error updating {file_path}: {e}")

def update_json():
    try:
        with open(JSON_FILE, 'r') as f:
            data = json.load(f)
            
        for disease, info in new_diseases.items():
            data[disease] = {
                "description": info['description'],
                "cures": info['cures']
            }
            
        with open(JSON_FILE, 'w') as f:
            json.dump(data, f, indent=4)
        print("Updated disease_info.json")
        
    except Exception as e:
        print(f"Error updating JSON: {e}")

if __name__ == "__main__":
    print("Starting data expansion...")
    
    for disease, info in new_diseases.items():
        # Add 50 samples to Training
        update_csv(TRAINING_FILE, disease, info['symptoms'], samples=50)
        # Add 1 sample to Testing
        update_csv(TESTING_FILE, disease, info['symptoms'], samples=1)
        
    update_json()
    print("Data expansion complete.")
