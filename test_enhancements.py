import json
from app import app, extract_symptoms_from_text

# Simple test helpers
class MockClient:
    def __init__(self, app):
        self.client = app.test_client()
        
    def post(self, url, data, content_type):
        return self.client.post(url, data=data, content_type=content_type)

def test_nlp_extraction():
    # Test 1: Exact match with replacements
    text = "I have a skin rash and itching"
    extracted = extract_symptoms_from_text(text)
    print(f"\nText: '{text}' -> Extracted: {extracted}")
    assert 'skin_rash' in extracted
    assert 'itching' in extracted

    # Test 2: Case insensitivity
    text = "I am VOMITING"
    extracted = extract_symptoms_from_text(text)
    print(f"Text: '{text}' -> Extracted: {extracted}")
    assert 'vomiting' in extracted

    # Test 3: No match
    text = "I feel happy"
    extracted = extract_symptoms_from_text(text)
    print(f"Text: '{text}' -> Extracted: {extracted}")
    assert extracted == []

def test_prediction_api(client):
    # Payload with profile and text symptoms
    payload = {
        "text_symptoms": "itching skin_rash",
        "profile": {
            "age": "25",
            "gender": "Male",
            "bmi": "22.5"
        }
    }
    
    response = client.post('/predict', 
                           data=json.dumps(payload),
                           content_type='application/json')
    
    data = response.get_json()
    print("\nAPI Response Keys:", data.keys())
    print("Explanation:", json.dumps(data.get('explanation', []), indent=2))
    
    assert response.status_code == 200
    assert 'disease' in data
    assert 'explanation' in data
    assert 'profile_received' in data
    assert data['profile_received']['age'] == "25"
    
    # Check if explanation contains symptom contributions
    explanations = data.get('explanation')
    assert isinstance(explanations, list)
    if explanations:
        assert 'symptom' in explanations[0]
        assert 'contribution' in explanations[0]

    print("\nAll Tests Passed!")

if __name__ == "__main__":
    print("Running NLP Tests...")
    test_nlp_extraction()
    print("\nRunning API Tests...")
    app.config['TESTING'] = True
    client = MockClient(app)
    test_prediction_api(client)
    print("\nAll Tests Passed!")
