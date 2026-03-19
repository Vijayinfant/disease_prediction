import requests
import json

url = 'http://127.0.0.1:5000/predict'

# Test case: Flu-like symptoms
data = {
    'symptoms': ['chills', 'vomiting', 'high_fever', 'headache', 'nausea']
}

try:
    response = requests.post(url, json=data)
    print("Status Code:", response.status_code)
    print("Response:", response.json())
except Exception as e:
    print("Error:", e)
