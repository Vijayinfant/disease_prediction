
import app
import json

# Force reload resources just in case, though app.py does it on import
app.load_resources()

symptoms = app.symptoms_list
print(f"First 5 symptoms: {symptoms[:5]}")

is_sorted = all(symptoms[i] <= symptoms[i+1] for i in range(len(symptoms)-1))
print(f"Symptoms are sorted: {is_sorted}")

if is_sorted:
    print("SUCCESS: Symptoms are sorted alphabetically.")
else:
    print("FAILURE: Symptoms are NOT sorted.")
