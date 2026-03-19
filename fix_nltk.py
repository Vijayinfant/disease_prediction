import nltk
import shutil
import os

# Force download
print("Force downloading NLTK data...")
try:
    nltk.download('punkt', force=True)
    nltk.download('stopwords', force=True)
    nltk.download('punkt_tab', force=True)
    print("Download complete.")
except Exception as e:
    print(f"Error: {e}")
