import pandas as pd
import os

DATA_DIR = 'data'
TRAINING_FILE = os.path.join(DATA_DIR, 'Training.csv')
TESTING_FILE = os.path.join(DATA_DIR, 'Testing.csv')

NEW_COLUMNS = ['loss_of_taste', 'sore_throat']

def add_columns(file_path):
    try:
        df = pd.read_csv(file_path)
        
        # Get list of cols
        cols = df.columns.tolist()
        
        # We need to insert before 'prognosis' (last column)
        prognosis_col = df['prognosis']
        df_dropped = df.drop(columns=['prognosis'])
        
        for col in NEW_COLUMNS:
            if col not in df_dropped.columns:
                df_dropped[col] = 0
                print(f"Added column '{col}' to {file_path}")
            else:
                print(f"Column '{col}' already exists in {file_path}")
                
        # Re-add prognosis at the end
        df_dropped['prognosis'] = prognosis_col
        
        df_dropped.to_csv(file_path, index=False)
        print(f"Saved updated {file_path}")
        
    except Exception as e:
        print(f"Error updating {file_path}: {e}")

if __name__ == "__main__":
    print("Adding new columns...")
    add_columns(TRAINING_FILE)
    add_columns(TESTING_FILE)
    print("Done.")
