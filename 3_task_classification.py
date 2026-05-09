import pandas as pd
from sklearn.model_selection import train_test_split
from sentence_transformers import SentenceTransformer
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

def train_category_classifier():
    print("Step 3: Task Classification (Sentence-BERT Feature Extraction)")
    if not os.path.exists('cleaned_tasks.csv'):
        print("Error: cleaned_tasks.csv not found. Run previous steps first.")
        return

    df = pd.read_csv('cleaned_tasks.csv')
    df = df.dropna(subset=['Cleaned_Description']) # fail safety

    # 1. Feature Extraction using Sentence-BERT
    print("Loading Sentence-BERT Model 'all-MiniLM-L6-v2'...")
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2') 
    
    print("Encoding text into BERT embeddings (this may take a moment)...")
    X = sbert_model.encode(df['Cleaned_Description'].tolist(), show_progress_bar=True)
    y = df['Category']

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("\nTraining SVM Model on BERT embeddings...")
    svm_model = SVC(kernel='linear', probability=True)
    svm_model.fit(X_train, y_train)
    svm_preds = svm_model.predict(X_test)
    print(f"SVM Accuracy: {accuracy_score(y_test, svm_preds):.4f}")
    
    print("\nClassification Report (SVM):")
    print(classification_report(y_test, svm_preds))

    # We do not need to save the SentenceTransformer object itself like we did TF-IDF, 
    # because we can simply reinstantiate it by its model name in app.py.
    joblib.dump(svm_model, 'category_model_bert.pkl')
    print("Saved 'category_model_bert.pkl'")

if __name__ == "__main__":
    train_category_classifier()
