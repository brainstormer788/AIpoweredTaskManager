import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def train_priority_predictor():
    print("Step 4: Priority Prediction Model (with Sentence-BERT)")
    if not os.path.exists('cleaned_tasks.csv'):
        print("Error: cleaned_tasks.csv not found.")
        return

    df = pd.read_csv('cleaned_tasks.csv')
    df = df.dropna(subset=['Cleaned_Description'])
    
    # Generate BERT embeddings
    print("Loading Sentence-BERT Model...")
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("Encoding text into BERT embeddings...")
    X_bert = sbert_model.encode(df['Cleaned_Description'].tolist(), show_progress_bar=True)
    
    # Convert 'Category' into categorical numerical representations using get_dummies
    X_cat = pd.get_dummies(df['Category']).values
    
    # Combine BERT features and Category features
    X = np.hstack((X_bert, X_cat))
    y = df['Priority']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Applying GridSearchCV for hyperparameter tuning...")
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [None, 10, 20]
    }
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=3, n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    
    print(f"\nBest Parameters: {grid_search.best_params_}")
    
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    
    print(f"\nRandom Forest Priority Model Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    joblib.dump(best_model, 'priority_model_bert.pkl')
    category_columns = pd.get_dummies(df['Category']).columns.tolist()
    joblib.dump(category_columns, 'category_columns_bert.pkl')
    print("Saved 'priority_model_bert.pkl' and 'category_columns_bert.pkl'")

if __name__ == "__main__":
    train_priority_predictor()
