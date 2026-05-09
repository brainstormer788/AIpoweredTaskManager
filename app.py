import pandas as pd
import numpy as np
import joblib
import os
import sys
from sentence_transformers import SentenceTransformer

# Import custom modules
import importlib
nlp_module = importlib.import_module('2_nlp_preprocessing')
preprocess_text = nlp_module.preprocess_text

wb_module = importlib.import_module('5_workload_balancer')
assign_task = wb_module.assign_task

# Mock Workload DB (in reality, fetched via API/DB)
WORKLOAD_DB = {
    'Alice (Backend)': {'load': 3, 'specialty': 'Bug'},
    'Bob (Frontend)': {'load': 1, 'specialty': 'Feature'},
    'Charlie (TechWriter)': {'load': 0, 'specialty': 'Documentation'},
    'Diana (DevOps)': {'load': 4, 'specialty': 'Refactor'}
}

def load_models():
    """ Load the trained classifiers and Sentence-BERT """
    try:
        print("Loading Sentence-BERT model (this may take a few seconds)...")
        # Load the same lightweight embedding model used during training
        sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
        cat_model = joblib.load('category_model_bert.pkl')
        pri_model = joblib.load('priority_model_bert.pkl')
        cat_columns = joblib.load('category_columns_bert.pkl')
        return sbert_model, cat_model, pri_model, cat_columns
    except FileNotFoundError:
        print("Models not found! Please run steps 1 to 4 sequentially.")
        sys.exit(1)

def process_new_task(raw_description, models):
    sbert_model, cat_model, pri_model, cat_columns = models
    
    # 1. NLP Preprocessing
    cleaned_desc = preprocess_text(raw_description)
    print(f"-> [NLP] Cleaned text: '{cleaned_desc}'")
    
    # 2. Vectorization (Sentence-BERT)
    X_bert = sbert_model.encode([cleaned_desc])
    
    # 3. Category Prediction (SVM)
    predicted_category = cat_model.predict(X_bert)[0]
    print(f"-> [Task Classifier] Predicted Category: {predicted_category}")
    
    # 4. Priority Prediction (Random Forest)
    # Construct the category dummy variables to match training feature shapes
    cat_df = pd.DataFrame(columns=cat_columns)
    cat_df.loc[0] = 0 # initialize with zeros
    if predicted_category in cat_df.columns:
        cat_df.loc[0, predicted_category] = 1
        
    X_combined = np.hstack((X_bert, cat_df.values))
    predicted_priority = pri_model.predict(X_combined)[0]
    print(f"-> [Priority Predictor] Predicted Priority: {predicted_priority}")
    
    # 5. Workload Balancing & Assignment
    assigned_user = assign_task(predicted_category, predicted_priority, WORKLOAD_DB)
    # Simulate DB update so subsequent tasks reflect accurate load
    WORKLOAD_DB[assigned_user]['load'] += 1
    print(f"-> [Workload Balancer] Task assigned to: {assigned_user} (Current load updated to: {WORKLOAD_DB[assigned_user]['load']})")

    return predicted_category, predicted_priority, assigned_user

if __name__ == "__main__":
    print("="*50)
    print("AI-Powered Task Management System (Powered by Sentence-BERT)")
    print("="*50)
    
    models = load_models()
    
    while True:
        try:
           print("\n----------------------------------------")
           user_input = input("Enter a task description (or 'quit' / 'exit'):\n> ")
           if user_input.lower() in ['quit', 'exit', 'q']:
               break
           
           if not user_input.strip():
               continue
               
           process_new_task(user_input, models)
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
