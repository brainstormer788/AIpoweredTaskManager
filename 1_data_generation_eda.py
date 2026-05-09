import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
import os

def generate_synthetic_data(num_samples=1000):
    categories = ['Bug', 'Feature', 'Documentation', 'Refactor']
    priorities = ['High', 'Medium', 'Low']
    
    # Vocabulary mapping for somewhat realistic descriptions
    vocab = {
        'Bug': ['fix', 'null pointer', 'crash', 'exception', 'error', 'fails', 'memory leak', 'timeout', 'bug'],
        'Feature': ['implement', 'add', 'create', 'support', 'dashboard', 'api', 'new', 'enable', 'user profile'],
        'Documentation': ['update', 'readme', 'write', 'document', 'api docs', 'tutorial', 'guide', 'explain'],
        'Refactor': ['clean', 'optimize', 'migrate', 'restructure', 'legacy code', 'performance', 'improve', 'modularize']
    }
    
    data = []
    for _ in range(num_samples):
        cat = random.choice(categories)
        words = random.sample(vocab[cat], k=random.randint(2, 4))
        
        # Add some random generic words to make it messy
        filler = ['the', 'in', 'system', 'for', 'module', 'when', 'user', 'clicks']
        desc_words = words + random.sample(filler, k=random.randint(1, 3))
        random.shuffle(desc_words)
        
        description = " ".join(desc_words).capitalize() + "."
        
        # Heuristics: Bugs are more often High priority. Docs are usually Low/Medium.
        if cat == 'Bug':
            priority = np.random.choice(priorities, p=[0.6, 0.3, 0.1])
        elif cat == 'Documentation':
            priority = np.random.choice(priorities, p=[0.05, 0.45, 0.5])
        else:
            priority = random.choice(priorities)
            
        deadline_days = random.randint(1, 30)
        
        data.append({
            'Description': description,
            'Category': cat,
            'Priority': priority,
            'Deadline_Days': deadline_days
        })
        
    df = pd.DataFrame(data)
    df.to_csv('tasks_dataset.csv', index=False)
    print(f"Generated {num_samples} samples and saved to 'tasks_dataset.csv'")
    return df

def perform_eda(df):
    print("\n--- Exploratory Data Analysis ---")
    print(df.head())
    print("\nMissing values:\n", df.isnull().sum())
    print("\nCategory Distribution:\n", df['Category'].value_counts())
    
    # Plotting Category Distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='Category', palette='viridis', order=df['Category'].value_counts().index)
    plt.title('Distribution of Task Categories')
    plt.savefig('eda_categories.png')
    print("Saved 'eda_categories.png'")
    
    # Plotting Priority by Category
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x='Category', hue='Priority', palette='magma')
    plt.title('Priority Distribution across Categories')
    plt.savefig('eda_priority.png')
    print("Saved 'eda_priority.png'")

if __name__ == "__main__":
    print("Step 1: Data Collection & Generation")
    df = generate_synthetic_data(1000)
    perform_eda(df)
