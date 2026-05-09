import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import os

# Download required NLTK data when running the script
def setup_nltk():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords')
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet')

def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    # Lowercase
    text = str(text).lower()
    # Remove punctuation & special characters
    text = re.sub(r'[^\w\s]', '', text)
    # Tokenization (split by space)
    tokens = text.split()
    # Remove stopwords and lemmatize
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    
    return " ".join(cleaned_tokens)

if __name__ == "__main__":
    print("Step 2: NLP Preprocessing")
    setup_nltk()
    
    if not os.path.exists('tasks_dataset.csv'):
        print("Please run 1_data_generation_eda.py first to create tasks_dataset.csv")
    else:
        df = pd.read_csv('tasks_dataset.csv')
        print("Original descriptions sample:")
        print(df['Description'].head(3))
        
        # Apply preprocessing
        df['Cleaned_Description'] = df['Description'].apply(preprocess_text)
        
        print("\nCleaned descriptions sample:")
        print(df['Cleaned_Description'].head(3))
        
        # Save cleaned data
        df.to_csv('cleaned_tasks.csv', index=False)
        print("\nCleaned dataset saved to 'cleaned_tasks.csv'")
