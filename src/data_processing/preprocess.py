import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text = text.split()
    text = [word for word in text if word not in STOPWORDS]
    return " ".join(text)

def load_and_preprocess(file_path):

    df = pd.read_csv("dataset/raw/supermarket_sales.csv")

    # Create text column from Product line
    if 'Product_Line' in df.columns:
        df['clean_text'] = df['Product_Line'].apply(clean_text)
    else:
        raise ValueError(
            "Column 'Product_Line' not found in dataset"
        )
    print(df.columns.tolist())

    # Create sentiment labels
    if 'Rating' in df.columns:
        df['sentiment'] = df['Rating'].apply(
            lambda x: 1 if x >= 7 else 0
        )
    else:
        raise ValueError(
            "Column 'Rating' not found in dataset"
        )

    return df[['clean_text', 'sentiment']]