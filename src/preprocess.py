import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Download required resources (first time only)
nltk.download('punkt')
nltk.download('stopwords')

# Load dataset
df = pd.read_csv("../dataset/imdb_dataset.csv")

stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()                      # Lowercasing
    tokens = word_tokenize(text)             # Tokenization
    tokens = [word for word in tokens
              if word.isalpha() and word not in stop_words]  # Stopword removal
    return " ".join(tokens)

# Apply preprocessing
df['clean_review'] = df['review'].apply(preprocess_text)

# Show before & after
print(df[['review', 'clean_review']].head())
