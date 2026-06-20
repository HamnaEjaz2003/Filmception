import pandas as pd
import json
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.preprocessing import MultiLabelBinarizer
import os

# Download necessary NLTK data
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

def parse_genres(genre_str):
    try:
        genres = json.loads(genre_str)
        return list(genres.values())
    except:
        return []

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    # Remove stopwords and digits
    tokens = [word for word in tokens if word not in stop_words and not word.isdigit()]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return ' '.join(tokens)

def main():
    print("Loading datasets...")
    # Setup paths relative to src
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    summaries_path = os.path.join(base_dir, 'data', 'plot_summaries.txt')
    metadata_path = os.path.join(base_dir, 'data', 'movie.metadata.tsv')
    output_path = os.path.join(base_dir, 'data', 'cleaned_dataset.csv')

    summaries = pd.read_csv(summaries_path, sep='\t', header=None, names=['Wikipedia_ID', 'Summary'])
    # Only need Wikipedia_ID, Title and Genres
    metadata = pd.read_csv(metadata_path, sep='\t', header=None, usecols=[0, 2, 8], names=['Wikipedia_ID', 'Title', 'Genres'])
    
    print("Parsing genres...")
    metadata['Genres_List'] = metadata['Genres'].apply(parse_genres)
    
    print("Merging datasets...")
    df = pd.merge(summaries, metadata[['Wikipedia_ID', 'Title', 'Genres_List']], on='Wikipedia_ID')
    
    # Drop rows with empty genres
    df = df[df['Genres_List'].map(len) > 0]
    
    # Convert list back to json string to save as csv cleanly
    df['Genres_JSON'] = df['Genres_List'].apply(json.dumps)
    
    print(f"Cleaning {len(df)} summaries. This may take a few minutes...")
    df['Cleaned_Summary'] = df['Summary'].apply(clean_text)
    
    print("Saving cleaned dataset...")
    df[['Wikipedia_ID', 'Title', 'Summary', 'Cleaned_Summary', 'Genres_JSON']].to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path} with {len(df)} records.")

if __name__ == "__main__":
    main()
