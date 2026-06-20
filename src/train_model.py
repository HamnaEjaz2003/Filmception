import pandas as pd
import json
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report

def main():
    print("Loading cleaned dataset...")
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, 'data', 'cleaned_dataset.csv')
    models_dir = os.path.join(base_dir, 'models')
    
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    df = pd.read_csv(dataset_path)
    
    # Drop NaNs just in case
    df = df.dropna(subset=['Cleaned_Summary', 'Genres_JSON'])

    print("Parsing genres...")
    df['Genres_List'] = df['Genres_JSON'].apply(json.loads)

    print("Transforming genres...")
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(df['Genres_List'])
    
    # Save MLB
    mlb_path = os.path.join(models_dir, 'mlb.pkl')
    joblib.dump(mlb, mlb_path)
    print(f"MultiLabelBinarizer saved to {mlb_path}")

    # Vectorize text
    print("Vectorizing text using TF-IDF...")
    tfidf = TfidfVectorizer(max_features=5000)
    X = tfidf.fit_transform(df['Cleaned_Summary'])
    
    # Save TF-IDF
    tfidf_path = os.path.join(models_dir, 'tfidf.pkl')
    joblib.dump(tfidf, tfidf_path)
    print(f"TF-IDF vectorizer saved to {tfidf_path}")

    print("Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training model (LogisticRegression with OneVsRestClassifier)...")
    model = OneVsRestClassifier(LogisticRegression(solver='liblinear'))
    model.fit(X_train, y_train)

    # Save Model
    model_path = os.path.join(models_dir, 'genre_classifier.pkl')
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    # Generate and print classification report (ignoring zero_division warnings for sparse labels)
    report = classification_report(y_test, y_pred, target_names=mlb.classes_, zero_division=0)
    print("\nClassification Report:\n")
    print(report)
    
    # Save the report
    report_path = os.path.join(base_dir, 'models', 'classification_report.txt')
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Classification report saved to {report_path}")

if __name__ == "__main__":
    main()
