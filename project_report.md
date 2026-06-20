# Filmception: AI Movie Plot Analyzer & Translator
**Semester Project Report - Artificial Intelligence – Spring 2025**

## 1. Project Overview
The "Filmception" project is a sophisticated AI-powered web application designed to analyze movie plot summaries, predict multiple possible genres using natural language processing (NLP) and machine learning (ML), and provide translated audio summaries in Arabic, Urdu, and Korean.

## 2. Dataset and Preprocessing
We utilized the CMU Movie Summary Corpus containing:
- `plot_summaries.txt`: Raw movie plot summaries.
- `movie.metadata.tsv`: Metadata including genres in JSON format.

### Preprocessing Steps (`src/data_preprocessing.py`)
1. **Genre Extraction**: Parsed JSON-formatted strings in `movie.metadata.tsv` to extract target genres.
2. **Text Cleaning**: Converted summaries to lowercase, removed punctuation, stop-words, and digits.
3. **Lemmatization**: Applied NLTK's `WordNetLemmatizer` to reduce words to their base forms, minimizing vocabulary size.
4. **Integration**: Merged the datasets on `Wikipedia_ID` and filtered out rows with no genres. The final cleaned dataset of over 40,000 movies was saved as `cleaned_dataset.csv`.

## 3. Modeling and Training (`src/train_model.py`)
We tackled the genre prediction as a **Multi-label Classification** problem.
- **Feature Engineering**: Used `TfidfVectorizer` to extract the top 5,000 text features, converting tokenized text into a sparse matrix representing word importance.
- **Label Encoding**: Used `MultiLabelBinarizer` to transform lists of genres into a binary matrix format.
- **Model**: Trained a `LogisticRegression` model wrapped in a `OneVsRestClassifier`. This allows the model to predict multiple non-mutually exclusive genres per summary independently.
- **Evaluation**: The model was evaluated using a classification report containing precision, recall, and f1-score metrics, which was saved to `models/classification_report.txt`.

## 4. Translation and Audio Generation (`src/translation_audio.py`)
To cater to a global audience, the application supports translating the predicted summary into specific languages.
- **Translation**: Implemented `deep-translator` (Google Translator API) for translating text to Arabic (`ar`), Urdu (`ur`), and Korean (`ko`).
- **Text-to-Speech (TTS)**: Leveraged the `gTTS` library to synthesize natural-sounding speech from the translated texts, saving them dynamically as `.mp3` files in the `audio/` directory.

## 5. Web Interface (`src/app.py`)
We developed an interactive web interface using the **Gradio** framework. The interface features a premium aesthetic design using custom CSS (gradients, shadows, modern typography).
- **Functionality 1**: Users can input any movie plot, and the system predicts and displays the genres.
- **Functionality 2**: Users select a target language to translate the plot. The app instantly displays the translated text and renders an interactive audio player with the localized voiceover.

## 6. How to Run
1. Ensure the dataset is located in `data/`.
2. Ensure you have installed the requirements: `pip install -r requirements.txt`.
3. If not already trained, run the pipeline:
   - `python src/data_preprocessing.py`
   - `python src/train_model.py`
4. Launch the application: `python src/app.py`. Open the provided local URL in your browser.
