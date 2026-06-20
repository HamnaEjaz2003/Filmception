# 🎬 Filmception AI

An AI-powered movie plot analyzer and multilingual audio translator built as part of the **Artificial Intelligence** semester project.

## Features
- **Genre Prediction** — Paste any movie plot and the system predicts its genres using a TF-IDF + Logistic Regression multi-label classifier trained on 40,000+ movies.
- **Multilingual Translation** — Translates the plot to Arabic, Urdu, Korean, Spanish, French, or Hindi.
- **Audio Voiceover** — Generates a text-to-speech audio file of the translated plot.
- **Interactive UI** — Built with Gradio for a clean, modern web interface.

## Dataset
This project uses the [CMU Movie Summary ](https://www.kaggle.com/datasets/msafi04/movies-genre-dataset-cmu-movie-summary):
- `plot_summaries.txt`
- `movie.metadata.tsv`

Download and place both files inside the `data/` folder before running.

## Setup & Installation

```bash
# 1. Clone the repository
git clone https://github.com/HamnaEjaz2003/Filmception.git
cd Filmception

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place dataset files in data/
#    data/plot_summaries.txt
#    data/movie.metadata.tsv

# 4. Run preprocessing (creates cleaned_dataset.csv)
python src/data_preprocessing.py

# 5. Train the model (creates .pkl files in models/)
python src/train_model.py

# 6. Launch the app
python src/app.py
```

Then open `http://127.0.0.1:7860` in your browser.

## Project Structure
```
Filmception/
├── src/
│   ├── app.py                  # Gradio UI
│   ├── data_preprocessing.py   # Data cleaning & preprocessing
│   ├── train_model.py          # Model training & evaluation
│   └── translation_audio.py    # Translation & TTS audio
├── requirements.txt
├── project_report.md
└── README.md
```

## Tech Stack
- **ML / NLP**: scikit-learn, NLTK
- **Translation**: deep-translator
- **Text-to-Speech**: gTTS
- **UI**: Gradio
