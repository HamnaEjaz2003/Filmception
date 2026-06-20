import gradio as gr
import os
import joblib
import json
from data_preprocessing import clean_text
from translation_audio import process_translation_and_audio

# Load models
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
models_dir = os.path.join(base_dir, 'models')

# Global variables for models
tfidf = None
model = None
mlb = None

def load_models():
    global tfidf, model, mlb
    try:
        tfidf = joblib.load(os.path.join(models_dir, 'tfidf.pkl'))
        model = joblib.load(os.path.join(models_dir, 'genre_classifier.pkl'))
        mlb = joblib.load(os.path.join(models_dir, 'mlb.pkl'))
        return True
    except Exception as e:
        print(f"Error loading models: {e}")
        return False

def predict_genre(summary):
    if not tfidf or not model or not mlb:
        if not load_models():
            return "Error: Models not trained yet."
    
    if not summary.strip():
        return "Please enter a movie plot summary."

    cleaned = clean_text(summary)
    vectorized = tfidf.transform([cleaned])
    predictions = model.predict(vectorized)
    
    genres = mlb.inverse_transform(predictions)[0]
    
    if len(genres) == 0:
        return "No specific genre identified."
    return ", ".join(genres)

def translate_and_speak(summary, language):
    if not summary.strip():
        return "Please enter a movie plot summary.", None

    lang_map = {
        'Arabic': 'ar',
        'Urdu': 'ur',
        'Korean': 'ko',
        'Spanish': 'es',
        'French': 'fr',
        'Hindi': 'hi'
    }
    
    lang_code = lang_map.get(language)
    if not lang_code:
        return "Invalid language selected.", None
    
    filename = f"audio_{lang_code}.mp3"
    translated, audio_path = process_translation_and_audio(summary, lang_code, filename)
    
    if not translated:
        return "Translation failed.", None
        
    return translated, audio_path

def process_all(summary, language):
    """Combines genre prediction and translation into a single action for better UX."""
    genre_res = predict_genre(summary)
    
    # If the user didn't enter a valid summary, short circuit
    if genre_res == "Please enter a movie plot summary.":
        return genre_res, "N/A", None

    trans_res, audio_res = translate_and_speak(summary, language)
    return genre_res, trans_res, audio_res

def create_ui():
    custom_css = """
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

    * { box-sizing: border-box; }

    body, .gradio-container {
        font-family: 'Outfit', sans-serif !important;
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e) !important;
        background-attachment: fixed !important;
        min-height: 100vh;
        margin: 0 !important;
        padding: 0 !important;
    }

    /* Remove default gradio padding */
    .gradio-container { padding: 0 !important; }

    #app-wrap {
        max-width: 1100px;
        margin: 0 auto;
        padding: 10px 20px 10px 20px;
    }

    /* Slim header banner */
    .slim-header {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
        padding: 10px 0 8px 0;
        border-bottom: 1px solid rgba(255,255,255,0.1);
        margin-bottom: 10px;
    }
    .slim-header h2 {
        font-size: 1.6em;
        font-weight: 800;
        margin: 0;
        background: linear-gradient(45deg, #FF416C, #FF4B2B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .slim-header span {
        font-size: 1em;
        color: #aaa;
        font-weight: 300;
    }

    /* Tighten block gaps */
    .gap { gap: 8px !important; }
    .form { gap: 8px !important; }

    /* Buttons */
    #analyze-btn {
        background: linear-gradient(90deg, #8E2DE2 0%, #4A00E0 100%) !important;
        border: none !important;
        color: white !important;
        font-weight: 700 !important;
        font-size: 1em !important;
        border-radius: 8px !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }
    #analyze-btn:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 18px rgba(74,0,224,0.5) !important;
    }

    /* Hide Gradio footer bar */
    footer, .gradio-footer, div.svelte-1ipelgc,
    .api-docs, button[title="Settings"],
    a[href="https://gradio.app"] {
        display: none !important;
    }
    """

    theme = gr.themes.Soft(
        primary_hue="purple",
        secondary_hue="indigo",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Outfit"), "sans-serif"]
    ).set(
        body_background_fill="transparent",
        block_background_fill="rgba(25, 25, 38, 0.7)",
        block_border_width="1px",
        block_border_color="rgba(255,255,255,0.08)",
        block_padding="10px 14px",
        input_background_fill="rgba(15, 15, 25, 0.85)",
        button_primary_background_fill="linear-gradient(90deg, #8E2DE2 0%, #4A00E0 100%)",
        button_primary_background_fill_hover="linear-gradient(90deg, #4A00E0 0%, #8E2DE2 100%)",
    )

    with gr.Blocks() as app:
        with gr.Column(elem_id="app-wrap"):

            # Slim top banner
            gr.HTML("""
            <div class="slim-header">
                <h2>🎬 Filmception AI</h2>
                <span>| Movie Plot Analysis &amp; Multilingual Audio</span>
            </div>
            """)

            # Two-column main layout
            with gr.Row(equal_height=True):

                # ── LEFT: Inputs ──────────────────────────────
                with gr.Column(scale=1):
                    gr.Markdown("**Input**")
                    plot_input = gr.Textbox(
                        label="Movie Plot Summary",
                        lines=5,
                        placeholder="Paste a movie plot summary here...",
                    )
                    lang_dropdown = gr.Dropdown(
                        choices=['Arabic', 'Urdu', 'Korean', 'Spanish', 'French', 'Hindi'],
                        value='Arabic',
                        label="Target Language",
                        interactive=True
                    )
                    analyze_btn = gr.Button(
                        "Analyze & Translate",
                        variant="primary",
                        elem_id="analyze-btn"
                    )
                    with gr.Accordion("Try an example", open=False):
                        gr.Examples(
                            examples=[
                                ["In a post-apocalyptic wasteland, a woman rebels against a tyrannical ruler with the aid of a group of female prisoners and a drifter named Max.", "Spanish"],
                                ["A thief uses dream-sharing technology to plant an idea into the mind of a C.E.O.", "French"],
                                ["An orphaned boy enrolls in a school of wizardry, where he learns about the terrible evil that haunts the magical world.", "Hindi"],
                            ],
                            inputs=[plot_input, lang_dropdown]
                        )

                # ── RIGHT: Results ────────────────────────────
                with gr.Column(scale=1):
                    gr.Markdown("**Results**")
                    genre_output = gr.Textbox(
                        label="Predicted Genres",
                        interactive=False,
                        lines=1,
                    )
                    translated_output = gr.Textbox(
                        label="Translated Plot",
                        lines=5,
                        interactive=False
                    )
                    audio_output = gr.Audio(
                        label="Voiceover",
                        type="filepath",
                        interactive=False
                    )

        analyze_btn.click(
            fn=process_all,
            inputs=[plot_input, lang_dropdown],
            outputs=[genre_output, translated_output, audio_output]
        )

    return app, theme, custom_css

if __name__ == "__main__":
    load_models()
    app, theme, custom_css = create_ui()
    app.launch(share=False, theme=theme, css=custom_css)
