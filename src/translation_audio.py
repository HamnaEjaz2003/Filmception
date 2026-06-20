import os
from deep_translator import GoogleTranslator
from gtts import gTTS

def translate_text(text, target_language):
    """
    Translates text to the target language using deep-translator.
    target_language options: 'ar' (Arabic), 'ur' (Urdu), 'ko' (Korean)
    """
    try:
        translator = GoogleTranslator(source='auto', target=target_language)
        # deep-translator has a limit of 5000 characters, so we truncate if necessary
        text = text[:4999]
        translated = translator.translate(text)
        return translated
    except Exception as e:
        print(f"Translation Error: {e}")
        return None

def text_to_speech(text, language, output_filepath):
    """
    Converts text to speech using gTTS and saves it to a file.
    """
    try:
        tts = gTTS(text=text, lang=language)
        tts.save(output_filepath)
        return output_filepath
    except Exception as e:
        print(f"TTS Error: {e}")
        return None

def process_translation_and_audio(text, language_code, filename):
    """
    Translates the text and saves the generated audio.
    Returns translated text and audio path.
    """
    print(f"Translating to {language_code}...")
    translated_text = translate_text(text, language_code)
    
    if translated_text:
        print(f"Generating audio for {language_code}...")
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        audio_dir = os.path.join(base_dir, 'audio')
        if not os.path.exists(audio_dir):
            os.makedirs(audio_dir)
            
        audio_path = os.path.join(audio_dir, filename)
        text_to_speech(translated_text, language_code, audio_path)
        return translated_text, audio_path
    else:
        return None, None

if __name__ == "__main__":
    # Test
    sample_text = "Hello, this is a test of the translation and audio system."
    translated, audio_file = process_translation_and_audio(sample_text, 'ur', 'test_ur.mp3')
    print(f"Translated: {translated}")
    print(f"Audio saved to: {audio_file}")
