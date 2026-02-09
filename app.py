from flask import Flask, render_template_string, request, send_file
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write
import torch
from pydub import AudioSegment

app = Flask(__name__)

print("Caricamento modello AI...")
model = MusicGen.get_pretrained('facebook/musicgen-medium')
model.set_generation_params(duration=20)
print("Modello caricato!")

# Legge l'HTML direttamente dal file index.html
def get_index_html():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.route('/')
def home():
    return render_template_string(get_index_html())

@app.route('/generate', methods=['POST'])
def generate():
    prompt = request.form['prompt']
    full_prompt = prompt + ", instrumental, no vocals"
    
    wav = model.generate([full_prompt])
    audio_write("output", wav[0].cpu(), model.sample_rate)

    # Converti in mp3
    sound = AudioSegment.from_wav("output.wav")
    sound.export("output.mp3", format="mp3")

    return send_file("output.mp3", as_attachment=True)

if __name__ == "__main__":
    app.run(debug=True)
