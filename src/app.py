import json
from pathlib import Path
import gradio as gr
import torchaudio
from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write

try:
    from src.mix_export import normalize_and_trim
except ImportError:
    from mix_export import normalize_and_trim

BASE_DIR = Path(__file__).resolve().parent.parent
PRESETS_DIR = BASE_DIR / "presets"
OUTPUT_DIR = BASE_DIR / "output"

MODEL = None


def load_presets() -> dict:
    presets = {}
    for file_path in sorted(PRESETS_DIR.glob("*.json")):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            presets[data["name"]] = data
    return presets


def get_model():
    global MODEL
    if MODEL is None:
        MODEL = MusicGen.get_pretrained("facebook/musicgen-melody")
    return MODEL


def generate_variation(audio_path: str, preset_name: str, custom_prompt: str, duration_sec: int):
    if not audio_path:
        raise gr.Error("Silakan upload file audio referensi terlebih dahulu.")

    presets = load_presets()
    preset = presets.get(preset_name, {})
    prompt = custom_prompt.strip() or preset.get("musicgen_prompt", "acoustic guitar, warm studio")
    target_lufs = preset.get("target_lufs", -14)

    model = get_model()
    model.set_generation_params(duration=int(duration_sec))

    melody, sr = torchaudio.load(audio_path)
    wav = model.generate_with_chroma([prompt], melody[None].expand(1, -1, -1), sr)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_base = OUTPUT_DIR / "raw_variation"
    audio_write(str(raw_base), wav[0].cpu(), model.sample_rate, strategy="loudness")

    raw_wav = Path(f"{raw_base}.wav")
    final_wav = OUTPUT_DIR / "final_cover_variation.wav"
    normalize_and_trim(raw_wav, final_wav, duration_sec=int(duration_sec), target_lufs=target_lufs)

    return str(final_wav), f"Selesai! Preset: {preset_name} | Prompt: {prompt}"


PRESETS = load_presets()
preset_names = list(PRESETS.keys())

with gr.Blocks(title="Cover Engine") as demo:
    gr.Markdown("## Cover Engine — Variasi Musik Otomatis")
    with gr.Row():
        with gr.Column():
            audio_in = gr.Audio(type="filepath", label="Upload Potongan Lagu (MP3/WAV)")
            preset_dd = gr.Dropdown(
                choices=preset_names,
                value=preset_names[0] if preset_names else None,
                label="Pilih Preset Musik",
            )
            prompt_in = gr.Textbox(
                label="Custom Prompt (opsional, menimpa preset)",
                placeholder="Kosongkan untuk memakai prompt dari preset",
            )
            duration_in = gr.Slider(minimum=5, maximum=30, value=20, step=1, label="Durasi Output (detik)")
            btn = gr.Button("Generate Variasi Musik", variant="primary")
        with gr.Column():
            audio_out = gr.Audio(label="Hasil Akhir (Siap Pakai)")
            status_out = gr.Textbox(label="Status", interactive=False)

    btn.click(
        fn=generate_variation,
        inputs=[audio_in, preset_dd, prompt_in, duration_in],
        outputs=[audio_out, status_out],
    )

if __name__ == "__main__":
    demo.launch(share=True)

