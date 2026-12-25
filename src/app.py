import json
from pathlib import Path
import gradio as gr
import torch
import torchaudio
from transformers import AutoProcessor, MusicgenForMelody

try:
    from src.mix_export import normalize_and_trim
except ImportError:
    from mix_export import normalize_and_trim

BASE_DIR = Path(__file__).resolve().parent.parent
PRESETS_DIR = BASE_DIR / "presets"
OUTPUT_DIR = BASE_DIR / "output"

MODEL_ID = "facebook/musicgen-melody"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

PROCESSOR = None
MODEL = None


def load_presets() -> dict:
    presets = {}
    for file_path in sorted(PRESETS_DIR.glob("*.json")):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if "name" in data:
                presets[data["name"]] = data
    return presets


def get_model():
    global PROCESSOR, MODEL
    if PROCESSOR is None or MODEL is None:
        PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID)
        MODEL = MusicgenForMelody.from_pretrained(MODEL_ID, torch_dtype=DTYPE).to(DEVICE)
    return PROCESSOR, MODEL


def generate_variation(audio_path: str, preset_name: str, custom_prompt: str, duration_sec: int):
    if not audio_path:
        raise gr.Error("Silakan upload file audio referensi terlebih dahulu.")

    presets = load_presets()
    preset = presets.get(preset_name, {})
    prompt = custom_prompt.strip() or preset.get(
        "musicgen_prompt", "acoustic guitar cover, warm studio recording, relaxed tempo"
    )
    target_lufs = int(preset.get("target_lufs", -14))
    dur = int(duration_sec)

    processor, model = get_model()

    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    target_sr = processor.feature_extractor.sampling_rate
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)

    audio_input = waveform.squeeze(0).numpy()
    inputs = processor(
        audio=audio_input,
        sampling_rate=target_sr,
        text=[prompt],
        padding=True,
        return_tensors="pt",
    ).to(DEVICE)

    # MusicGen menghasilkan ~50 token per detik audio
    max_new_tokens = max(50, min(1503, int(dur * 50.1)))

    with torch.inference_mode():
        audio_values = model.generate(**inputs, do_sample=True, guidance_scale=3.0, max_new_tokens=max_new_tokens)

    sampling_rate = model.config.audio_encoder.sampling_rate
    out_wave = audio_values[0].cpu()
    if out_wave.ndim == 1:
        out_wave = out_wave.unsqueeze(0)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_wav = OUTPUT_DIR / "raw_variation.wav"
    final_wav = OUTPUT_DIR / "final_cover_variation.wav"

    torchaudio.save(str(raw_wav), out_wave, sampling_rate)
    normalize_and_trim(raw_wav, final_wav, duration_sec=dur, target_lufs=target_lufs)

    return str(final_wav), f"Selesai! Preset: {preset_name} | Device: {DEVICE} | Prompt: {prompt}"


PRESETS = load_presets()
preset_names = list(PRESETS.keys())

with gr.Blocks(title="Cover Engine") as demo:
    gr.Markdown("## Cover Engine — Variasi Musik Otomatis (Transformers)")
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
