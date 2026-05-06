import torch
import librosa
import soundfile as sf
import numpy as np
import argparse

from model import AudioUNet

def enhance_audio(input_path, output_path, model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model on {device}...")

    model = AudioUNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    print(f"Loading noisy audio from: {input_path}")
    sample_rate = 16000
    waveform_np, _ = librosa.load(input_path, sr=sample_rate, mono=True)
    
    audio_tensor = torch.from_numpy(waveform_np).unsqueeze(0).unsqueeze(0).to(device)

    original_length = audio_tensor.shape[2]
    padding_needed = 32 - (original_length % 32)
    if padding_needed != 32:
        audio_tensor = torch.nn.functional.pad(audio_tensor, (0, padding_needed))

    print("Running audio through the U-Net...")
    with torch.no_grad():
        clean_tensor = model(audio_tensor)

    clean_tensor = clean_tensor[:, :, :original_length]
    clean_audio_np = clean_tensor.squeeze().cpu().numpy()

    print(f"Saving cleaned audio to: {output_path}")
    sf.write(output_path, clean_audio_np, sample_rate)
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean noisy audio using trained U-Net")
    parser.add_argument("--input", type=str, required=True, help="Path to the noisy input file")
    parser.add_argument("--output", type=str, default="cleaned_output.wav", help="Path to save the clean file")
    parser.add_argument("--model", type=str, default="models/unet_epoch_10.pth", help="Path to the trained weights")
    
    args = parser.parse_args()
    enhance_audio(args.input, args.output, args.model)