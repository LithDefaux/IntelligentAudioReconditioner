# random tests
import torch
import torchaudio
import librosa

def test_system():
    # 1. Check CUDA capability
    print("--- GPU CHECK ---")
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Success: CUDA is available.")
        print(f"Device: {torch.cuda.get_device_name(0)}")
    else:
        print("FAIL: CUDA not detected. PyTorch is using CPU.")
        return

    # 2. Check Audio Processing & GPU Transfer
    print("\n--- DSP & TENSOR CHECK ---")
    try:
        # Generate 1 second of dummy white noise at 16kHz
        sample_rate = 16000
        dummy_audio = torch.randn(1, sample_rate)
        
        # Create a MelSpectrogram transformer module
        mel_transformer = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=512,
            n_mels=80
        )
        
        # Move the transformer and audio to the GPU
        mel_transformer = mel_transformer.to(device)
        dummy_audio = dummy_audio.to(device)
        
        # Perform the DSP operation on the GPU
        mel_spec = mel_transformer(dummy_audio)
        
        print(f"Success: Generated audio tensor shape: {dummy_audio.shape}")
        print(f"Success: GPU Mel-Spectrogram shape: {mel_spec.shape}")
        print("All systems operational. The pipeline is ready.")

    except Exception as e:
        print(f"FAIL: DSP pipeline threw an error: {e}")

if __name__ == "__main__":
    test_system()