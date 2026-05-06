import os
import random
import torch
import torchaudio
import librosa
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

class SpeechEnhancementDataset(Dataset):
    def __init__(self, clean_dirs, noise_dir, sample_rate=16000, duration_sec=3.0):

        # Dynamically mixes clean speech with background noise.
        
        self.sample_rate = sample_rate
        self.num_samples = int(sample_rate * duration_sec)
        
        # (.flac from LibriSpeech, .mp3 from CommonVoice)
        self.clean_files = []
        for d in clean_dirs:
            path = Path(d)
            self.clean_files.extend(list(path.rglob('*.flac')) + list(path.rglob('*.mp3')))
            
        # (.wav from MUSAN)
        self.noise_files = list(Path(noise_dir).rglob('*.wav'))
        
        print(f"Found {len(self.clean_files)} clean files and {len(self.noise_files)} noise files.")

    def __len__(self):
        return len(self.clean_files)

    def _load_and_process(self, file_path):
        # Librosa automatically handles .mp3/.flac, converts to mono, and resamples for our target
        waveform_np, sr = librosa.load(file_path, sr=self.sample_rate, mono=True)
        
        # Convert the raw numpy array directly into a PyTorch Tensor
        # .unsqueeze(0) adds the [Channel] dimension so the shape becomes [1, samples]
        waveform = torch.from_numpy(waveform_np).unsqueeze(0)
            
        if waveform.shape[1] < self.num_samples:
            pad_amount = self.num_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        elif waveform.shape[1] > self.num_samples:
            start = random.randint(0, waveform.shape[1] - self.num_samples)
            waveform = waveform[:, start:start + self.num_samples]
            
        return waveform

    def __getitem__(self, idx):
        clean_file = self.clean_files[idx]
        clean_audio = self._load_and_process(clean_file)
        
        noise_file = random.choice(self.noise_files)
        noise_audio = self._load_and_process(noise_file)
        
        # mix and randomize noise for variety
        snr_db = random.uniform(0, 15) # Noise can be very loud (0) or quiet (15)
        
        clean_rms = torch.sqrt(torch.mean(clean_audio ** 2))
        noise_rms = torch.sqrt(torch.mean(noise_audio ** 2))
        
        if noise_rms == 0:
            return clean_audio, clean_audio
            
        desired_noise_rms = clean_rms / (10 ** (snr_db / 20))
        noise_audio = noise_audio * (desired_noise_rms / noise_rms)
        
        noisy_audio = clean_audio + noise_audio
        
        max_val = torch.max(torch.abs(noisy_audio))
        if max_val > 1.0:
            noisy_audio = noisy_audio / max_val
            clean_audio = clean_audio / max_val 
            
        return noisy_audio, clean_audio

if __name__ == "__main__":
    clean_sources = [
        "data/raw/librispeech/LibriSpeech/train-clean-100",
        "data/raw/common_voice_ro/cv-corpus-25.0-2026-03-09/ro/clips"
    ]
    noise_source = "data/raw/musan/musan/noise"
    
    dataset = SpeechEnhancementDataset(clean_sources, noise_source)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    noisy_batch, clean_batch = next(iter(dataloader))
    
    print("\n--- Dataloader Test ---")
    print(f"Noisy Batch Shape (Batch, Channels, Samples): {noisy_batch.shape}")
    print(f"Clean Batch Shape (Batch, Channels, Samples): {clean_batch.shape}")