import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SpeechEnhancementDataset
from model import AudioUNet

def train():
    batch_size = 4
    num_epochs = 10
    learning_rate = 1e-4
    save_dir = "models"
    
    os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Hardware ---")
    print(f"Targeting compute device: {device}")

    print("\n--- Initializing Dataset ---")
    clean_sources = [
        "data/raw/librispeech/LibriSpeech/train-clean-100",
        "data/raw/common_voice_ro/cv-corpus-25.0-2026-03-09/ro/clips"
    ]
    noise_source = "data/raw/musan/musan/noise"
    
    dataset = SpeechEnhancementDataset(clean_sources, noise_source, duration_sec=3.0)
    
    # num_workers=4 cpu cores to prepare next audio batch
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    model = AudioUNet().to(device)
    
    # L1 Loss (Mean Absolute Error) standard for 1D audio waveforms.
    # It preserves sharp audio transients
    criterion = nn.L1Loss() 
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    print("\n--- Starting Training ---")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        # clean progress bar
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", unit="batch")
        
        for noisy_batch, clean_batch in progress_bar:
            noisy_batch = noisy_batch.to(device)
            clean_batch = clean_batch.to(device)
            
            predicted_clean = model(noisy_batch)
            
            loss = criterion(predicted_clean, clean_batch)
            
            optimizer.zero_grad()
            loss.backward()
            
            optimizer.step()
            
            running_loss += loss.item()
            progress_bar.set_postfix(loss=f"{loss.item():.5f}")
            
        epoch_loss = running_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{num_epochs}] completed. Average Loss: {epoch_loss:.6f}")
        
        checkpoint_path = os.path.join(save_dir, f"unet_epoch_{epoch+1}.pth")
        torch.save(model.state_dict(), checkpoint_path)
        print(f"Saved checkpoint to {checkpoint_path}\n")

if __name__ == "__main__":
    train()