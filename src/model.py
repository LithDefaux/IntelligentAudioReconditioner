import torch
import torch.nn as nn

class DownConv1D(nn.Module):
    # encoder compresses the audio and doubles the feature channels
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            # Kernel 4, Stride 2, Padding 1 exactly halves the audio length
            nn.Conv1d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.2)
        )

    def forward(self, x):
        return self.conv(x)

class UpConv1D(nn.Module):
    """decoder expands the audio and halves the feature channels."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upconv = nn.Sequential(
            nn.ConvTranspose1d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )

    def forward(self, x, skip_connection):
        x = self.upconv(x)
        x = torch.cat([x, skip_connection], dim=1) 
        return x

class AudioUNet(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.down1 = DownConv1D(1, 16)
        self.down2 = DownConv1D(16, 32)
        self.down3 = DownConv1D(32, 64)
        self.down4 = DownConv1D(64, 128)
        
        self.bottleneck = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2)
        )
        
        self.up1 = UpConv1D(256, 128)
        self.up2 = UpConv1D(256, 64)
        self.up3 = UpConv1D(128, 32)
        self.up4 = UpConv1D(64, 16)
        
        self.final_conv = nn.Sequential(
            nn.ConvTranspose1d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        
        bot = self.bottleneck(d4)
        
        u1 = self.up1(bot, d4)
        u2 = self.up2(u1, d3)
        u3 = self.up3(u2, d2)
        u4 = self.up4(u3, d1)
        
        clean_audio = self.final_conv(u4)
        return clean_audio

if __name__ == "__main__":
    dummy_noisy_audio = torch.randn(4, 1, 48000)
    
    model = AudioUNet()
    
    predicted_clean_audio = model(dummy_noisy_audio)
    
    print("\n--- Neural Network Test ---")
    print(f"Input Noisy Audio:  {dummy_noisy_audio.shape}")
    print(f"Output Clean Audio: {predicted_clean_audio.shape}")
    
    if dummy_noisy_audio.shape == predicted_clean_audio.shape:
        print("Success! The U-Net reconstructed the exact audio dimensions.")