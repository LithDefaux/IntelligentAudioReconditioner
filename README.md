# IntelligentAudioReconditioner
This is a small project that utilizes deep learning in order to enchance low fidelity audio files, such as a poorly recorded lecture,
in order to make the audio understandable, and (planned) to provide a transcript of said reconditioned audio.

The data currently used to train the model is: 
- LibriSpeech (100 hours Clean English)
- MUSAN (Background Noise Corpus)
- Mozilla Common Voice (Romanian)

##### !! Training data and venv are not included in the repository, for the Romanian audio you need to sign up to mozzila's audio repository and download it from there and then extract it in the data folder

### Uses python3.11, 
#### model was trained on an NVIDIA RTX 5060 Mobile, 
#### CUDA 12.8 was the most stable and functional version for this project from PyTorch
##### Core Stack
```
pip install --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
```
##### DSP Stack
```
pip install librosa soundfile numpy matplotlib tqdm
```
