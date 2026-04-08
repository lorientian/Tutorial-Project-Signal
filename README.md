# ECE3001 Speaker Identification (RAVDESS) — Student Starter

You will implement a closed-set **speaker identification** system:
**waveform → STFT spectrogram → CNN classifier (VGG/ResNet) → evaluation**

## 0) Environment (recommended: conda)
Open **Anaconda Prompt**:

```bash
conda create -n ece3001_spkid python=3.10 -y
conda activate ece3001_spkid

conda install -y jupyter numpy matplotlib scikit-learn
pip install tqdm nbformat

# CPU-only (most stable)
pip install torch torchvision torchaudio
# OR GPU (NVIDIA, CUDA 12.1 wheels)
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Check:
```bash
python -c "import torch, torchaudio; print(torch.__version__); print('cuda?', torch.cuda.is_available())"
```

## 1) Dataset layout (Kaggle RAVDESS)
Your dataset root can be either:

A) Actor folders at root:
```
<DATASET_ROOT>/
  Actor_01/
  ...
  Actor_24/
```

B) Actor folders inside `audio_speech_actors_01-24/`:
```
<DATASET_ROOT>/
  audio_speech_actors_01-24/
    Actor_01/
    ...
    Actor_24/
```

This starter **auto-detects** both.

## 2) Run order
Run notebooks in order:
1. `01_DataPrep.ipynb` (creates `splits/split_seed42.json`)
2. `02_STFT_Spectrogram.ipynb` (visualize spectrograms)
3. `03_Train_CNN.ipynb` (train a classifier)
4. `04_Evaluate.ipynb` (accuracy + confusion matrix)

## 3) What you must implement (TODOs)
Search for `TODO(student)` in:
- `dataset.py`
- `fe.py`
- `train.py`

## 4) Submission helper
`collect_submission.py` can create `*_code_submission.zip` for you.

