from __future__ import annotations
from dataclasses import dataclass

@dataclass
class TrainConfig:
    dataset_root: str = "./data/ravdess"
    split_json: str = "./splits/split_seed42.json"
    out_dir: str = "./outputs/exp1"

    target_sr: int = 16000
    clip_seconds: float = 3.0

    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 400

    model_name: str = "resnet18"
    pretrained: bool = False

    seed: int = 42
    batch_size: int = 32
    num_workers: int = 2
    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-4

    device: str = "cuda"
