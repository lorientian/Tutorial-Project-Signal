from __future__ import annotations
from typing import Dict, Any
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import RAVDESSpeakerID, AudioConfig
from fe import STFTConfig, STFTSpectrogram
from models import create_model
from utils import set_seed, ensure_dir, top1_accuracy

def _get_device(device_pref: str) -> torch.device:
    if device_pref.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_pref)
    return torch.device("cpu")

def run_training(cfg: Any) -> Dict[str, Any]:
    """Train a speaker ID classifier (best checkpoint by val accuracy)."""
    get = (lambda k: cfg[k]) if isinstance(cfg, dict) else (lambda k: getattr(cfg, k))

    set_seed(int(get("seed")))
    out_dir = ensure_dir(get("out_dir"))
    device = _get_device(str(get("device")))
    print(f"Device: {device}")

    audio_cfg = AudioConfig(
        target_sr=int(get("target_sr")),
        clip_seconds=float(get("clip_seconds")),
        mono=True,
        normalize=True,
    )

    train_ds = RAVDESSpeakerID(get("dataset_root"), get("split_json"), "train", audio_cfg, is_train=True)
    val_ds   = RAVDESSpeakerID(get("dataset_root"), get("split_json"), "val", audio_cfg, is_train=False)
    num_classes = len(train_ds.actors)

    train_loader = DataLoader(train_ds, batch_size=int(get("batch_size")), shuffle=True,
                              num_workers=int(get("num_workers")), pin_memory=(device.type=="cuda"))
    val_loader = DataLoader(val_ds, batch_size=int(get("batch_size")), shuffle=False,
                            num_workers=int(get("num_workers")), pin_memory=(device.type=="cuda"))

    fe = STFTSpectrogram(STFTConfig(
        n_fft=int(get("n_fft")),
        hop_length=int(get("hop_length")),
        win_length=int(get("win_length")),
    )).to(device)
    fe.eval()

    model = create_model(str(get("model_name")), num_classes=num_classes, in_channels=1, pretrained=bool(get("pretrained"))).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=float(get("lr")), weight_decay=float(get("weight_decay")))
    criterion = torch.nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_path = out_dir / "best.pt"
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, int(get("epochs")) + 1):
        # ---- train ----
        model.train()
        tr_loss, tr_acc, nb = 0.0, 0.0, 0
        for wav, y, _meta in tqdm(train_loader, desc=f"Epoch {epoch} [train]"):
            wav = wav.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.no_grad():
                x = fe(wav)

            logits = model(x)
            loss = criterion(logits, y)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()

            tr_loss += float(loss.item())
            tr_acc += top1_accuracy(logits.detach(), y)
            nb += 1

        train_loss = tr_loss / max(1, nb)
        train_acc = tr_acc / max(1, nb)

        # ---- val ----
        model.eval()
        va_loss, va_acc, vb = 0.0, 0.0, 0
        with torch.no_grad():
            for wav, y, _meta in tqdm(val_loader, desc=f"Epoch {epoch} [val]"):
                wav = wav.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                x = fe(wav)
                logits = model(x)
                loss = criterion(logits, y)
                va_loss += float(loss.item())
                va_acc += top1_accuracy(logits, y)
                vb += 1

        val_loss = va_loss / max(1, vb)
        val_acc = va_acc / max(1, vb)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"[Epoch {epoch}] train loss={train_loss:.4f} acc={train_acc:.4f} | val loss={val_loss:.4f} acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_name": str(get("model_name")),
                "num_classes": num_classes,
                "state_dict": model.state_dict(),
                "audio_cfg": audio_cfg.__dict__,
                "feature": {"type": "log-stft", "n_fft": int(get("n_fft")), "hop_length": int(get("hop_length")), "win_length": int(get("win_length"))},
                "actor_to_index": train_ds.actor_to_index,
                "history": history,
            }, best_path)
            print(f"Saved best checkpoint to: {best_path} (val_acc={best_val_acc:.4f})")

    return {"best_val_acc": best_val_acc, "best_path": str(best_path), "history": history}
