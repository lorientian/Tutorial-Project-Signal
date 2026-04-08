from __future__ import annotations
import argparse
import zipfile
from pathlib import Path

DEFAULT_INCLUDE = [
    "01_DataPrep.ipynb",
    "02_STFT_Spectrogram.ipynb",
    "03_Train_CNN.ipynb",
    "04_Evaluate.ipynb",
    "collect_submission.ipynb",
    "dataset.py",
    "fe.py",
    "models.py",
    "train.py",
    "evaluate.py",
    "utils.py",
    "config.py",
    "README.md",
    "requirements.txt",
]

def make_code_zip(project_dir: Path, out_zip: Path) -> None:
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for rel in DEFAULT_INCLUDE:
            p = project_dir / rel
            if p.exists():
                z.write(p, arcname=rel)
    print(f"Created: {out_zip}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_dir", type=str, default=".")
    ap.add_argument("--student_id", type=str, default="student_id")
    ap.add_argument("--out_dir", type=str, default="./submission")
    args = ap.parse_args()

    project_dir = Path(args.project_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    code_zip = out_dir / f"{args.student_id}_code_submission.zip"
    make_code_zip(project_dir, code_zip)

    print("\nNOTE: If you need *_inline_submission.pdf, export notebooks to PDF in Jupyter or use nbconvert.")
    print("Example:")
    print("  jupyter nbconvert --to pdf 01_DataPrep.ipynb 02_STFT_Spectrogram.ipynb 03_Train_CNN.ipynb 04_Evaluate.ipynb")

if __name__ == "__main__":
    main()
