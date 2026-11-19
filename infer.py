from __future__ import annotations
import argparse
import soundfile as sf
from joblib import load
from features import predict_digit

def predict(model_path: str, wav_path: str) -> int:
    model = load(model_path)
    y, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    return predict_digit(model, y, sr)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="artifacts/model.joblib")
    ap.add_argument("--wav", type=str, required=True)
    args = ap.parse_args()
    print(predict(args.model, args.wav))
