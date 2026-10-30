"""Per-feature reconstruction explanation helpers."""
import numpy as np
import torch
from .preprocessing import FEATURES

def reconstruct_last_step(model, scaler, frame):
    """Return original/reconstructed values and absolute errors for one window."""
    values = scaler.transform(frame[FEATURES].to_numpy(dtype=np.float32))
    tensor = torch.from_numpy(values[None])
    model.eval()
    with torch.no_grad():
        reconstructed_scaled = model(tensor).cpu().numpy()[0, -1:]
    original = frame.iloc[-1][FEATURES].to_numpy(dtype=float)
    reconstructed = scaler.inverse_transform(reconstructed_scaled)[0]
    return [{"name": name, "actual": float(a), "reconstructed": float(b), "absolute_error": float(abs(a-b))}
            for name, a, b in zip(FEATURES, original, reconstructed)]
