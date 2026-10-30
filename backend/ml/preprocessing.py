"""Leakage-safe, split-aware telemetry preparation."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURES = ["cpu_utilization_pct", "memory_utilization_pct", "disk_utilization_pct",
            "network_in_mbps", "network_out_mbps", "disk_io_wait_ms",
            "host_temperature_c", "vm_latency_ms", "packet_loss_pct",
            "context_switches_per_sec", "run_queue_length"]

def read_dataset(path):
    df = pd.read_csv(path)
    required = {"timestamp", "node_id", "is_anomaly", "anomaly_type", "split", *FEATURES}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Dataset missing required columns: " + ", ".join(sorted(missing)))
    df["timestamp"] = pd.to_datetime(df.timestamp, utc=True, errors="coerce")
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp", "node_id", *FEATURES]).sort_values(["node_id", "timestamp"]).reset_index(drop=True)
    return df

def windows(frame, scaler, seq_len=24, stride=1):
    frame = frame.reset_index(drop=True)
    values = scaler.transform(frame[FEATURES].to_numpy(dtype=np.float32))
    arr, indices = [], []
    for _, group in frame.groupby("node_id", sort=False):
        ix = group.index.to_numpy()
        # Do not bridge gaps; windows are contiguous within each node's sorted split.
        for end in range(seq_len - 1, len(ix), stride):
            arr.append(values[ix[end-seq_len+1:end+1]])
            indices.append(ix[end])
    return np.asarray(arr, dtype=np.float32), np.asarray(indices, dtype=int)
