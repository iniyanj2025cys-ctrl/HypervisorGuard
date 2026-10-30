import numpy as np, torch
from .preprocessing import FEATURES
from .transformer_model import TransformerAutoencoder

def score_split(df, model, scaler, seq_len=24):
    model.eval(); rows=[]
    with torch.no_grad():
        groups = df.groupby(["node_id", "split"], sort=False) if "split" in df.columns else df.groupby("node_id", sort=False)
        for key, group in groups:
            node = key[0] if isinstance(key, tuple) else key
            group=group.sort_values("timestamp")
            values=scaler.transform(group[FEATURES].to_numpy(dtype=np.float32))
            if len(values)<seq_len: continue
            x=np.stack([values[i-seq_len+1:i+1] for i in range(seq_len-1,len(values))])
            t=torch.from_numpy(x); err=((model(t)-t)**2).mean(dim=(1,2)).numpy()
            for j,e in enumerate(err,seq_len-1):
                row=group.iloc[j]
                rows.append({"timestamp":row.timestamp.isoformat(),"node_id":node,"reconstruction_error":float(e),"is_anomaly":int(row.is_anomaly),"anomaly_type":row.anomaly_type,"split":row.split,"features":{k:float(row[k]) for k in FEATURES}})
    return sorted(rows, key=lambda row: row["timestamp"])
