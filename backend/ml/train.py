import json, time
from pathlib import Path
import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .preprocessing import FEATURES, windows
from .transformer_model import TransformerAutoencoder

def train_model(df, out_dir, config, status):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    seed = int(config.get("seed", 42)); np.random.seed(seed); torch.manual_seed(seed)
    if not torch.cuda.is_available():
        torch.set_num_threads(int(config.get("cpu_threads", min(4, torch.get_num_threads()))))
    seq = int(config.get("sequence_length", 24)); epochs = int(config.get("epochs", 50)); batch = int(config.get("batch_size", 32))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Fit scaler on training NORMAL telemetry only.
    normal_train = df[(df.split == "train") & (df.is_anomaly == 0)]
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(normal_train[FEATURES].to_numpy(dtype=np.float32))
    # Overlapping windows are highly redundant. A stride of four keeps temporal
    # coverage while making the 50-epoch default practical on CPU.
    tr, _ = windows(normal_train, scaler, seq, stride=int(config.get("training_stride", 4)))
    window_limit = int(config.get("training_window_limit", 512))
    if window_limit > 0 and len(tr) > window_limit:
        selected = np.random.choice(len(tr), window_limit, replace=False)
        tr = tr[np.sort(selected)]
    config["training_windows_used"] = len(tr)
    va_frame = df[df.split == "validation"].reset_index(drop=True)
    va, va_ix = windows(va_frame, scaler, seq)
    if len(tr) == 0 or len(va) == 0: raise ValueError("Not enough contiguous rows per node for sequence length")
    model = TransformerAutoencoder(len(FEATURES), int(config.get("embedding_dim",128)), int(config.get("attention_heads",8)), int(config.get("encoder_layers",4)), float(config.get("dropout",.1))).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(config.get("learning_rate",1e-4)))
    loss_fn = torch.nn.MSELoss(); train_loader = DataLoader(TensorDataset(torch.from_numpy(tr)), batch_size=batch, shuffle=True)
    val_tensor = torch.from_numpy(va).to(device); history=[]
    for epoch in range(1, epochs+1):
        model.train(); total=0
        for (x,) in train_loader:
            x=x.to(device); opt.zero_grad(set_to_none=True); loss=loss_fn(model(x),x); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total += loss.item()*len(x)
        model.eval()
        with torch.no_grad(): val_loss=float(loss_fn(model(val_tensor),val_tensor).item())
        train_loss=total/len(tr); history.append({"epoch":epoch,"train_loss":train_loss,"validation_loss":val_loss})
        status.update({"state":"running","epoch":epoch,"total_epochs":epochs,"progress":epoch/epochs*100,"train_loss":train_loss,"validation_loss":val_loss,"history":history})
        print(f"Epoch {epoch}/{epochs} - train_loss={train_loss:.6f} - validation_loss={val_loss:.6f}", flush=True)
    model.eval()
    with torch.no_grad(): scores=((model(val_tensor)-val_tensor)**2).mean(dim=(1,2)).cpu().numpy()
    # Threshold selected from held-out validation normal scores; 99th percentile.
    val_labels=va_frame.loc[va_ix,"is_anomaly"].to_numpy()
    normal_scores=scores[val_labels == 0]
    if len(normal_scores)==0: raise ValueError("Validation split contains no normal sequences")
    threshold=float(np.quantile(normal_scores,.99))
    config["final_train_loss"] = history[-1]["train_loss"]
    config["final_validation_loss"] = history[-1]["validation_loss"]
    torch.save({"state_dict":model.cpu().state_dict(),"config":config,"features":FEATURES,"threshold":threshold},out/"transformer_autoencoder.pt")
    joblib.dump(scaler,out/"scaler.joblib")
    (out/"config.json").write_text(json.dumps({**config,"feature_columns":FEATURES,"threshold":threshold,"device":str(device)},indent=2))
    (out/"history.json").write_text(json.dumps(history,indent=2))
    status.update({"state":"completed","progress":100,"threshold":threshold,"completed_at":time.time()})
    return model, scaler, threshold
