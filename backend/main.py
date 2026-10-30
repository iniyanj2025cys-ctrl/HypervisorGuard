from pathlib import Path
from threading import Thread, Lock
import json, sqlite3, shutil
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import torch, joblib
from ml.preprocessing import read_dataset, FEATURES
from ml.transformer_model import TransformerAutoencoder
from ml.train import train_model
from ml.inference import score_split
from ml.evaluation import evaluate

ROOT=Path(__file__).resolve().parent; DATA=ROOT/"data"; MODEL_DIR=ROOT/"models"; DB=ROOT/"database"/"hypervisorguard.sqlite"
DEFAULT=DATA/"hypervisor_telemetry.csv"; ACTIVE=DATA/"active_dataset.csv"
app=FastAPI(title="HypervisorGuard API",version="1.0.0")
app.add_middleware(CORSMiddleware,allow_origins=["*"],allow_methods=["*"],allow_headers=["*"])
training={"state":"idle","epoch":0,"total_epochs":50,"progress":0,"train_loss":None,"validation_loss":None,"history":[]}
lock=Lock(); detections=[]; loaded={}

def db():
    con=sqlite3.connect(DB); con.execute("CREATE TABLE IF NOT EXISTS detections (timestamp TEXT,node_id TEXT,reconstruction_error REAL,threshold REAL,prediction INTEGER,ground_truth INTEGER,anomaly_type TEXT,split TEXT)"); return con
def load_cached_detections():
    if not DB.exists(): return []
    con=db()
    rows=con.execute("SELECT timestamp,node_id,reconstruction_error,threshold,prediction,ground_truth,anomaly_type,split FROM detections ORDER BY timestamp").fetchall()
    con.close()
    return [{"timestamp":r[0],"node_id":r[1],"reconstruction_error":r[2],"threshold":r[3],"prediction":r[4],"is_anomaly":r[5],"anomaly_type":r[6],"split":r[7]} for r in rows]
def dataset_path(): return ACTIVE if ACTIVE.exists() else DEFAULT
def data():
    if not dataset_path().exists(): raise HTTPException(404,"No dataset uploaded")
    try: return read_dataset(dataset_path())
    except Exception as e: raise HTTPException(422,str(e))
def model_ready(): return (MODEL_DIR/"transformer_autoencoder.pt").exists() and (MODEL_DIR/"scaler.joblib").exists()
def load_model():
    conf=json.loads((MODEL_DIR/"config.json").read_text()); model=TransformerAutoencoder(len(FEATURES),conf.get("embedding_dim",128),conf.get("attention_heads",8),conf.get("encoder_layers",4),conf.get("dropout",.1))
    ck=torch.load(MODEL_DIR/"transformer_autoencoder.pt",map_location="cpu",weights_only=False); model.load_state_dict(ck["state_dict"]); model.eval()
    return model,joblib.load(MODEL_DIR/"scaler.joblib"),conf
detections=load_cached_detections()
@app.get("/api/health")
def health(): return {"status":"ok","dataset_available":dataset_path().exists()}
@app.post("/api/dataset/upload")
async def upload(file:UploadFile=File(...)):
    if not file.filename.lower().endswith(".csv"): raise HTTPException(400,"Upload a CSV file")
    tmp=DATA/"upload.tmp"
    try:
        with tmp.open("wb") as f: shutil.copyfileobj(file.file,f)
        df=read_dataset(tmp)
        if len(df)==0: raise ValueError("Dataset has no valid rows")
        tmp.replace(ACTIVE)
        return {"ok":True,"filename":file.filename,"rows":len(df),"nodes":int(df.node_id.nunique()),"columns":list(df.columns)}
    except Exception as e:
        tmp.unlink(missing_ok=True); raise HTTPException(422,str(e))
@app.get("/api/dataset/summary")
def dataset_summary():
    raw=pd.read_csv(dataset_path()); df=data(); counts=raw.get("is_anomaly",pd.Series(dtype=int)).value_counts().to_dict()
    return {"available":True,"sample_data":True,"filename":dataset_path().name,"total_records":len(raw),"valid_records":len(df),"total_nodes":int(df.node_id.nunique()),"anomalies":int(counts.get(1,0)),"normal":int(counts.get(0,0)),"anomaly_types":raw.loc[raw.get("is_anomaly",0)==1,"anomaly_type"].value_counts().to_dict() if "anomaly_type" in raw else {},"missing_values":raw.isna().sum().to_dict(),"duplicates":int(raw.duplicated().sum()),"features":FEATURES,"correlation":df[FEATURES].corr().fillna(0).to_dict(),"columns":list(raw.columns),"splits":raw.split.value_counts().to_dict() if "split" in raw else {}}
@app.get("/api/dataset/preview")
def preview(limit:int=Query(30,ge=1,le=200),offset:int=0):
    df=pd.read_csv(dataset_path()); return {"columns":list(df.columns),"rows":json.loads(df.iloc[offset:offset+limit].to_json(orient="records",date_format="iso")),"total":len(df)}
@app.post("/api/model/train")
def start_training(epochs:int=Query(50,ge=1,le=200),sequence_length:int=Query(24,ge=4,le=256),embedding_dim:int=Query(128,ge=16,le=512),attention_heads:int=Query(8,ge=1,le=16),encoder_layers:int=Query(4,ge=1,le=12),batch_size:int=Query(32,ge=4,le=512),learning_rate:float=Query(.0001,gt=0,le=.1),dropout:float=Query(.1,ge=0,lt=1)):
    if training["state"]=="running": raise HTTPException(409,"Training already running")
    cfg=locals().copy(); cfg.pop("cfg",None)
    with lock: training.update({"state":"running","epoch":0,"total_epochs":epochs,"progress":0,"train_loss":None,"validation_loss":None,"history":[]})
    def work():
        try:
            model,scaler,threshold=train_model(data(),MODEL_DIR,cfg,training)
            loaded.update({"model":model,"scaler":scaler,"config":json.loads((MODEL_DIR/"config.json").read_text())})
        except Exception as e: training.update({"state":"failed","error":str(e)})
    Thread(target=work,daemon=True).start(); return {"state":"running","configuration":cfg}
@app.get("/api/model/training-status")
def training_status(): return training
@app.get("/api/model/status")
def model_status():
    if not model_ready(): return {"trained":False,"state":training["state"],"training":training}
    cfg=json.loads((MODEL_DIR/"config.json").read_text()); return {"trained":True,"state":training["state"],"configuration":cfg,"checkpoint":"transformer_autoencoder.pt","device":cfg.get("device")}
@app.post("/api/detection/run")
def run_detection(split:str=Query("test",pattern="^(test|validation|all)$")):
    if not model_ready(): raise HTTPException(409,"Train the model before running detection")
    df=data(); selected=df if split=="all" else df[df.split==split]
    try: model,scaler,cfg=load_model(); rows=score_split(selected,model,scaler,int(cfg["sequence_length"]))
    except Exception as e: raise HTTPException(500,str(e))
    threshold=float(cfg["threshold"])
    for r in rows: r.update({"threshold":threshold,"prediction":int(r["reconstruction_error"]>threshold)})
    global detections; detections=rows
    con=db(); con.execute("DELETE FROM detections WHERE split=?",(split,)); con.executemany("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?)",[(r["timestamp"],r["node_id"],r["reconstruction_error"],threshold,r["prediction"],r["is_anomaly"],r["anomaly_type"],r["split"]) for r in rows]); con.commit(); con.close()
    return {"count":len(rows),"flagged":sum(r["prediction"] for r in rows),"threshold":threshold,"split":split}
@app.get("/api/detection/results")
def results(limit:int=Query(500,ge=1,le=5000),split:str|None=None):
    rows=[r for r in detections if split is None or r["split"]==split]
    return {"count":len(rows),"rows":rows[-limit:]}
@app.get("/api/anomalies")
def anomalies(limit:int=Query(100,ge=1,le=5000),node_id:str|None=None):
    rows=[r for r in detections if r["prediction"]==1 and (node_id is None or r["node_id"]==node_id)]
    return {"count":len(rows),"rows":rows[-limit:][::-1]}
@app.get("/api/nodes")
def nodes():
    df=data().sort_values("timestamp"); latest=df.groupby("node_id",as_index=False).tail(1).set_index("node_id"); score={r["node_id"]:r for r in detections[-2000:]}
    out=[]
    for node,row in latest.iterrows():
        s=score.get(node,{}); out.append({"node_id":node,"timestamp":row.timestamp.isoformat(),"cpu":row.cpu_utilization_pct,"memory":row.memory_utilization_pct,"disk":row.disk_utilization_pct,"network_in":row.network_in_mbps,"network_out":row.network_out_mbps,"reconstruction_error":s.get("reconstruction_error"),"prediction":s.get("prediction"),"status":"Anomaly" if s.get("prediction")==1 else "Normal" if s else "Unscored"})
    return {"count":len(out),"rows":out}
@app.get("/api/telemetry")
def telemetry(node_id:str|None=None,limit:int=Query(600,ge=1,le=5000)):
    df=data();
    if node_id: df=df[df.node_id==node_id]
    df=df.sort_values("timestamp").tail(limit)
    return {"rows":json.loads(df[["timestamp","node_id",*FEATURES,"is_anomaly","anomaly_type","split"]].to_json(orient="records",date_format="iso"))}
@app.get("/api/evaluation")
def evaluation():
    rows=[r for r in detections if r["split"]=="test"]
    if not rows and DB.exists():
        con=db(); rs=con.execute("SELECT timestamp,node_id,reconstruction_error,threshold,prediction,ground_truth,anomaly_type,split FROM detections WHERE split='test'").fetchall(); con.close()
        rows=[{"timestamp":x[0],"node_id":x[1],"reconstruction_error":x[2],"threshold":x[3],"prediction":x[4],"is_anomaly":x[5]} for x in rs]
    if not rows:return {"completed":False,"message":"Run detection on the held-out test split to calculate metrics."}
    return evaluate(rows,float(rows[0]["threshold"]))
@app.get("/api/explainability")
def explainability(index:int=Query(-1)):
    if not model_ready(): return {"available":False,"message":"Train the model and run detection first."}
    rows=detections
    if not rows: return {"available":False,"message":"Run detection first."}
    r=rows[index]; model,scaler,cfg=load_model(); df=data(); g=df[(df.node_id==r["node_id"])&(df.split==r["split"])&(df.timestamp<=pd.Timestamp(r["timestamp"]))].tail(int(cfg["sequence_length"]))
    import numpy as np
    if len(g)<int(cfg["sequence_length"]): return {"available":False,"message":"Not enough telemetry history to explain this sequence."}
    x=scaler.transform(g[FEATURES].to_numpy(dtype=np.float32)); t=torch.from_numpy(x[None]);
    with torch.no_grad(): reconstructed_scaled=model(t).numpy()[0]
    feature_mse=np.mean((reconstructed_scaled-x)**2,axis=0)
    total=float(feature_mse.mean()); original=g.iloc[-1][FEATURES].to_numpy(dtype=float)
    reconstructed=scaler.inverse_transform(reconstructed_scaled[-1:])[0]
    normal=df[(df.node_id==r["node_id"])&(df.split=="train")&(df.is_anomaly==0)]
    baseline_scope="this host's normal training readings"
    if normal.empty:
        normal=df[(df.split=="train")&(df.is_anomaly==0)]
        baseline_scope="all hosts' normal training readings"
    if normal.empty:
        normal=df[df.is_anomaly==0]
        baseline_scope="all labeled-normal readings"
    start_values=g.iloc[0][FEATURES].to_numpy(dtype=float)
    contributions=[]
    for i,(feature,actual,predicted,mse) in enumerate(zip(FEATURES,original,reconstructed,feature_mse)):
        reference=normal[feature].dropna()
        median=float(reference.median()) if len(reference) else None
        p95=float(reference.quantile(.95)) if len(reference) else None
        start=float(start_values[i])
        contributions.append({"name":feature,"actual":float(actual),"reconstructed":float(predicted),"absolute_error":float(abs(actual-predicted)),"sequence_mse":float(mse),"contribution_pct":float(mse/feature_mse.sum()*100) if feature_mse.sum() else 0.0,"window_start":start,"window_change":float(actual-start),"window_change_pct":float((actual-start)/abs(start)*100) if abs(start)>1e-9 else None,"window_min":float(g[feature].min()),"window_max":float(g[feature].max()),"normal_median":median,"normal_p95":p95,"above_normal_p95":bool(p95 is not None and actual>p95)})
    contributions.sort(key=lambda item:item["sequence_mse"],reverse=True)
    margin=float(r["reconstruction_error"]-r["threshold"])
    prediction=bool(r["prediction"])
    reason=f"The event was flagged because its {len(g)}-reading telemetry pattern differed from patterns learned from normal data. The readings below combine the largest model mismatches with features that rose above their normal range or changed by at least 10%; they are evidence, not a confirmed physical cause."
    return {"available":True,"timestamp":r["timestamp"],"node_id":r["node_id"],"split":r["split"],"prediction":prediction,"ground_truth":bool(r["is_anomaly"]),"anomaly_type":r["anomaly_type"],"reconstruction_error":r["reconstruction_error"],"threshold":r["threshold"],"margin":margin,"reason":reason,"baseline_scope":baseline_scope,"sequence_length":int(cfg["sequence_length"]),"total_feature_mse":total,"features":contributions}
@app.get("/api/reports")
def reports(): return {"predictions_csv":"/api/reports/predictions.csv","events_csv":"/api/reports/events.csv","evaluation_json":"/api/evaluation"}
@app.get("/api/reports/{kind}.csv")
def report_csv(kind:str):
    if kind not in ("predictions","events"): raise HTTPException(404,"Unknown report")
    rows=detections if kind=="predictions" else [r for r in detections if r["prediction"]==1]
    if not rows: raise HTTPException(404,"Run detection before exporting")
    dest=ROOT/"reports"/f"{kind}.csv"; pd.DataFrame(rows).drop(columns=["features"],errors="ignore").to_csv(dest,index=False); return FileResponse(dest,filename=dest.name)
@app.get("/api/reports/evaluation.pdf")
def report_pdf():
    from reportlab.pdfgen import canvas
    metrics=evaluation()
    if not metrics.get("completed"): raise HTTPException(404,"Run test evaluation before exporting")
    path=ROOT/"reports"/"evaluation.pdf"; c=canvas.Canvas(str(path)); c.setFont("Helvetica-Bold",18); c.drawString(48,790,"HypervisorGuard — Test Evaluation"); c.setFont("Helvetica",11); y=750
    for k,v in metrics.items(): c.drawString(52,y,f"{k}: {v}"); y-=22
    c.save(); return FileResponse(path,filename=path.name)

FRONTEND=ROOT.parent/"frontend"
app.mount("/",StaticFiles(directory=FRONTEND,html=True),name="frontend")
