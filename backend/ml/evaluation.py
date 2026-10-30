from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
import numpy as np
def evaluate(rows, threshold):
    if not rows: return {"completed":False,"message":"No test predictions available"}
    y=np.array([r["is_anomaly"] for r in rows]); s=np.array([r["reconstruction_error"] for r in rows]); p=(s>threshold).astype(int)
    if len(np.unique(y))<2: return {"completed":False,"message":"Test set requires both classes"}
    return {"completed":True,"accuracy":float(accuracy_score(y,p)),"precision":float(precision_score(y,p,zero_division=0)),"recall":float(recall_score(y,p,zero_division=0)),"f1":float(f1_score(y,p,zero_division=0)),"roc_auc":float(roc_auc_score(y,s)),"pr_auc":float(average_precision_score(y,s)),"false_positive_rate":float(((p==1)&(y==0)).sum()/max((y==0).sum(),1)),"confusion_matrix":confusion_matrix(y,p).tolist(),"support":len(y)}
