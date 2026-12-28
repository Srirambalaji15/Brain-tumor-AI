"""Image-level classification and lesion-positive segmentation metrics."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score

def predict_batches(model,x,batch_size=16):
    probs=[]; masks=[]
    for i in range(0,len(x),batch_size):
        p,m=model.forward(x[i:i+batch_size])
        probs.append(p); masks.append(m)
    return np.concatenate(probs),np.concatenate(masks)

def evaluate(model,data):
    x,target,y=data
    probs,pred=predict_batches(model,x)
    prediction=probs.argmax(1)
    binary=pred[...,0]>=.5
    truth=target[...,0]>0.5
    intersection=(binary&truth).sum((1,2))
    total=binary.sum((1,2))+truth.sum((1,2))
    union=(binary|truth).sum((1,2))
    positive=y==1
    dice=(2*intersection[positive]/total[positive]).mean() if positive.any() else None
    iou=(intersection[positive]/union[positive]).mean() if positive.any() else None
    precision,recall,f1,_=precision_recall_fscore_support(y,prediction,average="binary",zero_division=0)
    return {
        "n_images":int(len(y)),
        "n_lesion_images":int(positive.sum()),
        "accuracy":float(accuracy_score(y,prediction)),
        "precision_lesion":float(precision),
        "recall_lesion":float(recall),
        "f1_lesion":float(f1),
        "roc_auc":float(roc_auc_score(y,probs[:,1])) if len(np.unique(y))==2 else None,
        "dice_lesion_positive":float(dice) if dice is not None else None,
        "iou_lesion_positive":float(iou) if iou is not None else None,
        "negative_images_with_predicted_mask":int((binary[~positive].sum((1,2))>0).sum()),
        "n_negative_images":int((~positive).sum()),
        "confusion_matrix":confusion_matrix(y,prediction,labels=[0,1]).tolist(),
    }
