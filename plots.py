"""Scientific plots for the educational experiment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .evaluation import predict_batches

def save_training_plot(history,path,source):
    fig,ax=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    epochs=[d["epoch"] for d in history]
    ax[0].plot(epochs,[d["train_loss"] for d in history],marker="o",color="#276678")
    ax[0].set(title="Training objective",xlabel="Epoch",ylabel="Cross-entropy + weighted BCE")
    for metric,label in [("val_accuracy","Accuracy"),("val_dice","Dice (positive images)")]:
        ax[1].plot(epochs,[d[metric] for d in history],marker="o",label=label)
    ax[1].set(title="Validation performance",xlabel="Epoch",ylabel="Score",ylim=(0,1.03))
    ax[1].legend(loc="lower right",fontsize=8)
    for a in ax:
        a.grid(alpha=.2)
    fig.suptitle(f"Training history | {source}",weight="bold")
    fig.savefig(path,dpi=150); plt.close(fig)

def save_confusion(metrics,path,source):
    cm=np.array(metrics["confusion_matrix"])
    fig,ax=plt.subplots(figsize=(5,4.5),layout="constrained")
    im=ax.imshow(cm,cmap="Blues",vmin=0,vmax=max(1,cm.max()))
    for i in range(2):
        for j in range(2):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=19,color="white" if cm[i,j]>.55*cm.max() else "#102b46")
    ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["No lesion","Lesion"],yticklabels=["No lesion","Lesion"],xlabel="Predicted label",ylabel="Provided label")
    ax.set_title(f"Test confusion matrix\n{source}\nN = {metrics['n_images']}",weight="bold")
    fig.colorbar(im,ax=ax,shrink=.7,label="Images")
    fig.savefig(path,dpi=150); plt.close(fig)

def overlay(ax,img,mask):
    ax.imshow(img,cmap="gray",vmin=0,vmax=1)
    ax.imshow(np.ma.masked_where(mask<=0,mask),cmap="autumn",alpha=.55,vmin=0,vmax=1)

def save_examples(model,data,path,source):
    x,m,y=data
    probs,pred=predict_batches(model,x)
    # Deterministic first positive and negative examples, no performance-based selection.
    indexes=[]
    for label in [1,0,1]:
        idx=next((i for i in np.flatnonzero(y==label) if i not in indexes),None)
        if idx is not None: indexes.append(idx)
    fig,axes=plt.subplots(len(indexes),5,figsize=(12,2.9*len(indexes)+.65),squeeze=False,layout="constrained")
    for row,i in enumerate(indexes):
        image=x[i,...,0]; true=m[i,...,0]; binary=pred[i,...,0]>=.5
        cls=int(probs[i].argmax())
        axes[row,0].imshow(image,cmap="gray",vmin=0,vmax=1)
        axes[row,0].set_ylabel(f"Test index {i}\nTrue: {['No lesion','Lesion'][y[i]]}")
        axes[row,1].imshow(true,cmap="gray",vmin=0,vmax=1)
        axes[row,2].imshow(binary,cmap="gray",vmin=0,vmax=1)
        overlay(axes[row,3],image,binary.astype(float))
        axes[row,4].imshow(image,cmap="gray",vmin=0,vmax=1)
        cam=model.gradcam(x[i:i+1],cls)
        axes[row,4].imshow(cam,cmap="inferno",alpha=.5*cam,vmin=0,vmax=1)
        axes[row,4].set_xlabel(f"Pred: {['No lesion','Lesion'][cls]}\nScore: {probs[i,cls]:.2f}")
        for ax in axes[row]: ax.set_xticks([]); ax.set_yticks([])
    for ax,title in zip(axes[0],["Input","Reference mask","Predicted mask","Predicted overlay","Grad-CAM"]):
        ax.set_title(title,weight="bold")
    fig.suptitle(f"Detection and segmentation examples | {source}\nNot a clinical diagnostic system",weight="bold")
    fig.savefig(path,dpi=150); plt.close(fig)
