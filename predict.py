#!/usr/bin/env python3
"""Run inference using a trained model and save an explanatory preview."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from brain_tumour.data import load_image,make_sample
from brain_tumour.model import TinyUNet
from brain_tumour.plots import overlay

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image",type=Path)
    group.add_argument("--synthetic-seed",type=int)
    parser.add_argument("--weights",type=Path,default=Path("outputs/model.npz"))
    parser.add_argument("--out",type=Path,default=Path("runs/prediction"))
    a=parser.parse_args()
    metadata=a.weights.with_name("metrics.json")
    info=json.loads(metadata.read_text()) if metadata.exists() else {}
    mode=info.get("data_mode","unknown")
    if a.image and a.image.suffix.lower()!=".png":
        parser.error("Only de-identified, preprocessed 8-bit PNG images are supported")
    if a.image and mode=="synthetic":
        parser.error("Bundled synthetic-trained weights cannot be used for real MRI. Use --synthetic-seed for the demo or train with a real-data manifest.")
    a.out.mkdir(parents=True,exist_ok=True)
    x=load_image(a.image) if a.image else make_sample(a.synthetic_seed)[0]
    model=TinyUNet.load(a.weights)
    probs,mask=model.forward(x[None])
    label=int(probs[0].argmax())
    binary=(mask[0,...,0]>=.5)
    cam=model.gradcam(x[None],label)
    Image.fromarray((np.clip(x[...,0],0,1)*255).astype(np.uint8)).save(a.out/"input.png")
    Image.fromarray((binary*255).astype(np.uint8)).save(a.out/"mask.png")
    fig,ax=plt.subplots(1,4,figsize=(10,3.4),layout="constrained")
    ax[0].imshow(x[...,0],cmap="gray",vmin=0,vmax=1)
    ax[1].imshow(binary,cmap="gray",vmin=0,vmax=1)
    overlay(ax[2],x[...,0],binary.astype(float))
    ax[3].imshow(x[...,0],cmap="gray",vmin=0,vmax=1)
    ax[3].imshow(cam,cmap="inferno",alpha=.55*cam,vmin=0,vmax=1)
    for a_,title in zip(ax,["Input","Predicted mask","Mask overlay","Grad-CAM"]):
        a_.set_title(title); a_.axis("off")
    fig.suptitle(f"Educational prediction | model trained on: {mode}\nPredicted class: {['no lesion','lesion'][label]} | score {probs[0,label]:.3f} — not for diagnosis",weight="bold",fontsize=11)
    fig.savefig(a.out/"prediction.png",dpi=150); plt.close(fig)
    result={"model_data_mode":mode,"input_type":"synthetic_phantom" if a.image is None else "user_png",
            "synthetic_seed":a.synthetic_seed,"predicted_label":label,
            "class_scores":{"no_lesion":float(probs[0,0]),"lesion":float(probs[0,1])},
            "predicted_mask_pixels":int(binary.sum()),
            "mask_threshold":.5,
            "warning":"Model scores are uncalibrated, not medical probabilities. Not for diagnosis."}
    (a.out/"prediction.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
