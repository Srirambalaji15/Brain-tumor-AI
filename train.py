#!/usr/bin/env python3
"""Train and evaluate the compact multi-task CNN."""
import os
# Small matrix multiplies are much faster with a single BLAS thread on CPU.
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from brain_tumour.data import synthetic_split,load_manifest,SIZE
from brain_tumour.model import TinyUNet,Adam
from brain_tumour.evaluation import evaluate
from brain_tumour.plots import save_training_plot,save_confusion,save_examples

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",type=Path,help="CSV for de-identified annotated PNG images; omit for synthetic demo")
    ap.add_argument("--out",type=Path,default=Path("runs/demo"))
    ap.add_argument("--epochs",type=int,default=14)
    ap.add_argument("--batch-size",type=int,default=12)
    ap.add_argument("--lr",type=float,default=.004)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--n-train",type=int,default=360)
    ap.add_argument("--n-val",type=int,default=100)
    ap.add_argument("--n-test",type=int,default=120)
    args=ap.parse_args()
    if min(args.epochs,args.batch_size,args.n_train,args.n_val,args.n_test)<=0 or args.lr<=0:
        ap.error("Training settings must be positive")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.manifest:
        data=load_manifest(args.manifest)
        source="USER-SUPPLIED PNG DATA (unvalidated)"
        mode="user_supplied"
    else:
        # Disjoint seed ranges: no duplicate synthetic generator seeds across splits.
        offset=args.seed*1_000_000
        data={"train":synthetic_split(args.n_train,offset),
              "val":synthetic_split(args.n_val,offset+args.n_train),
              "test":synthetic_split(args.n_test,offset+args.n_train+args.n_val)}
        source="SYNTHETIC PHANTOMS — not clinical MRI"
        mode="synthetic"
    for split,(_,_,labels) in data.items():
        if len(np.unique(labels))!=2:
            ap.error(f"{split} has only one class. Increase split size or change the seed.")
    model=TinyUNet(args.seed); optimizer=Adam(model.params,args.lr)
    rng=np.random.default_rng(args.seed)
    train_x,train_m,train_y=data["train"]
    history=[]; best=-1
    weights=args.out/"model.npz"
    for epoch in range(1,args.epochs+1):
        order=rng.permutation(len(train_x))
        total=0.
        for i in range(0,len(order),args.batch_size):
            idx=order[i:i+args.batch_size]
            loss,grad=model.loss_and_grads(train_x[idx],train_y[idx],train_m[idx])
            optimizer.update(model.params,grad)
            total+=loss*len(idx)
        val=evaluate(model,data["val"])
        record={"epoch":epoch,"train_loss":total/len(train_x),"val_accuracy":val["accuracy"],"val_dice":val["dice_lesion_positive"]}
        history.append(record)
        # Selection uses only validation data. Held-out test appears only after training.
        score=(val["accuracy"]+(val["dice_lesion_positive"] or 0))/2
        if score>best:
            best=score; best_epoch=epoch; model.save(weights)
        print(f"Epoch {epoch:02d} | loss {record['train_loss']:.4f} | val accuracy {val['accuracy']:.4f} | val Dice {record['val_dice']:.4f}",flush=True)
    model=TinyUNet.load(weights)
    result={"source":source,"data_mode":mode,"seed":args.seed,"image_size":[SIZE,SIZE],
            "epochs":args.epochs,"batch_size":args.batch_size,"learning_rate":args.lr,
            "selected_epoch":best_epoch,"selection_metric":"mean(validation accuracy, lesion-positive Dice)",
            "split_counts":{k:len(v[2]) for k,v in data.items()},
            "split_positive_counts":{k:int(v[2].sum()) for k,v in data.items()},
            "classification_threshold":"argmax","mask_threshold":.5,
            "params":sum(v.size for v in model.params.values()),
            "test":evaluate(model,data["test"]),
            "limitations":"Educational 2D prototype; no clinical validation; synthetic performance does not estimate real MRI accuracy."}
    if mode=="synthetic":
        result["synthetic_test_seed_start"]=offset+args.n_train+args.n_val
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    with (args.out/"history.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(history[0]))
        writer.writeheader(); writer.writerows(history)
    save_training_plot(history,args.out/"training_history.png",source)
    save_confusion(result["test"],args.out/"confusion_matrix.png",source)
    save_examples(model,data["test"],args.out/"sample_predictions.png",source)
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
