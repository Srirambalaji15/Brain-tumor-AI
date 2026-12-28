"""A compact, trainable U-Net-style CNN built from NumPy operations.

One downsampling level, skip connection, pixel-wise mask head and a
global max + average pooling classification head. Explicit backpropagation
keeps the implementation runnable on a CPU without a deep learning runtime.
"""
import numpy as np

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))

def softmax(x):
    e=np.exp(x-x.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)

def conv(x,w,b):
    n,h,l,c=x.shape
    k=w.shape[0]
    p=k//2
    padded=np.pad(x,((0,0),(p,p),(p,p),(0,0)))
    windows=np.lib.stride_tricks.sliding_window_view(padded,(k,k),axis=(1,2))
    patches=windows.transpose(0,1,2,4,5,3).reshape(n*h*l,k*k*c)
    z=(patches@w.reshape(-1,w.shape[-1])+b).reshape(n,h,l,-1)
    return z,(x.shape,patches)

def conv_backward(d,w,cache):
    (n,h,l,c),patches=cache
    k=w.shape[0]; p=k//2
    flat=d.reshape(-1,d.shape[-1])
    dw=(patches.T@flat).reshape(w.shape)
    db=flat.sum(axis=0)
    dxpatch=(flat@w.reshape(-1,w.shape[-1]).T).reshape(n,h,l,k,k,c)
    padded=np.zeros((n,h+2*p,l+2*p,c),dtype=np.float32)
    for i in range(k):
        for j in range(k):
            padded[:,i:i+h,j:j+l,:]+=dxpatch[:,:,:,i,j,:]
    return padded[:,p:p+h,p:p+l],dw,db

class TinyUNet:
    def __init__(self,seed=42):
        rng=np.random.default_rng(seed)
        self.params={}
        for name,k,i,o in [("enc",3,1,6),("bottleneck",3,6,10),("dec",3,16,8),("mask",1,8,1)]:
            self.params[name+"_w"]=(rng.standard_normal((k,k,i,o))*np.sqrt(2/(k*k*i))).astype(np.float32)
            self.params[name+"_b"]=np.zeros(o,np.float32)
        self.params["class_w"]=(rng.standard_normal((20,2))*.2).astype(np.float32)
        self.params["class_b"]=np.zeros(2,np.float32)

    def forward(self,x,cache=False):
        p=self.params
        z1,c1=conv(x,p["enc_w"],p["enc_b"]); a1=np.maximum(z1,0)
        n,h,w,c=a1.shape
        pooled=a1.reshape(n,h//2,2,w//2,2,c).mean(axis=(2,4))
        z2,c2=conv(pooled,p["bottleneck_w"],p["bottleneck_b"]); a2=np.maximum(z2,0)
        up=a2.repeat(2,axis=1).repeat(2,axis=2)
        joined=np.concatenate([a1,up],axis=-1)
        z3,c3=conv(joined,p["dec_w"],p["dec_b"]); a3=np.maximum(z3,0)
        mask_logits,c4=conv(a3,p["mask_w"],p["mask_b"])
        feats=np.concatenate([a2.mean((1,2)),a2.max((1,2))],axis=-1)
        cls_logits=feats@p["class_w"]+p["class_b"]
        result=(softmax(cls_logits),sigmoid(mask_logits))
        if cache:
            return *result,(a1,a2,a3,feats,c1,c2,c3,c4)
        return result

    def class_activation_gradient(self,a2,dlogit):
        w=self.params["class_w"]
        df=dlogit@w.T
        spatial=a2.shape[1]*a2.shape[2]
        grad=np.broadcast_to(df[:,:10,None,None].transpose(0,2,3,1)/spatial,a2.shape).copy()
        flat=a2.reshape(a2.shape[0],spatial,10)
        idx=flat.argmax(axis=1)
        for i in range(a2.shape[0]):
            grad.reshape(a2.shape[0],spatial,10)[i,idx[i],np.arange(10)]+=df[i,10:]
        return grad

    def loss_and_grads(self,x,y,mask,pos_weight=6.,seg_weight=1.):
        probs,pred,cache=self.forward(x,True)
        a1,a2,a3,feats,c1,c2,c3,c4=cache
        n=len(x)
        onehot=np.eye(2,dtype=np.float32)[y]
        classification=-np.log(np.maximum(probs[np.arange(n),y],1e-7)).mean()
        weights=np.where(mask>0,pos_weight,1.).astype(np.float32)
        clipped=np.clip(pred,1e-7,1-1e-7)
        segmentation=-(weights*(mask*np.log(clipped)+(1-mask)*np.log(1-clipped))).mean()
        dl=(probs-onehot)/n
        dm=seg_weight*weights*(pred-mask)/mask.size
        g={}
        g["class_w"]=feats.T@dl; g["class_b"]=dl.sum(axis=0)
        da2=self.class_activation_gradient(a2,dl)
        da3,g["mask_w"],g["mask_b"]=conv_backward(dm,self.params["mask_w"],c4)
        dj,g["dec_w"],g["dec_b"]=conv_backward(da3*(a3>0),self.params["dec_w"],c3)
        da1=dj[...,:6].copy()
        n,h,w,_=dj.shape
        da2+=dj[...,6:].reshape(n,h//2,2,w//2,2,10).sum(axis=(2,4))
        dp,g["bottleneck_w"],g["bottleneck_b"]=conv_backward(da2*(a2>0),self.params["bottleneck_w"],c2)
        da1+=dp.repeat(2,axis=1).repeat(2,axis=2)/4
        _,g["enc_w"],g["enc_b"]=conv_backward(da1*(a1>0),self.params["enc_w"],c1)
        return float(classification+seg_weight*segmentation),g

    def gradcam(self,x,class_index):
        """Grad-CAM of selected class logit at the bottleneck (not causal proof)."""
        if class_index not in (0,1) or len(x)!=1:
            raise ValueError("Provide one image and class index 0 or 1")
        _,_,cache=self.forward(x,True)
        a2=cache[1]
        dl=np.zeros((1,2),np.float32); dl[0,class_index]=1
        gradients=self.class_activation_gradient(a2,dl)
        alpha=gradients.mean((1,2),keepdims=True)
        cam=np.maximum((alpha*a2).sum(axis=-1)[0],0)
        if cam.max()>cam.min():
            cam=(cam-cam.min())/(cam.max()-cam.min())
        else:
            cam=np.zeros_like(cam)
        return cam.repeat(2,axis=0).repeat(2,axis=1)

    def save(self,path):
        np.savez_compressed(path,**self.params)

    @classmethod
    def load(cls,path):
        model=cls()
        with np.load(path,allow_pickle=False) as data:
            for key in model.params:
                if data[key].shape!=model.params[key].shape or not np.isfinite(data[key]).all():
                    raise ValueError(f"Incompatible weights: {key}")
                model.params[key]=data[key].astype(np.float32)
        return model

class Adam:
    def __init__(self,params,lr=.003):
        self.lr=lr; self.step=0
        self.m={k:np.zeros_like(v) for k,v in params.items()}
        self.v={k:np.zeros_like(v) for k,v in params.items()}

    def update(self,params,grads):
        self.step+=1
        for key,p in params.items():
            g=grads[key]
            self.m[key]=.9*self.m[key]+.1*g
            self.v[key]=.999*self.v[key]+.001*g*g
            a=self.m[key]/(1-.9**self.step)
            b=self.v[key]/(1-.999**self.step)
            p-=self.lr*a/(np.sqrt(b)+1e-8)
