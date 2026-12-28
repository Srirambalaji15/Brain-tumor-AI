import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from brain_tumour.data import make_sample,load_manifest,SIZE
from brain_tumour.model import TinyUNet,Adam

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.model=TinyUNet(8)
        self.x=np.stack([make_sample(0)[0],make_sample(1)[0]])
        self.m=np.stack([make_sample(0)[1],make_sample(1)[1]])
        self.y=np.array([make_sample(0)[2],make_sample(1)[2]])

    def test_generator(self):
        a,m,label=make_sample(99)
        b,n,other=make_sample(99)
        self.assertTrue(np.array_equal(a,b))
        self.assertTrue(np.array_equal(m,n))
        self.assertEqual(label,other)
        self.assertEqual(a.shape,(SIZE,SIZE,1))
        self.assertEqual(int(m.any()),label)
        self.assertTrue(np.isfinite(a).all())
        self.assertTrue(np.all((a>=0)&(a<=1)))

    def test_heads_and_gradcam(self):
        p,m=self.model.forward(self.x)
        self.assertEqual(p.shape,(2,2))
        self.assertEqual(m.shape,self.m.shape)
        np.testing.assert_allclose(p.sum(1),1,atol=1e-6)
        self.assertTrue(np.all((m>=0)&(m<=1)))
        c=self.model.gradcam(self.x[:1],1)
        self.assertEqual(c.shape,(SIZE,SIZE))
        self.assertTrue(np.all((c>=0)&(c<=1)))

    def test_gradients_numerically(self):
        # Central differences on representative parameters of every head and encoder/decoder.
        _,grad=self.model.loss_and_grads(self.x,self.y,self.m)
        for key,index in [("mask_b",(0,)),("class_w",(0,0)),("dec_w",(1,1,0,0)),("bottleneck_w",(1,1,0,0)),("enc_w",(1,1,0,0))]:
            p=self.model.params[key]
            old=p[index].copy(); h=1e-3
            p[index]=old+h
            plus,_=self.model.loss_and_grads(self.x,self.y,self.m)
            p[index]=old-h
            minus,_=self.model.loss_and_grads(self.x,self.y,self.m)
            p[index]=old
            numerical=(plus-minus)/(2*h)
            self.assertAlmostEqual(float(grad[key][index]),numerical,delta=.006,msg=key)

    def test_optimizer_and_checkpoint(self):
        loss,g=self.model.loss_and_grads(self.x,self.y,self.m)
        self.assertTrue(np.isfinite(loss))
        opt=Adam(self.model.params,.001)
        previous=self.model.params["mask_b"].copy()
        opt.update(self.model.params,g)
        self.assertFalse(np.array_equal(previous,self.model.params["mask_b"]))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"model.npz"
            self.model.save(path)
            other=TinyUNet.load(path)
            for p,q in zip(self.model.forward(self.x),other.forward(self.x)):
                np.testing.assert_array_equal(p,q)

    def test_manifest_rejects_patient_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            for name in ["image_a","image_b","mask"]:
                Image.fromarray(np.zeros((SIZE,SIZE),np.uint8)).save(path/f"{name}.png")
            manifest=path/"manifest.csv"
            manifest.write_text("patient_id,split,image,mask,label\np1,train,image_a.png,mask.png,0\np1,val,image_b.png,mask.png,0\n")
            with self.assertRaisesRegex(ValueError,"Patient leakage"):
                load_manifest(manifest)

    def test_manifest_loads_valid_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)
            rows=[]
            for split in ("train","val","test"):
                for label in (0,1):
                    name=f"{split}_{label}"
                    img=np.full((SIZE,SIZE),100,np.uint8)
                    mask=np.zeros((SIZE,SIZE),np.uint8)
                    if label: mask[10:15,10:15]=255
                    Image.fromarray(img).save(path/f"{name}.png")
                    Image.fromarray(mask).save(path/f"{name}_mask.png")
                    rows.append([name,split,f"{name}.png",f"{name}_mask.png",label])
            csvpath=path/"manifest.csv"
            with csvpath.open("w",newline="") as f:
                w=csv.writer(f); w.writerow(["patient_id","split","image","mask","label"]); w.writerows(rows)
            result=load_manifest(csvpath)
            self.assertEqual(set(result),{"train","val","test"})
            for x,m,y in result.values():
                self.assertEqual(x.shape,(2,SIZE,SIZE,1)); self.assertEqual(m.shape,x.shape)
                np.testing.assert_array_equal(y,[0,1])

if __name__=="__main__":
    unittest.main()
