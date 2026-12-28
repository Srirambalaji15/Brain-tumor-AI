"""Generate synthetic examples, or load an explicitly patient-split PNG manifest."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

SIZE = 48
CLASSES = ("no_simulated_lesion", "simulated_lesion")

def make_sample(seed, size=SIZE):
    """Return (image H×W×1, binary mask H×W×1, binary label).
    Generated arrays are geometric phantoms, NOT MRI scans.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(-1, 1, size), np.linspace(-1, 1, size), indexing="ij")
    cx, cy = rng.uniform(-.045, .045, 2)
    x, y = xx-cx, yy-cy
    r = np.sqrt((x/.75)**2 + (y/.9)**2)
    brain = r < 1
    texture = gaussian_filter(rng.normal(0, 1, (size,size)), 1.2)
    image = np.where(brain, .36 + .09*np.cos(20*r) + .12*texture, .02)
    # Stylised symmetric dark spaces and mild surface variation
    vent = (((x-.12)/.095)**2+(y/.21)**2 < 1) | (((x+.12)/.095)**2+(y/.21)**2 < 1)
    image[vent & brain] -= .15
    rim = (r > 1.02) & (r < 1.075)
    image[rim] += .18
    image += rng.normal(0,.025,(size,size))
    label = int(rng.random() < .55)
    mask = np.zeros_like(image, dtype=bool)
    if label:
        lx = rng.choice([-1,1])*rng.uniform(.23,.45)
        ly = rng.uniform(-.40,.40)
        rx, ry = rng.uniform(.10,.23), rng.uniform(.10,.23)
        theta = rng.uniform(0, np.pi)
        u = (x-lx)*np.cos(theta)+(y-ly)*np.sin(theta)
        v = -(x-lx)*np.sin(theta)+(y-ly)*np.cos(theta)
        angle = np.arctan2(v,u)
        dist = np.sqrt((u/rx)**2+(v/ry)**2)
        mask = (dist < 1 + .14*np.cos(3*angle+rng.uniform(0,6))) & brain
        edema = gaussian_filter(mask.astype(float), 1.1)
        image += .16*edema + rng.uniform(.24,.40)*mask
        if rng.random() < .25:
            image[(dist < .35)&mask] -= .12
    image = np.clip(gaussian_filter(image,.35),0,1).astype(np.float32)
    return image[...,None], mask.astype(np.float32)[...,None], label

def synthetic_split(n, start_seed):
    rows = [make_sample(seed) for seed in range(start_seed, start_seed+n)]
    x, masks, labels = zip(*rows)
    return np.stack(x), np.stack(masks), np.asarray(labels, dtype=np.int64)

def load_image(path, size=SIZE, mask=False):
    with Image.open(path) as im:
        im = im.convert("L").resize((size,size), Image.Resampling.NEAREST if mask else Image.Resampling.BILINEAR)
        a = np.asarray(im, dtype=np.float32)/255.
    return (a>.5).astype(np.float32)[...,None] if mask else a[...,None]

def load_manifest(path):
    """CSV columns: patient_id,split,image,mask,label. Paths are relative to CSV.
    All images must be de-identified, consistently normalised 8-bit PNGs.
    Non-zero binary masks should be exported as 255. One row per image.
    """
    path = Path(path)
    groups = {s:[] for s in ("train","val","test")}
    patient_splits = {}
    seen_images = set()
    with path.open(newline="",encoding="utf-8-sig") as handle:
        reader=csv.DictReader(handle)
        required={"patient_id","split","image","mask","label"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Manifest requires {sorted(required)}")
        for row in reader:
            pid, split = row["patient_id"].strip(), row["split"].strip()
            if not pid or split not in groups:
                raise ValueError("Patient ID and train/val/test split are required")
            if pid in patient_splits and patient_splits[pid]!=split:
                raise ValueError(f"Patient leakage across splits: {pid}")
            patient_splits[pid]=split
            label = int(row["label"])
            if label not in (0,1):
                raise ValueError("Labels must be 0 or 1")
            ip=(path.parent/row["image"]).resolve()
            if ip in seen_images:
                raise ValueError(f"Repeated image path: {ip}")
            seen_images.add(ip)
            if ip.suffix.lower()!=".png" or Path(row["mask"]).suffix.lower()!=".png":
                raise ValueError("This 2D pipeline requires image and mask PNG files")
            x=load_image(ip)
            m=load_image(path.parent/row["mask"],mask=True)
            if int(m.any()) != label:
                raise ValueError(f"Label and binary mask disagree for {ip}")
            groups[split].append((x,m,label))
    out={}
    for split, rows in groups.items():
        if not rows:
            raise ValueError(f"Empty {split} split")
        x,m,y=zip(*rows)
        if len(set(y))<2:
            raise ValueError(f"{split} split must contain both classes")
        out[split]=(np.stack(x),np.stack(m),np.asarray(y,dtype=np.int64))
    return out
