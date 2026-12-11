"""Check native decoder results against actual FP16 Torch reference tensors."""
import collections
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

w=Path(sys.argv[1])
def read(p):
    return np.fromfile(p,dtype="<f4").reshape(3,512,512)
a=read(w/"native-anime/image.bin")
receipt={}
for name in ("anime","octopus","watercolor","different_source","different_task","repeat"):
    p=w/("native-"+name)
    x=read(p/"image.bin")
    r=read(w/(("anime" if name=="repeat" else name)+"-torch.bin"))
    diff=np.abs(x-r)
    mae=float(diff.mean())
    maximum=float(diff.max())
    sensitivity=float(np.abs(x-a).mean())
    rgb=(np.clip(x.transpose(1,2,0),0,1)*255+.5).astype(np.uint8)
    if not (np.isfinite(x).all() and mae<.002 and maximum<.025 and np.std(rgb)>10):
        raise ValueError(f"Parity or output quality gate failed: {name}")
    if name=="repeat" and not np.array_equal(x,a):
        raise ValueError("Repeat differs")
    if name in ("different_source","different_task") and sensitivity<=.005:
        raise ValueError(f"No conditioning sensitivity: {name}")
    providers={}
    files=list(p.glob("*.json"))
    if len(files)!=2:raise ValueError("Missing profiles")
    for f in files:
        c=collections.Counter(e.get("args",{}).get("provider") for e in json.loads(f.read_text()) if e.get("cat")=="Node" and e.get("args",{}).get("provider"))
        if c["CUDAExecutionProvider"]<=0:raise ValueError(f"No CUDA execution: {f}")
        providers[f.name]=dict(c)
    Image.fromarray(rgb).save(w/(name+".png"))
    receipt[name]={"rawMAE":mae,"maxError":maximum,"deltaFromAnime":sensitivity,"providers":providers}
print(json.dumps(receipt,indent=2))
