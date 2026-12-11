"""Check actual dense readouts against the pinned official EMA weights.

Reconstruct raw windows, resize to the original image before prediction,
write numeric maps and diagnostic RGB PNGs. Never run on surrogate weights.
"""
import argparse
import collections
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

def load_module(filename):
    spec=importlib.util.spec_from_file_location(filename,Path(__file__).with_name(filename+".py"))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
heads=load_module("jeveration-export-dense-heads")
readout=load_module("jeveration-dense-readout")
verify=load_module("jeveration-verify-dense-components")

PALETTE=np.array([[230,159,0],[204,121,167],[240,228,186],[213,94,0],[166,118,82],[86,180,233],[0,158,115],[240,200,60],[180,70,110],[120,90,200],[40,40,40],[200,205,215],[110,200,230]],dtype=np.uint8)
DEPTH_RAMP=np.array([[252,253,191],[252,137,97],[183,55,121],[81,18,124],[0,0,4]],dtype=np.float32)
NYU13=("bed","books","ceiling","chair","floor","furniture","objects","picture","sofa","table","tv","wall","window")
def view(task,pred):
    if task=="seg":return PALETTE[pred]
    if task=="normal":return ((np.clip(pred,-1,1)+1)*127.5).astype(np.uint8)
    lo,hi=np.percentile(pred,[2,98])
    v=np.clip((pred-lo)/max(float(hi-lo),1e-3),0,1)*4
    i=np.minimum(v.astype(int),3);f=(v-i)[...,None]
    return (DEPTH_RAMP[i]*(1-f)+DEPTH_RAMP[i+1]*f).astype(np.uint8)

def read(path,shape):
    data=np.fromfile(path,dtype="<f4").reshape(shape)
    if not np.isfinite(data).all():raise ValueError(f"Nonfinite tensor {path}")
    return data
def compare(a,b,name):
    np.testing.assert_allclose(a,b,rtol=2e-4,atol=5e-4,err_msg=name)
    return float(np.max(np.abs(a-b)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path);p.add_argument("graphs",type=Path);p.add_argument("image",type=Path)
    p.add_argument("task",choices=heads.CHANNELS);p.add_argument("results",type=Path)
    a=p.parse_args()
    if a.checkpoint.stat().st_size!=heads.SIZE or heads.sha(a.checkpoint)!=heads.DIGEST:raise ValueError("Official checkpoint integrity failed")
    verify.verify_graphs(a.graphs)
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True,mmap=True)
    query,task_heads=heads.modules_from_weights(ck["ema"]);del ck
    c=heads.CHANNELS[a.task];w=a.results
    vis=read(w/"vision.bin",(1,432,2560));q=read(w/"learned-queries.bin",(1,432,2560))
    hidden=read(w/"hidden.bin",(1,432,2560));windows=read(w/"windows.bin",(1,432,256*c))
    with torch.no_grad():
        qe=query(torch.from_numpy(vis)).numpy()
        we=task_heads[a.task](torch.from_numpy(hidden)).numpy()
    qerr=compare(q,qe,"query");herr=compare(windows,we,"task head")
    raw=readout.assemble(windows[0],c)
    # Independently compare to official F.fold with the actual native head outputs.
    t=1-(torch.arange(16,dtype=torch.float32)+.5-8).abs()/8
    wt=(t[:,None]*t[None,:]).flatten().repeat(c).reshape(1,c*256,1)
    x=torch.from_numpy(windows).view(1,432,16,16,c).permute(0,4,2,3,1).reshape(1,c*256,432)
    kw=dict(output_size=(144,192),kernel_size=16,stride=8,padding=4)
    fold=(F.fold(x*wt,**kw)/F.fold(wt.expand(1,-1,432),**kw))
    aerr=compare(raw,fold[0].numpy(),"assemble")
    with Image.open(a.image) as im:width,height=im.size
    resized=readout.resize_raw(raw,height,width)
    expected=F.interpolate(fold,size=(height,width),mode="bilinear",align_corners=False)[0].numpy()
    rerr=compare(resized,expected,"resize")
    pred=readout.predictions(a.task,resized)
    profiles=list(w.glob("*-profile*.json"))
    if len(profiles)!=12:raise ValueError("Expected 12 graph profiles")
    for f in profiles:
        counts=collections.Counter(e.get("args",{}).get("provider") for e in json.loads(f.read_text()) if e.get("cat")=="Node" and e.get("args",{}).get("provider"))
        if counts["CUDAExecutionProvider"]<=0:raise ValueError(f"No CUDA events: {f}")
    if a.task=="seg":
        if pred.shape!=(height,width) or np.unique(pred).size<2:raise ValueError("Degenerate segmentation")
        summary={NYU13[int(i)]:int(n) for i,n in zip(*np.unique(pred,return_counts=True))}
    elif a.task=="depth":
        if pred.shape!=(height,width) or np.min(pred)<=0 or np.ptp(pred)<.01:raise ValueError("Degenerate depth")
        summary={"minMeters":float(pred.min()),"maxMeters":float(pred.max()),"medianMeters":float(np.median(pred))}
    else:
        norms=np.linalg.norm(pred,axis=-1)
        if pred.shape!=(height,width,3) or not np.allclose(norms,1,atol=1e-5) or np.std(pred,axis=(0,1)).max()<.01:
            raise ValueError("Invalid surface normals")
        summary={"maxUnitNormError":float(np.max(np.abs(norms-1)))}
    np.save(w/"prediction.npy",pred,allow_pickle=False)
    Image.fromarray(view(a.task,pred)).save(w/"prediction.png")
    result={"task":a.task,"shape":list(pred.shape),"queryMaxError":qerr,"headMaxError":herr,"assemblyMaxError":aerr,"resizeMaxError":rerr,"cudaGraphs":12,"summary":summary}
    (w/"acceptance.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
if __name__=="__main__":main()
