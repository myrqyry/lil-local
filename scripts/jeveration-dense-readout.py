"""Independent fixed-grid dense map assembly; no learned weights or inference.

Follows pinned Jeveration dense.py: tent-weighted overlap-add, then
resize raw maps before classification/depth/normal conversion.
"""
import numpy as np

def assemble(windows,channels):
    if channels not in (1,3,13) or windows.shape!=(432,256*channels) or not np.isfinite(windows).all():
        raise ValueError("Invalid dense window tensor")
    p,w=8,16
    t=1-np.abs(np.arange(w,dtype=np.float32)+.5-p)/p
    weight=t[:,None]*t[None,:]
    cells=windows.astype(np.float32,copy=False).reshape(18,24,w,w,channels)
    num=np.zeros((144+8,192+8,channels),np.float32)
    den=np.zeros((144+8,192+8),np.float32)
    for r in range(18):
        for c in range(24):
            ys,xs=slice(r*p,r*p+w),slice(c*p,c*p+w)
            num[ys,xs]+=cells[r,c]*weight[...,None]
            den[ys,xs]+=weight
    return (num[4:-4,4:-4]/den[4:-4,4:-4,None]).transpose(2,0,1)

def predictions(task,raw):
    count={"seg":13,"depth":1,"normal":3}.get(task)
    if count is None or raw.ndim!=3 or raw.shape[0]!=count or not np.isfinite(raw).all():
        raise ValueError("Invalid dense raw map")
    if task=="seg":return raw.argmax(0)
    if task=="depth":return np.exp(np.clip(raw[0],-5,5))
    return (raw/np.maximum(np.linalg.norm(raw,axis=0),1e-12)).transpose(1,2,0)
