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

def resize_raw(raw,height,width):
    """Half-pixel bilinear resize, matching official align_corners=False."""
    if raw.ndim!=3 or raw.shape[1]==0 or raw.shape[2]==0 or not isinstance(height,int) or not isinstance(width,int) or not (1<=height<=4096 and 1<=width<=4096) or not np.isfinite(raw).all():
        raise ValueError("Invalid dense resize dimensions or raw map")
    _,h,w=raw.shape
    def axis(n,out):
        x=(np.arange(out,dtype=np.float32)+np.float32(.5))*np.float32(n/out)-np.float32(.5)
        x=np.clip(x,0,n-1)
        i=x.astype(np.int32)
        return i,np.minimum(i+1,n-1),x-i.astype(np.float32)
    y0,y1,fy=axis(h,height)
    x0,x1,fx=axis(w,width)
    a=raw[:,y0,:]*(1-fy[None,:,None])+raw[:,y1,:]*fy[None,:,None]
    return a[:,:,x0]*(1-fx[None,None,:])+a[:,:,x1]*fx[None,None,:]
