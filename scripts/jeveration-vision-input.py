#!/usr/bin/env python3
"""Pinned Jeveration vision input, single RGB uint8 image; no implicit resize."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image

def patchify(image):
    if image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
        raise ValueError("Expected RGB uint8 HWC image")
    h,w,_=image.shape
    if not h or not w or h%32 or w%32:
        raise ValueError("Dimensions must be nonzero multiples of 32")
    # Equivalent to official prompts.patchify: merge-cell raster order,
    # patch row/column, channel, duplicated temporal frame, pixel row/column.
    v=image.transpose(2,0,1).astype(np.float32)/np.float32(127.5)-np.float32(1)
    v=v.reshape(3,h//32,2,16,w//32,2,16).transpose(1,4,2,5,0,3,6)
    return np.ascontiguousarray(np.repeat(v[...,None,:,:],2,axis=-3).reshape(-1,1536),dtype="<f4")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image",type=Path);parser.add_argument("output",type=Path)
    a=parser.parse_args()
    with Image.open(a.image) as im:
        if im.size!=(512,512):raise ValueError("Qualification requires an exact 512x512 image")
        pixels=patchify(np.asarray(im.convert("RGB")))
    with a.output.open("xb") as f:f.write(pixels.tobytes())

if __name__=="__main__":main()
