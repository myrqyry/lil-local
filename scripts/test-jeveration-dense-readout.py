"""Check independent overlap-add against the official Torch F.fold construction."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
import torch
import torch.nn.functional as F

spec=importlib.util.spec_from_file_location("readout",Path(__file__).with_name("jeveration-dense-readout.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class DenseReadoutTests(unittest.TestCase):
    def test_matches_fold_for_all_channels(self):
        rng=np.random.default_rng(42)
        for c in (1,3,13):
            o=rng.standard_normal((432,256*c),dtype=np.float32)
            p=8;w=16;gh=18;gw=24
            t=1-(torch.arange(w,dtype=torch.float32)+.5-p).abs()/p
            wt=(t[:,None]*t[None,:]).flatten().repeat(c).reshape(1,c*w*w,1)
            x=torch.from_numpy(o).view(1,gh*gw,w,w,c).permute(0,4,2,3,1).reshape(1,c*w*w,gh*gw)
            kw=dict(output_size=(gh*p,gw*p),kernel_size=w,stride=p,padding=p//2)
            ref=(F.fold(x*wt,**kw)/F.fold(wt.expand(1,-1,gh*gw),**kw))[0].numpy()
            np.testing.assert_allclose(m.assemble(o,c),ref,rtol=1e-5,atol=2e-7)
    def test_predictions_match_reference(self):
        rng=np.random.default_rng(1)
        raw=rng.standard_normal((13,144,192),dtype=np.float32)
        np.testing.assert_array_equal(m.predictions("seg",raw),raw.argmax(0))
        depth=np.array([[[-10.,0.,10.]]],dtype=np.float32)
        np.testing.assert_allclose(m.predictions("depth",depth),np.exp(np.clip(depth[0],-5,5)),rtol=1e-6)
        normal=raw[:3]
        np.testing.assert_allclose(m.predictions("normal",normal),F.normalize(torch.from_numpy(normal),dim=0).permute(1,2,0).numpy(),rtol=1e-6,atol=1e-7)
        np.testing.assert_array_equal(m.predictions("normal",np.zeros((3,1,1),np.float32)),np.zeros((1,1,3)))
    def test_resize_logits_before_predictions(self):
        raw=np.array([[[2.,0.]],[[0.,4.]]]+[[[-9.,-9.]]]*11,dtype=np.float32)
        resized=m.resize_raw(raw,3,7)
        ref=F.interpolate(torch.from_numpy(raw)[None],size=(3,7),mode="bilinear",align_corners=False)[0].numpy()
        np.testing.assert_allclose(resized,ref,rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(m.predictions("seg",resized),ref.argmax(0))
        for h,w in [(0,2),(2,0)]:
            with self.assertRaises(ValueError):m.resize_raw(raw,h,w)
    def test_reject_bad_arrays(self):
        for o in [np.zeros((432,255),np.float32),np.full((432,256),np.nan,np.float32)]:
            with self.assertRaises(ValueError):m.assemble(o,1)
        with self.assertRaises(ValueError):m.predictions("other",np.zeros((1,2,2),np.float32))

if __name__=="__main__":unittest.main()
