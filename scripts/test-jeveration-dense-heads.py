"""Dense head contracts without needing the large upstream checkpoint."""
import importlib.util
from pathlib import Path
import unittest
import torch
import torch.nn.functional as F

spec=importlib.util.spec_from_file_location("heads",Path(__file__).with_name("jeveration-export-dense-heads.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class DenseHeadsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g=torch.Generator().manual_seed(42)
        cls.sd={k:torch.randn(shape,generator=g)*.01 for k,shape in m.expected_shapes().items()}

    def test_learned_projection_and_query_sum(self):
        q,heads=m.modules_from_weights(self.sd)
        vis=torch.randn(1,432,2560,generator=torch.Generator().manual_seed(1))
        torch.testing.assert_close(q(vis),F.linear(vis,self.sd["dense_q_vis.weight"],self.sd["dense_q_vis.bias"])+self.sd["dense_queries"].unsqueeze(0))
        self.assertEqual(set(heads),{"seg","depth","normal"})

    def test_head_formula_and_channel_order(self):
        _,heads=m.modules_from_weights(self.sd)
        h=torch.randn(1,432,2560,generator=torch.Generator().manual_seed(2))
        for task,c in m.CHANNELS.items():
            s="dense_heads."+task
            ref=F.linear(F.silu(F.linear(h,self.sd[s+".0.weight"],self.sd[s+".0.bias"])),self.sd[s+".2.weight"],self.sd[s+".2.bias"])
            actual=heads[task](h)
            self.assertEqual(tuple(actual.shape),(1,432,256*c))
            torch.testing.assert_close(actual,ref)

    def test_strict_validation(self):
        for change in ("missing","shape","unexpected","nonfinite"):
            sd=dict(self.sd)
            if change=="missing":del sd["dense_queries"]
            elif change=="shape":sd["dense_queries"]=torch.zeros(1,2560)
            elif change=="unexpected":sd["dense_heads.other.weight"]=torch.zeros(1)
            else:sd["dense_q_vis.bias"]=torch.full((2560,),float("nan"))
            with self.assertRaises(ValueError):m.modules_from_weights(sd)
if __name__=="__main__":unittest.main()
