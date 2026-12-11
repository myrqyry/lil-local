import importlib.util
import pathlib
import unittest
import numpy as np
import onnx
from onnx import numpy_helper

spec=importlib.util.spec_from_file_location("extend",pathlib.Path(__file__).with_name("jeveration-extend-backbone.py"))
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

class DenseBackboneTests(unittest.TestCase):
    def test_dense_mask_and_slice_contract(self):
        from onnx import helper
        nodes=[helper.make_node("Constant",[],["count"],name="/Constant_4",value=numpy_helper.from_array(np.array(128,dtype=np.int64))),
               helper.make_node("Sub",["length","count"],["start"],name="/Sub"),
               helper.make_node("Constant",[],["slice_start"],name="/Constant_15",value=numpy_helper.from_array(np.array([-128],dtype=np.int64))),
               helper.make_node("Slice",["hidden_in","slice_start","end","axis","step"],["hidden"],name="/Slice")]
        model=helper.make_model(helper.make_graph(nodes,"contract",[],[]))
        mod.set_decision_count(model,432,True)
        self.assertEqual(numpy_helper.to_array(model.graph.node[0].attribute[0].t).item(),432)
        self.assertEqual(numpy_helper.to_array(model.graph.node[2].attribute[0].t).tolist(),[-432])
    def test_unexpected_mask_refuses(self):
        from onnx import helper
        model=helper.make_model(helper.make_graph([],"unknown",[],[]))
        with self.assertRaises(ValueError):mod.set_decision_count(model,432,False)
if __name__=="__main__":unittest.main()
