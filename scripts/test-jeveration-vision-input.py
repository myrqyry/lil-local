import importlib.util
import pathlib
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location("vision_input",pathlib.Path(__file__).with_name("jeveration-vision-input.py"))
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

class VisionInputTests(unittest.TestCase):
    def test_order_and_normalization(self):
        # Four distinct patches per merged cell; three distinct channels.
        y,x=np.indices((64,64))
        image=np.stack(((y//16)*4+x//16, x%16, y%16),axis=-1).astype(np.uint8)
        result=module.patchify(image)
        self.assertEqual(result.shape,(16,1536))
        for index,(py,px) in enumerate([(r+dy,c+dx) for r in (0,2) for c in (0,2) for dy in range(2) for dx in range(2)]):
            expected=image[py*16:(py+1)*16,px*16:(px+1)*16].transpose(2,0,1).astype(np.float32)/np.float32(127.5)-np.float32(1)
            np.testing.assert_array_equal(result[index].reshape(3,2,16,16)[:,0],expected)
            np.testing.assert_array_equal(result[index].reshape(3,2,16,16)[:,1],expected)
    def test_bad_input(self):
        for image in (np.zeros((33,64,3),np.uint8),np.zeros((64,64,4),np.uint8),np.zeros((64,64,3),np.float32)):
            with self.assertRaises(ValueError):module.patchify(image)
    def test_full_resolution(self):
        self.assertEqual(module.patchify(np.zeros((512,512,3),np.uint8)).shape,(1024,1536))

if __name__=="__main__":unittest.main()
