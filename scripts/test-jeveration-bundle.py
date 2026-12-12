import importlib.util
import hashlib
from pathlib import Path
import tempfile
import unittest
spec=importlib.util.spec_from_file_location("bundle",Path(__file__).with_name("jeveration-bundle.py"))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class BundleTests(unittest.TestCase):
    def test_links_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/"source";src.write_bytes(b"hello")
            spec={"path":"sub/model","bytes":5,"sha256":hashlib.sha256(b"hello").hexdigest()}
            out=root/"bundle";m.build_bundle([(spec,src)],out)
            self.assertTrue((out/"sub/model").samefile(src))
            with self.assertRaises(FileExistsError):m.build_bundle([(spec,src)],out)
    def test_bad_hash_does_not_publish(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);src=root/"source";src.write_bytes(b"hello")
            with self.assertRaises(ValueError):m.build_bundle([({"path":"x","bytes":5,"sha256":"bad"},src)],root/"bundle")
            self.assertFalse((root/"bundle").exists())
if __name__=="__main__":unittest.main()
