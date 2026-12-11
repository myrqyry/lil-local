"""Verify the native CUDA component outputs against exported Torch references."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import numpy as np

DIGEST="93ed4b40ac245922bb59159e8643f5444f8b028473e671227ded848eba27b694"
SHAPES={"queries":(1,432,2560),"seg":(1,432,3328),"depth":(1,432,256),"normal":(1,432,768)}

def verify_graphs(root,synthetic=False):
    data=json.loads((root/"manifest.json").read_text())
    if data["checkpoint_sha256"]!=(None if synthetic else DIGEST) or data["dtype"]!="float32":
        raise ValueError("Wrong checkpoint or fixture type")
    graphs={g["path"]:g for g in data["graphs"]}
    if len(data["graphs"])!=4 or set(graphs)!={name+".onnx" for name in SHAPES}:
        raise ValueError("Unexpected dense graph set")
    for name,shape in SHAPES.items():
        g=graphs[name+".onnx"];path=root/g["path"]
        with path.open("rb") as f:digest=hashlib.file_digest(f,"sha256").hexdigest()
        if path.stat().st_size!=g["bytes"] or digest!=g["sha256"] or tuple(g["shape"])!=shape:
            raise ValueError(f"Dense graph mismatch: {name}")

def verify_results(root,results,synthetic=False):
    verify_graphs(root,synthetic)
    receipt={}
    for name,shape in SHAPES.items():
        expected=np.fromfile(root/(name+"-reference.bin"),dtype="<f4").reshape(shape)
        actual=np.fromfile(results/(name+".bin"),dtype="<f4").reshape(shape)
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise ValueError(f"Nonfinite component: {name}")
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
        profiles=list(results.glob(name+"-profile*.json"))
        if len(profiles)!=1:raise ValueError(f"Missing or ambiguous profile: {name}")
        counts=collections.Counter(e.get("args",{}).get("provider") for e in json.loads(profiles[0].read_text()) if e.get("cat")=="Node" and e.get("args",{}).get("provider"))
        if counts["CUDAExecutionProvider"]<=0:raise ValueError(f"No CUDA node execution: {name}")
        receipt[name]={"maxAbsError":float(np.max(np.abs(actual-expected))),"providers":dict(counts)}
    return {"synthetic":synthetic,"components":receipt}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("graphs",type=Path);p.add_argument("results",type=Path,nargs="?")
    p.add_argument("--synthetic",action="store_true",help="Explicitly verify nonproduction random-weight fixtures")
    a=p.parse_args()
    if a.results is None:verify_graphs(a.graphs,a.synthetic)
    else:print(json.dumps(verify_results(a.graphs,a.results,a.synthetic),indent=2))
if __name__=="__main__":main()
