"""Export the learned spatial query projection and dense task heads.

Pinned Jeveration EMA checkpoint; fixed single-image ABI, FP32 reference.
No random or surrogate learned parameters in exported artifacts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torch import nn
import onnx

CHANNELS={"seg":13,"depth":1,"normal":3}
SIZE=4007527327
DIGEST="93ed4b40ac245922bb59159e8643f5444f8b028473e671227ded848eba27b694"
H=2560
Q=432
def expected_shapes():
    out={"dense_queries":(Q,H),"dense_q_vis.weight":(H,H),"dense_q_vis.bias":(H,)}
    for task,c in CHANNELS.items():
        prefix="dense_heads."+task
        out.update({prefix+".0.weight":(1024,H),prefix+".0.bias":(1024,),prefix+".2.weight":(256*c,1024),prefix+".2.bias":(256*c,)})
    return out

class Query(nn.Module):
    def __init__(self):
        super().__init__()
        self.queries=nn.Parameter(torch.zeros(Q,H))
        self.proj=nn.Linear(H,H)
    def forward(self,vision):
        return self.queries.unsqueeze(0)+self.proj(vision.float())

def modules_from_weights(sd):
    keys={k for k in sd if k=="dense_queries" or k.startswith(("dense_q_vis.","dense_heads."))}
    expected=expected_shapes()
    if keys!=set(expected):raise ValueError(f"Dense keys mismatch: missing={set(expected)-keys}, unexpected={keys-set(expected)}")
    for k,shape in expected.items():
        t=sd[k]
        if not isinstance(t,torch.Tensor) or tuple(t.shape)!=shape or not t.is_floating_point() or not torch.isfinite(t).all():
            raise ValueError(f"Invalid dense parameter {k}")
    query=Query()
    query.load_state_dict({"queries":sd["dense_queries"],"proj.weight":sd["dense_q_vis.weight"],"proj.bias":sd["dense_q_vis.bias"]},strict=True)
    heads={}
    for task,c in CHANNELS.items():
        head=nn.Sequential(nn.Linear(H,1024),nn.SiLU(),nn.Linear(1024,256*c))
        prefix="dense_heads."+task+"."
        head.load_state_dict({k.removeprefix(prefix):sd[k] for k in expected if k.startswith(prefix)},strict=True)
        heads[task]=head.eval().requires_grad_(False)
    return query.eval().requires_grad_(False),heads

def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("checkpoint",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    if a.output.exists():raise ValueError("Output directory must be new")
    if a.checkpoint.stat().st_size!=SIZE or sha(a.checkpoint)!=DIGEST:raise ValueError("Official checkpoint integrity failed")
    ck=torch.load(a.checkpoint,map_location="cpu",mmap=True,weights_only=True)
    query,heads=modules_from_weights(ck["ema"]);del ck
    export_modules(query,heads,a.output,DIGEST)

def export_modules(query,heads,output,checkpoint_sha256):
    output.mkdir()
    modules={"queries":(query,"vision","queries"),**{t:(h,"hidden","windows") for t,h in heads.items()}}
    x=torch.randn(1,Q,H,generator=torch.Generator().manual_seed(42))
    receipt=[]
    for name,(module,inp,out) in modules.items():
        path=output/(name+".onnx")
        torch.onnx.export(module,(x,),str(path),input_names=[inp],output_names=[out],opset_version=17,dynamo=False)
        onnx.checker.check_model(str(path))
        with torch.no_grad():ref=module(x)
        if not torch.isfinite(ref).all():raise ValueError("Nonfinite reference")
        ref.numpy().tofile(output/(name+"-reference.bin"))
        receipt.append({"path":path.name,"bytes":path.stat().st_size,"sha256":sha(path),"shape":list(ref.shape)})
        print("EXPORTED",name,receipt[-1],flush=True)
    x.numpy().tofile(output/"reference-input.bin")
    (output/"manifest.json").write_text(json.dumps({"checkpoint_sha256":checkpoint_sha256,"dtype":"float32","graphs":receipt},indent=2)+"\n")
if __name__=="__main__":main()
