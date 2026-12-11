"""Experimental official SourceDecoder export using exact pinned local inputs."""
import argparse
import ast
import hashlib
import importlib.util
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import numpy_helper
from omegaconf import OmegaConf
import torch
from torch import nn

def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Incorrect pinned asset: {path}")

def load_source_class(root):
    source=root/"jeveration/tokenizer.py"
    blocks=root/"jeveration/third_party/tatitok/modeling/modules/blocks.py"
    verify(source,"ec6582ef8a69434bb6252b968f50529cd171f6c74b42b25e30c73cf0acad00a9")
    verify(blocks,"1ca195ee8ed6d36a4e93e8327d501d3c19de5200a98164685c066202ce8baea4")
    spec=importlib.util.spec_from_file_location("pinned_blocks",blocks)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Only use the official decoder definition; avoid importing the full VLM.
    tree=ast.parse(source.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="SourceDecoder")
    namespace={"torch":torch,"nn":nn,"TATiTokDecoder":module.TATiTokDecoder}
    exec(compile(ast.Module(body=[cls],type_ignores=[]),str(source),"exec"),namespace)
    return namespace["SourceDecoder"]

class Wrapper(nn.Module):
    def __init__(self,decoder,book):
        super().__init__()
        self.decoder=decoder
        self.register_buffer("codebook",book)
    def forward(self,codes,text_guidance,source,task):
        z=self.codebook[codes].permute(0,2,1).unsqueeze(2)
        return self.decoder(z,text_guidance.half(),source.half(),task).float()

def input_tensor(path,dtype,shape):
    a=np.fromfile(path,dtype=dtype)
    if a.size!=int(np.prod(shape)):
        raise ValueError(f"Incorrect fixture size {path}")
    return torch.from_numpy(a.reshape(shape))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("base",type=Path)
    a=p.parse_args()
    w=a.work
    checkpoint=w/"source_decoder512.pt"
    verify(checkpoint,"881c0919dfbb2a454d601ef7b2b253b13e97a50d0aa1e6209aa34d76bd76ffb3")
    verify(w/"tatitok-config.json","7611ddacb574d38f8da14eddc840cbf5635b19311c052117755faca8092e4c99")
    import json
    manifest=json.loads((Path(__file__).resolve().parents[1]/"packages/jeveration/src/assets.json").read_text())
    specs={x["path"]:x for x in manifest["assets"]}
    for name in ("decoder_fp16.onnx","decoder_fp16.onnx_data"):
        verify(a.base/name,specs[name]["sha256"])
    output=w/"source_decoder_fp16.onnx"
    if output.exists():raise ValueError("Refusing to overwrite existing export")
    cfg=OmegaConf.load(w/"tatitok-config.json")
    cfg.dataset.preprocessing.crop_size=512
    source_class=load_source_class(w/"upstream")
    decoder=source_class(cfg)
    ck=torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=True)
    decoder.load_state_dict(ck.get("ema_plain",ck),strict=True)
    del ck
    print("STRICT_WEIGHTS_OK",flush=True)
    graph=onnx.load(str(a.base/"decoder_fp16.onnx"),load_external_data=False)
    book=next(t for t in graph.graph.initializer if t.name=="codebook")
    book=torch.from_numpy(numpy_helper.to_array(book,base_dir=str(a.base)).copy()).half()
    assert book.shape==(8192,64)
    model=Wrapper(decoder.eval().requires_grad_(False),book).half().cuda()
    torch.set_grad_enabled(False)
    base=w.parent/"conditional-codes.M5Jpfa"
    def fixture(code,style,image,task):
        codes=input_tensor(base/code/"codes.bin","<i8",(1,128))
        guide=input_tensor(w/(style+"-guidance")/"guidance.bin","<f4",(1,77,768))
        source=input_tensor(w/(image+".rgb"),"u1",(1,512,512,3)).permute(0,3,1,2).float()/255
        return tuple(v.cuda() for v in (codes,guide,source,torch.tensor([task],dtype=torch.int64)))
    cases=[("anime","a","anime","cabin",4),("octopus","b","anime","octopus",4),("watercolor","c","watercolor","cabin",4),("different_source","a","anime","octopus",4),("different_task","a","anime","cabin",3)]
    for name,code,style,image,task in cases:
        args=fixture(code,style,image,task)
        y=model(*args).cpu().numpy()
        if not np.isfinite(y).all() or y.shape!=(1,3,512,512):raise ValueError("Invalid reference")
        y.tofile(w/(name+"-torch.bin"))
        print("TORCH_REFERENCE",name,float(y.min()),float(y.max()),flush=True)
    args=fixture("a","anime","cabin",4)
    torch.onnx.export(model,args,str(output),input_names=["codes","text_guidance","source","task"],output_names=["image"],opset_version=17,dynamo=False,do_constant_folding=True)
    onnx.checker.check_model(str(output))
    print("EXPORT_OK",output.stat().st_size,flush=True)
if __name__=="__main__":main()
