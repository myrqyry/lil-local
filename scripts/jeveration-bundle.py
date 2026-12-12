"""Build a read-only-by-convention local Jeveration folder using verified hard links.

All roots must be on a filesystem supporting hard links to the output.
No copying, downloading, modifying originals, or replacing an existing bundle.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

def build_bundle(entries,output):
    if os.path.lexists(output):raise FileExistsError(output)
    paths=set()
    for a,src in entries:
        path=Path(a["path"])
        if path.is_absolute() or ".." in path.parts or path in paths:raise ValueError("Invalid asset path")
        paths.add(path)
        if not src.is_file() or src.stat().st_size!=a["bytes"]:raise ValueError(f"Asset size or existence: {src}")
        h=hashlib.sha256() if "sha256" in a else hashlib.sha1()
        if "sha256" not in a:h.update(f'blob {a["bytes"]}\0'.encode())
        with src.open("rb") as f:
            while block:=f.read(4*1024*1024):h.update(block)
        if h.hexdigest()!=a.get("sha256",a.get("gitBlobSha1")):raise ValueError(f"Asset digest: {src}")
    # Exclusive creation; never remove a preexisting destination.
    output.mkdir()
    try:
        for a,src in entries:
            dest=output/a["path"];dest.parent.mkdir(parents=True,exist_ok=True)
            os.link(src.resolve(),dest)
        (output/"bundle-info.json").write_text(json.dumps({"layout":"jeveration-local-v1","files":len(entries),"logicalBytes":sum(a["bytes"] for a,_ in entries)},indent=2)+"\n")
    except BaseException:
        shutil.rmtree(output)
        raise

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path);p.add_argument("conditional",type=Path);p.add_argument("dense",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]/"packages/jeveration/src"
    read=lambda name:json.loads((root/name).read_text())
    entries=[(x,a.base/x["path"]) for x in read("assets.json")["assets"]]
    entries += [(x,a.conditional/x["path"].removeprefix("conditional/")) for x in read("conditional-assets.json")]
    entries += [(x,a.dense/x["path"].removeprefix("dense/")) for x in read("dense-assets.json")]
    build_bundle(entries,a.output)
    print(f"Bundle ready: {len(entries)} verified asset hard links; {sum(x['bytes'] for x,_ in entries)} logical bytes")
if __name__=="__main__":main()
