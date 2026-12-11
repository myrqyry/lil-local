#!/usr/bin/env python3
"""Experimental 512-token image or 1024-token dense backbone derivation."""
import argparse
import copy
import hashlib
import json
import pathlib
import shutil

import onnx
from onnx import helper, numpy_helper
import numpy as np

MANIFEST = pathlib.Path(__file__).resolve().parents[1] / "packages/jeveration/src/assets.json"

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def verify(path, asset):
    require(path.stat().st_size == asset["bytes"], f"size: {path}")
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == asset["sha256"], f"digest: {path}")

def extend(model, blocks=8):
    """Preserve blocks 0..3, clone recurrent block 3 with chained state,
    and relocate terminal block 4 to the new final index.
    Pinned exporter layout only; fail on unexpected structure."""
    require(6 <= blocks <= 16, "unsupported recurrence count")
    prefixes = sorted({n.name.split("/linear_attn/")[0] + "/linear_attn/"
                       for n in model.graph.node if "/linear_attn/" in n.name})
    require(len(prefixes) == 3, "expected three linear attention layers")
    for prefix in prefixes:
        nodes = list(model.graph.node)
        by_name = {n.name: n for n in nodes}
        get = lambda s: by_name[prefix + s]
        index = lambda s: next(i for i, n in enumerate(nodes) if n.name == prefix+s)
        # The full recurrence with previous state, output and updated state.
        begin, end = index("Gather_43"), index("Gather_50")
        template = nodes[begin:end]
        require(len(template) == 33 and template[-1].name == prefix+"Add_16", "unexpected recurrence")
        old_index = get("Gather_43").input[1]
        old_state = get("Add_14").output[0]
        next_state = get("Add_16").output[0]
        require(get("MatMul_31").input[1] == old_state, "unexpected state input")
        require(get("MatMul_36").input[1] == next_state, "unexpected terminal input")
        old_terminal_index = get("Gather_50").input[1]
        producers = {o: n for n in nodes for o in n.output}
        for value, expected in [(old_index, 3), (old_terminal_index, 4)]:
            n = producers[value]
            require(n.op_type == "Constant" and numpy_helper.to_array(n.attribute[0].t).item() == expected, "unexpected gather index")
        extra = []
        previous = next_state
        added_outputs = []
        for block in range(4,blocks-1):
            stem = prefix + "extend_" + str(block) + "/"
            idx = stem + "index"
            extra.append(helper.make_node("Constant", [], [idx], name=idx,
                         value=numpy_helper.from_array(np.array(block, dtype=np.int64))))
            remap = {old_state: previous}
            for original in template:
                node = copy.deepcopy(original)
                node.name = stem + original.name.removeprefix(prefix)
                for j, inp in enumerate(node.input):
                    # Only the seven block-axis gathers consume the block index.
                    node.input[j] = idx if original.op_type == "Gather" and j == 1 and inp == old_index else remap.get(inp, inp)
                for j, value in enumerate(node.output):
                    remap[value] = stem + value.removeprefix(prefix)
                    node.output[j] = remap[value]
                extra.append(node)
            previous = remap[next_state]
            out = stem + "output"
            # The axis constant may occur later than the recurrence; insert own.
            axis = stem + "axis"
            extra.append(helper.make_node("Constant", [], [axis], name=axis,
                         value=numpy_helper.from_array(np.array([2], dtype=np.int64))))
            extra.append(helper.make_node("Unsqueeze", [remap[get("Add_15").output[0]], axis], [out], name=out))
            added_outputs.append(out)
        terminal = nodes[end:index("Add_17")+1]
        require(len(terminal) == 18, "unexpected terminal recurrence")
        idx = prefix+"extend_terminal_index"
        extra.append(helper.make_node("Constant", [], [idx], name=idx,
                     value=numpy_helper.from_array(np.array(blocks-1, dtype=np.int64))))
        for n in terminal:
            for j, inp in enumerate(n.input):
                if inp == next_state:
                    n.input[j] = previous
                elif n.op_type == "Gather" and j == 1 and inp == old_terminal_index:
                    n.input[j] = idx
        concat = get("Concat_28")
        require(len(concat.input)==5 and concat.input[-1]==get("Unsqueeze_69").output[0], "unexpected concat")
        last = concat.input[-1]
        del concat.input[-1]
        concat.input.extend(added_outputs+[last])
        # Shape constants for all 5-chunk reshapes and the padded length.
        for name in ("Concat_21","Concat_22","Concat_23","Concat_24","Concat_25"):
            n = producers[get(name).input[2]]
            require(n.name.startswith(prefix) and numpy_helper.to_array(n.attribute[0].t).tolist()==[5], "unexpected block shape")
            n.attribute[0].t.CopyFrom(numpy_helper.from_array(np.array([blocks],dtype=np.int64)))
        for n, old, new in [(get("Constant_42"),320,blocks*64),(producers[get("Concat_29").input[2]],320,blocks*64)]:
            a=numpy_helper.to_array(n.attribute[0].t)
            require(n.name.startswith(prefix) and a.size==1 and a.item()==old, "unexpected padded length")
            n.attribute[0].t.CopyFrom(numpy_helper.from_array(np.full(a.shape,new,dtype=a.dtype)))
        del model.graph.node[:]
        model.graph.node.extend(nodes[:end]+extra+nodes[end:])
    return model

def set_decision_count(model, count, final):
    require(count in (128,432),"unsupported decision count")
    nodes={n.name:n for n in model.graph.node}
    def replace(name, old, new, consumer, index):
        n=nodes.get(name);c=nodes.get(consumer)
        require(n is not None and c is not None and n.op_type=="Constant" and c.input[index]==n.output[0],"unexpected decision ABI")
        a=numpy_helper.to_array(n.attribute[0].t)
        require(a.size==1 and a.item()==old,"unexpected decision constant")
        n.attribute[0].t.CopyFrom(numpy_helper.from_array(np.full(a.shape,new,dtype=a.dtype)))
    replace("/Constant_4",128,count,"/Sub",1)
    if final:replace("/Constant_15",-128,-count,"/Slice",1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=pathlib.Path)
    p.add_argument("destination", type=pathlib.Path)
    p.add_argument("--dense",action="store_true",help="1024-token recurrence, 432-query mask and tail")
    args=p.parse_args()
    source=args.source.resolve()
    dest=args.destination.resolve()
    require(not dest.exists(), "destination must not exist")
    manifest=json.loads(MANIFEST.read_text())
    specs={a["path"]:a for a in manifest["assets"]}
    dest.mkdir()
    (dest/"backbone_int8").mkdir()
    result=[]
    for i in range(8):
        rel=f"backbone_int8/chunk_{i}.onnx"
        data=rel+"_data"
        for name in (rel,data):
            verify(source/name,specs[name])
        model=onnx.load(str(source/rel),load_external_data=False)
        before=[t.SerializeToString() for t in model.graph.initializer]
        extend(model,16 if args.dense else 8)
        if args.dense:set_decision_count(model,432,i==7)
        require(before==[t.SerializeToString() for t in model.graph.initializer],"weights changed")
        # ORT rejects external data resolving outside the graph directory.
        shutil.copyfile(source/data,dest/data)
        verify(dest/data,specs[data])
        onnx.save(model,str(dest/rel))
        onnx.checker.check_model(str(dest/rel))
        result.append({"path":rel,"sha256":hashlib.sha256((dest/rel).read_bytes()).hexdigest(),"external_sha256":specs[data]["sha256"]})
        print("extended",rel,flush=True)
    (dest/"derivation.json").write_text(json.dumps({"base_revision":manifest["revision"],"max_tokens":1024 if args.dense else 512,**({"decision_tokens":432} if args.dense else {}),"graphs":result},indent=2)+"\n")

if __name__=="__main__":
    main()
