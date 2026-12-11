#!/usr/bin/env bash
# Explicit standalone CUDA qualification. No installation or network acquisition.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 4 || $# -gt 5 ]]; then
  echo "usage: $0 MODEL_DIR ORT_INCLUDE_DIR ORT_LIBRARY NEW_OUTPUT_DIR [PROMPT]" >&2
  exit 2
fi
model="$(realpath "$1")"
headers="$(realpath "$2")"
lib="$(realpath "$3")"
out="$(realpath -m "$4")"
[[ -d "$model" && -f "$headers/onnxruntime_cxx_api.h" && -f "$lib" && ! -e "$out" ]]
mkdir -- "$out"
bin="$out/native-smoke"
trap 'rm -f -- "$bin"' EXIT
"${CXX:-c++}" -O2 -std=c++17 -I"$headers" "$root/scripts/jeveration-native-smoke.cpp" "$lib" -Wl,-rpath,"$(dirname "$lib")" -o "$bin"
# Negative preflight: malformed input must not create an image.
printf '\000\000\000\000' > "$out/invalid.bin"
if "$bin" "$model" "$out/invalid.bin" "$out"; then
  echo 'Malformed input unexpectedly accepted' >&2
  exit 1
fi
[[ ! -e "$out/rgb.bin" && ! -e "$out/codes.bin" ]]
rm -- "$out/invalid.bin"
node "$root/scripts/jeveration-native-input.mjs" "$model" "$out/input.bin" "${5:-a small red cabin beside a turquoise lake, mountains and pine trees, digital illustration}"
"$bin" "$model" "$out/input.bin" "$out" > "$out/run.log" 2>&1 || { tail -30 "$out/run.log"; exit 1; }
python3 - "$out" <<'PY'
import collections, json, pathlib, sys, struct
from PIL import Image
p=pathlib.Path(sys.argv[1])
providers={}
for path in sorted(p.glob('*-profile*.json')):
    events=json.loads(path.read_text())
    counts=collections.Counter(e.get('args',{}).get('provider') for e in events if e.get('cat')=='Node' and e.get('args',{}).get('provider'))
    assert counts['CUDAExecutionProvider']>0, path.name
    providers[path.name.split('-profile')[0]]=dict(counts)
assert len(providers)==13
rgb=(p/'rgb.bin').read_bytes()
codes=struct.unpack('<128q',(p/'codes.bin').read_bytes())
assert len(rgb)==512*512*3 and max(rgb)-min(rgb)>=16 and all(0<=c<8192 for c in codes)
Image.frombytes('RGB',(512,512),rgb).save(p/'native-image-42.png')
receipt={'providerEvents':providers,'generation':next(l for l in (p/'run.log').read_text().splitlines() if l.startswith('NATIVE_IMAGE_OK'))}
(p/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
PY
