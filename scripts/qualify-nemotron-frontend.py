"""Compare the JS log-mel frontend to the published Torch/Slaney math.

Requires torch, transformers, numpy, soundfile and workspace tsx.
The input must be a local mono 16 kHz recording. No model download.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf
import torch
from transformers.audio_utils import mel_filter_bank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    torch.set_num_threads(2)
    pcm, rate = sf.read(args.audio, dtype="float32")
    assert rate == 16000 and pcm.ndim == 1 and len(pcm) > 0
    assert np.isfinite(pcm).all()
    waveform = torch.from_numpy(pcm)
    emphasized = torch.cat([waveform[:1], waveform[1:] - .97 * waveform[:-1]])
    stft = torch.stft(emphasized, 512, hop_length=160, win_length=400,
                      window=torch.hann_window(400, periodic=False),
                      return_complex=True, pad_mode="constant", center=True)
    filters = mel_filter_bank(257, 128, 0., 8000., 16000,
                              norm="slaney", mel_scale="slaney")
    reference = torch.log(torch.from_numpy(filters.T.astype(np.float32))
                          @ stft.abs().square() + 2**-24).numpy()
    # Compare the raw features, prior to the official attention-mask stage.
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        pcm.astype("<f4").tofile(p / "input.f32")
        subprocess.run([str(root / "node_modules/.bin/tsx"), "-e", """
import {readFileSync,writeFileSync} from 'node:fs';
import {logMelSpectrogram} from './packages/nemotron-asr/src/audio.ts';
const [input,output]=process.argv.slice(1);
const b=readFileSync(input);
const x=new Float32Array(b.buffer,b.byteOffset,b.byteLength/4);
writeFileSync(output,Buffer.from(logMelSpectrogram(x).data.buffer));
""", str(p / "input.f32"), str(p / "output.f32")], cwd=root, check=True)
        actual = np.fromfile(p / "output.f32", dtype="<f4")
    assert actual.size == reference.size
    error = actual.reshape(reference.shape) - reference
    rms = float(np.sqrt(np.mean(error**2)))
    max_abs = float(np.max(np.abs(error)))
    print(f"shape={reference.shape}, RMS={rms:.8g}, max_abs={max_abs:.8g}")
    assert rms <= 1e-4 and max_abs <= 0.005, "frontend numerical mismatch"


if __name__ == "__main__":
    main()
