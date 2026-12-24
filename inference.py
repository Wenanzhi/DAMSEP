"""Separate one 8 kHz mono WAV and decode the two estimated room responses."""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

from look2hear.models import SPMamba
from look2hear.rir_decoder import decode_responses


ROOT = Path(__file__).resolve().parent


def load_model(checkpoint, device):
    config = yaml.safe_load((ROOT / "configs/damsep.yml").read_text())
    model = SPMamba(**config)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def separate(model, waveform):
    device = next(model.parameters()).device
    mixture = torch.as_tensor(waveform, device=device, dtype=torch.float32)
    output = model(mixture[None])
    return {
        "reverberant": output["x_sep"][0].cpu().numpy(),
        "clean": output["x_derev"][0].cpu().numpy(),
        "rir": decode_responses(output["rir"], model.sample_rate),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="8 kHz mono mixture WAV")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "damsep.pth")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda:0", help="CUDA device, e.g. cuda:1")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"Download damsep.pth from GitHub Releases or set --checkpoint ({args.checkpoint})")
    if not args.input.is_file():
        parser.error(f"Input file not found: {args.input}")
    wave, rate = sf.read(args.input, dtype="float32")
    if rate != 8000 or wave.ndim != 1:
        parser.error("Use a mono WAV sampled at 8000 Hz")
    if wave.size < 512 or not np.isfinite(wave).all() or wave.std() == 0:
        parser.error("Use at least 512 finite, non-constant samples")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("This Mamba model requires a CUDA GPU")

    folder = args.output_dir / args.input.stem
    paths = {name: folder / (name + ".wav") for name in ("reverberant", "clean", "rir")}
    if any(p.resolve() == args.input.resolve() for p in paths.values()):
        parser.error("Select an output directory separate from the input")
    if not args.overwrite and any(p.exists() for p in paths.values()):
        parser.error(f"Output files already exist in {folder}. Use --overwrite to replace them")

    model = load_model(args.checkpoint, device)
    outputs = separate(model, wave)
    if not all(np.isfinite(y).all() for y in outputs.values()):
        raise RuntimeError("Model produced non-finite values")
    folder.mkdir(parents=True, exist_ok=True)
    for name, output in outputs.items():
        sf.write(paths[name], output.T, rate, subtype="FLOAT")
        print(paths[name])


if __name__ == "__main__":
    main()
