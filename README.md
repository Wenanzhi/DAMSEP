# DAMSEP

**Distance-Aware Monaural Source Separation using Multi-RIR Estimation**

Wen Wen, Qiang Zhou, Yu Xi, Haoyu Li, Bohan Li, and Kai Yu

Submitted to ICASSP 2027.

[Paper](https://arxiv.org/abs/2609.29749) | [Code](https://github.com/Wenanzhi/DAMSEP) | [Demo](https://wenanzhi.github.io/DAMSEP/) | [Weights](https://github.com/Wenanzhi/DAMSEP/releases/download/v1.0.0/damsep.pth)

DAMSEP takes a single-microphone recording of two sources and estimates their
reverberant signals, clean signals and acoustic responses. The two output
channels follow the model's near/far order.

![DAMSEP architecture](assets/damsep_architecture.png)

## Installation

The reference environment uses Linux, Python 3.9, PyTorch 2.0 and an NVIDIA
GPU. Install PyTorch first so Mamba can detect it. Building Mamba from source
requires a compatible CUDA toolkit and C++ compiler.

```bash
git clone https://github.com/Wenanzhi/DAMSEP.git
cd DAMSEP
conda create -n damsep python=3.9 pip -y
conda activate damsep
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation mamba-ssm==1.2.0.post1
```

## Inference

Run these commands from the repository root to download the
[pretrained weights](https://github.com/Wenanzhi/DAMSEP/releases/tag/v1.0.0)
and process a mixture. Replace the input path with an 8 kHz mono WAV.
A four-second clip is a good starting point.

```bash
curl -fL https://github.com/Wenanzhi/DAMSEP/releases/download/v1.0.0/damsep.pth -o damsep.pth
python inference.py /path/to/mixture.wav --output-dir outputs
```

For `mixture.wav`, the script writes three two-channel, floating-point WAVs
to `outputs/mixture/`.

| File | Contents |
| --- | --- |
| `reverberant.wav` | Separated reverberant sources, with the original duration |
| `clean.wav` | Dereverberated sources, with the original duration |
| `rir.wav` | Effective impulse responses decoded from the estimated complex CTFs |

The sweep decoder retains 2.5 ms before each response peak and one second
from the peak. The responses are peak-aligned, so they do not preserve absolute
propagation delays. Use `--checkpoint` for a custom weights path, `--device`
to select a CUDA device, and `--overwrite` to replace existing outputs.

## Citation

```bibtex
@misc{wen2026damsep,
  title  = {DAMSEP: Distance-Aware Monaural Source Separation using Multi-RIR Estimation},
  author = {Wen, Wen and Zhou, Qiang and Xi, Yu and Li, Haoyu and Li, Bohan and Yu, Kai},
  year   = {2026},
  eprint = {2609.29749},
  archivePrefix = {arXiv},
  primaryClass = {eess.AS},
  url    = {https://arxiv.org/abs/2609.29749}
}
```

## License

This project adapts [SPMamba](https://github.com/JusperLee/SPMamba) and uses
the [Apache License 2.0](LICENSE). Components derived from
[Rec-RIR](https://github.com/Audio-WestlakeU/Rec-RIR) retain their
[MIT license](licenses/Rec-RIR-LICENSE).
