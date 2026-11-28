# Checkpoints

| File | Model | Top-1 (ImageNet-1k) | Params | MACs |
|---|---|---|---|---|
| nact_78p0.pth | NACFormer-T | 78.0 | 5.3 M | 0.5 G |
| nacs_80p0.pth | NACFormer-S | 80.0 | 8.2 M | 1.0 G |
| nacb_81p8.pth | NACFormer-B | 81.8 | 15.8 M | 2.1 G |

Verify with

    sha256sum -c SHA256SUMS

These are the checkpoints used for the ImageNet results in the paper; the same
backbones are also used as initialisation for the Mask R-CNN experiments in
`downstream/`.

### Super-resolution (NACSR)

| File | Scale | Set5 | Set14 | B100 | Urban100 | Manga109 |
|---|---|---|---|---|---|---|
| `nacsr_x2.pth` | x2 | 38.17 | 33.81 | 32.26 | 32.44 | 38.92 |
| `nacsr_x3.pth` | x3 | 34.57 | 30.47 | 29.16 | 28.30 | 33.82 |
| `nacsr_x4.pth` | x4 | 32.41 | 28.73 | 27.66 | 26.27 | 30.73 |

PSNR in dB; the corresponding SSIM values are in the paper. Each file is a plain
`state_dict` under the key `params`, loadable by `nacsr/nacsr.py`.