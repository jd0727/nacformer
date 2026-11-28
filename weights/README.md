# Checkpoints

| File | Model | Top-1 (ImageNet-1k) | Params | MACs |
|---|---|---|---|---|
| nact_78p0.pth | NACFormer-T | 78.0 | 5.3 M | 0.5 G |
| nacs_80p0.pth | NACFormer-S | 80.0 | 8.2 M | 1.0 G |
| nacb_81p8.pth | NACFormer-B | 81.8 | 15.8 M | 2.1 G |

Verify with

    sha256sum -c SHA256SUMS

These are the checkpoints used for the ImageNet results in the paper; the same
backbones are also used as initialisation for the Mask R-CNN and Semantic FPN
experiments in `downstream/`.
