# NAC: Neighborhood Attention with Convolution

Official code and checkpoints for

> **NAC: Integrating Neighborhood Attention and Convolution in Lightweight Model Design**
> Di Jiang, Yuan Cao, Qiang Yang -- Pattern Recognition

NAC fuses the weights of Neighborhood Attention (NA) and Depth-Wise Convolution (DWC)
inside a single CUDA kernel. The fused weight is never materialised: attention and
convolution are evaluated in one pass over the unfolded feature map, so the operator
costs about the same as vanilla neighbourhood attention.

---

## 1. Relation to EMO

The ImageNet training and evaluation framework used in this work is **EMO**
([zhangzjn/EMO](https://github.com/zhangzjn/EMO), *Rethinking Mobile Block for
Efficient Attention-based Models*, ICCV 2023). It is **included in this
repository** so that the classification results run out of the box.

| Part | Origin |
|---|---|
| `run.py`, `model/`, `util/`, `trainer/`, `data/`, `loss/`, `optim/`, `configs/__init__.py`, `configs/mobile/` | **EMO**, by Jun Zhang et al. |
| `append/` | ours -- the NAC layer and the NACFormer backbone |
| `nac_kernel/` | ours -- the fused CUDA operator |
| `configs/cls_nacformer_b.py` | ours -- the configuration used for the paper |
| `downstream/mmdet/` | ours -- Mask R-CNN wrapper and config |
| `nacsr/` | ours -- the super-resolution network |
| `weights/` | ours -- released checkpoints |

The backbone is selected through `model.name` in the configuration: `nac2_t`,
`nac2_s` and `nac2_b` build the Tiny, Small and Base variants respectively.

> **Licensing of the EMO part.** The EMO sources carry no LICENSE file, so its
> terms are not ours to relicense: those files are **not** covered by the MIT
> license below, and any terms published by the EMO authors take precedence.
> Everything under `append/`, `nac_kernel/`, `downstream/`, `nacsr/`, `configs/cls_nacformer_b.py`
> and `tools/` is ours and is MIT licensed.

---

## 2. Repository layout

    append/                   NAC modules (our contribution)
        nacformer.py          NACFormer and its Tiny / Small / Base variants
        attnlib.py            KernelAttentionNAC, the NAC layer of the paper
        nac2_func.py          python bindings of the CUDA operator (package 'nac2')
        modules.py, other.py  shared building blocks

    nac_kernel/               CUDA source of the fused operator (package name: nac2)

    model/ util/ trainer/ data/ loss/ optim/ configs/mobile/   EMO framework
    configs/cls_nacformer_b.py                                 the paper's config

    downstream/mmdet/         Mask R-CNN config + FPN backbone wrapper
    nacsr/                    NACSR (super-resolution) and its option files
    weights/                  released checkpoints (see weights/SHA256SUMS)
    tools/bench_nac.py        operator-level timing helper

---

## 3. Installation

    pip install -r requirements.txt

    cd nac_kernel && python setup.py install      # builds the 'nac2' extension
    cd -

If the GPU architecture is not detected automatically,

    export TORCH_CUDA_ARCH_LIST="8.9"            # RTX 4090
    export TORCH_CUDA_ARCH_LIST="8.0"            # A100

`nac_kernel/nac_tch.cpp` is a pure-PyTorch fallback of the same operator: slower, but
it needs no compilation and is useful for numerical checks on a CPU machine.

The operator takes 5-D tensors `(B, heads, C/heads, H, W)`; the wrappers in
`append/nac2_func.py` handle the reshaping.

---

## 4. Quick start (ImageNet-1k)

Point `IMAGENET_ROOT` at a folder that contains `train/<class>/*.JPEG` and
`val/<class>/*.JPEG`, then evaluate a released checkpoint:

    export IMAGENET_ROOT=/path/to/imagenet
    export NAC_CKPT=weights/nact_78p0.pth
    python run.py -m test -c configs.cls_nacformer_b

and train the same configuration from scratch with

    export NAC_RUNS=./runs
    python run.py -m train -c configs.cls_nacformer_b

The path variables are read in `configs/cls_nacformer_b.py`; edit the file instead if
you prefer hard-coded paths.

---

## 5. Checkpoints

| File | Model | Top-1 | Params | MACs | SHA-256 (prefix) |
|---|---|---|---|---|---|
| `nact_78p0.pth` | NACFormer-T | 78.0 | 5.3 M | 0.5 G | `bd83a4ef` |
| `nacs_80p0.pth` | NACFormer-S | 80.0 | 8.2 M | 1.0 G | `1f6a3075` |
| `nacb_81p8.pth` | NACFormer-B | 81.8 | 15.8 M | 2.1 G | `426fa147` |
| `nacsr_x2.pth` | NACSR, x2 | 38.17 (Set5) | 0.46 M | 86.2 G | `57467b4d` |
| `nacsr_x3.pth` | NACSR, x3 | 34.57 (Set5) | 0.47 M | 39.7 G | `e8cbf170` |
| `nacsr_x4.pth` | NACSR, x4 | 32.41 (Set5) | 0.46 M | 25.2 G | `28785b01` |

Full hashes are in `weights/SHA256SUMS`; verify with `sha256sum -c SHA256SUMS`.

The evaluation above was run as described in Sec. 4 and reproduces the reported
numbers: `nacb_81p8.pth` gives **81.77 top-1 / 95.67 top-5** on the ImageNet-1k
validation set. Because the config selects the model by name, pair `nac2_b` with the
Base checkpoint, `nac2_t` with the Tiny one, and so on.

---

## 6. Training recipe

* 300 epochs, batch 256, seed 42
* AdamW (0.9, 0.999), weight decay 0.05, peak lr 7.5e-4, 20-epoch warm-up, cosine
  decay to 2.5e-7, gradient clipping at norm 5
* RandAugment (`rand-m9-mstd0.5-inc1`), colour jitter 0.4, random interpolation;
  random erasing, mixup and cutmix disabled
* label smoothing 0.1; EMA of the weights with decay 0.9998 (the released
  checkpoints are the EMA weights); no drop path
* test time: resize the shorter side to 256, centre crop 224, bicubic

Matching the scale of ImageNet-1k, we report a single training run per configuration
and do not interpret differences below 0.2 points in top-1 accuracy.

---

## 7. Detection (COCO)

`downstream/mmdet/` holds a Mask R-CNN configuration in which the NACFormer backbone
is plugged into the FPN at all four stages (channels 32/64/128/256 for the tiny
model), plus the backbone wrapper. It targets mmdet 3.3.0 / mmcv 2.1.0; set
`COCO_ROOT` and, if you want to start from the ImageNet weights,
`pretrain_path='weights/nact_78p0.pth'`.

---

## 8. Super-resolution (NACSR)

`nacsr/nacsr.py` is the network behind the super-resolution results; it follows the
BasicSR-style interface of [CATANet](https://github.com/qianliu98/CATANet) and is
registered as `NACSR.Tiny`, matching the option files in `nacsr/configs/`. The BasicSR
import is optional, so the model can also be built standalone:

    from nacsr import NACSR
    model = NACSR.Tiny(upscale=2)      # 0.459 M parameters

---

## 9. Citation

If you find this work useful, please cite the paper; and if you use the training
framework, please also cite EMO.

    @article{nac2026,
      title   = {NAC: Integrating Neighborhood Attention and Convolution in
                 Lightweight Model Design},
      author  = {Jiang, Di and Cao, Yuan and Yang, Qiang},
      journal = {Pattern Recognition},
      year    = {2026}
    }

    @inproceedings{EMO2023,
      title     = {Rethinking Mobile Block for Efficient Attention-based Models},
      author    = {Zhang, Jiangning and Li, Xiangtai and Li, Jian and Liu, Liang and
                   Xue, Zhucun and Zhang, Boshen and Jiang, Zhenyu and Huang, Tiancai
                   and Wang, Yabiao and Wang, Chengjie},
      booktitle = {IEEE/CVF International Conference on Computer Vision (ICCV)},
      year      = {2023}
    }

---

## 10. License

Our own code (`append/`, `nac_kernel/`, `downstream/`, `nacsr/`,
`configs/cls_nacformer_b.py`, `tools/`) is released under the MIT License, see
`LICENSE`. The EMO framework files remain subject to EMO's own terms -- see Sec. 1.