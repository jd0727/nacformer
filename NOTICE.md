# Third-party notice

This repository includes the ImageNet training framework **EMO** so that the
classification results can be reproduced without additional setup.

## EMO

* Project: https://github.com/zhangzjn/EMO
* Paper: Jun Zhang, Xiangtai Li, Jian Li, Liang Liu, Zhucun Xue, Boshen Zhang,
  Zhenyu Jiang, Tiancai Huang, Yabiao Wang, Chengjie Wang,
  *Rethinking Mobile Block for Efficient Attention-based Models*, ICCV 2023.
* Files: `run.py`, `model/`, `util/`, `trainer/`, `data/`, `loss/`, `optim/`,
  `configs/__init__.py`, `configs/mobile/`.

### Terms

The EMO sources do not ship a LICENSE file, so this repository does not and cannot
relicense them. They are used here for reproducibility and are **not** covered by
the MIT license in `LICENSE`; if the EMO authors publish terms of use, those terms
govern these files.

## Timm

`configs/cls_nacformer_b.py` imports `IMAGENET_DEFAULT_MEAN` and
`IMAGENET_DEFAULT_STD` from `timm`, distributed under the Apache-2.0 license.
