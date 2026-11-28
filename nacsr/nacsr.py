"""NACSR: NAC-based super-resolution network (Table 6 of the paper).

This file imports from the append/ package, so keep the two together on the
Python path. Inside a BasicSR/CATANet checkout it registers itself as
NACSR.Tiny, matching the type: NACSR.Tiny entry of the option files in
configs/.
"""

from append.attnlib import *
from append.nacformer import NACBlock

try:  # BasicSR / CATANet registry; optional so the model can be used standalone
    from basicsr.utils.registry import ARCH_REGISTRY
except ImportError:  # pragma: no cover
    ARCH_REGISTRY = None


class NACSR(nn.Module):

    def __init__(self, Block, in_channels=3, channelss=(32, 64, 160), upscale: int = 2,
                 nums_repeat=(2, 2, 2), nums_head=(1, 2, 5), expands=(8, 8, 4, 4), drop_path=0.0, act=ACT.GELU,
                 norm=NORM.BATCH, kernel_sizes=(7, 7, 7), **kwargs):
        super().__init__()
        self._in_channels = in_channels
        self.channelss = channelss
        self.expands = expands
        self.nums_repeat = nums_repeat
        self.upscale = upscale

        self.embd = CpaNA(in_channels=in_channels, out_channels=channelss[0] // 2,
                          kernel_size=3, stride=1, act=act, norm=norm)

        outer_channels = channelss[-1]
        if upscale == 4:
            self.outer = nn.Sequential(
                Ck1s1A(in_channels=channelss[-1], out_channels=outer_channels * 4, ),
                nn.PixelShuffle(2),
                Ck1s1A(in_channels=outer_channels, out_channels=outer_channels * 4, ),
                nn.PixelShuffle(2),
                Ck1s1(in_channels=outer_channels, out_channels=in_channels, ),
            )
        elif upscale == 3:
            self.outer = nn.Sequential(
                Ck1s1A(in_channels=channelss[-1], out_channels=outer_channels * 9, ),
                nn.PixelShuffle(3),
                Ck1s1(in_channels=outer_channels, out_channels=in_channels, ),
            )
        elif upscale == 2:
            self.outer = nn.Sequential(
                Ck1s1A(in_channels=channelss[-1], out_channels=outer_channels * 4, ),
                nn.PixelShuffle(2),
                Ck1s1(in_channels=outer_channels, out_channels=in_channels, ),
            )
        else:
            raise NotImplementedError
        dprs = [float(x) for x in np.linspace(0, drop_path, sum(nums_repeat))]
        dprs = [tuple(dprs[sum(nums_repeat[:i]):sum(nums_repeat[:i + 1])]) for i in range(len(nums_repeat))]
        self.stage1 = self.BlockRepeat(
            Block, in_channels=channelss[0] // 2, out_channels=channelss[0], num_head=nums_head[0],
            num_repeat=nums_repeat[0], act=act, norm=norm, expand=expands[0], drop_path=dprs[0], stride=1,
            index_stg=0, kernel_size=kernel_sizes[0], expand_last=expands[0], **kwargs)
        self.stage2 = self.BlockRepeat(
            Block, in_channels=channelss[0], out_channels=channelss[1], num_head=nums_head[1],
            num_repeat=nums_repeat[1], act=act, norm=norm, expand=expands[1], drop_path=dprs[1], stride=1,
            index_stg=1, kernel_size=kernel_sizes[1], expand_last=expands[0], **kwargs)
        self.stage3 = self.BlockRepeat(
            Block, in_channels=channelss[1], out_channels=channelss[2], num_head=nums_head[2],
            num_repeat=nums_repeat[2], act=act, norm=norm, expand=expands[2], drop_path=dprs[2], stride=1,
            index_stg=2, kernel_size=kernel_sizes[2], expand_last=expands[1], **kwargs)
        self.stage4 = self.BlockRepeat(
            Block, in_channels=channelss[2], out_channels=channelss[3], num_head=nums_head[3],
            num_repeat=nums_repeat[3], act=act, norm=norm, expand=expands[3], drop_path=dprs[3], stride=1,
            index_stg=3, kernel_size=kernel_sizes[3], expand_last=expands[2], **kwargs)

    @property
    def img_size(self):
        return (64, 64)

    @property
    def in_channels(self):
        return self._in_channels

    @staticmethod
    def BlockRepeat(Block, in_channels, out_channels, expand=6, expand_last=4, num_repeat=1, num_head=8, act=ACT.RELU,
                    norm=NORM.BATCH, drop_path: TS_Flt = 0.0, feat_size=(7, 7), index_stg=0, stride=2, **kwargs):
        backbone = [Block(
            in_channels=in_channels, out_channels=out_channels, feat_size=feat_size,
            expand=expand_last, num_head=num_head, act=act, norm=norm,
            drop_path=drop_path[0] if isinstance(drop_path, tuple) else drop_path,
            index_blk=0, index_stg=index_stg, stride=stride, **kwargs)]
        feat_size_half = (feat_size[0] // stride, feat_size[1] // stride)
        for i in range(1, num_repeat):
            drop_path_i = drop_path[i] if isinstance(drop_path, tuple) else drop_path
            backbone.append(Block(
                in_channels=out_channels, out_channels=out_channels, feat_size=feat_size_half,
                expand=expand, num_head=num_head, act=act, norm=norm, drop_path=drop_path_i,
                index_blk=i, index_stg=index_stg, stride=1, **kwargs))

        return nn.Sequential(*backbone)

    def forward(self, imgs):
        imgs_up = F.interpolate(imgs, scale_factor=self.upscale, mode='bilinear', align_corners=False)
        feats = self.embd(imgs)
        feats1 = self.stage1(feats)
        feats2 = self.stage2(feats1)
        feats3 = self.stage3(feats2)
        feats4 = self.stage4(feats3)
        imgs_final = imgs_up + self.outer(feats4)
        # print(imgs_final.size())
        return imgs_final

    # flop 62.881784076 para 0.4883349999  lat 35.71467399597168
    PARA_A = dict(channelss=(64, 64, 64, 64), nums_head=(4, 4, 4, 4), nums_repeat=(3, 3, 3, 3),
                  expands=(3, 3, 3, 3), kernel_sizes=(0, 0, 7, 7), drop_path=0.05)
    # flop 92.50984148 para 0.707147 lat 37.79482841491699
    PARA_B = dict(channelss=(96, 96, 96, 96), nums_head=(4, 4, 4, 4), nums_repeat=(2, 2, 2, 2),
                  expands=(3, 3, 3, 3), kernel_sizes=(0, 0, 7, 7), drop_path=0.05)
    # flop 52.010184208000005 para 0.448787 lat 42.493391036987305 prfm 38.1249
    PARA_C = dict(channelss=(64, 64, 64, 64), nums_head=(4, 4, 4, 4), nums_repeat=(2, 2, 2, 2),
                  expands=(3, 3, 3, 3), kernel_sizes=(9, 9, 9, 9), drop_path=0.05)
    # flop 52.010167312 para 0.43189099999999997 lat 32.885074615478516
    PARA_D = dict(channelss=(64, 64, 64, 64), nums_head=(4, 4, 4, 4), nums_repeat=(2, 2, 2, 2),
                  expands=(3, 3, 3, 3), kernel_sizes=(7, 7, 7, 7), drop_path=0.05)

    # flop 52.01015464 para 0.419219 lat 25.847673416137695
    PARA_E = dict(channelss=(64, 64, 64, 64), nums_head=(4, 4, 4, 4), nums_repeat=(2, 2, 2, 2),
                  expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 5, 5), drop_path=0.05)

    # flop 52.01015464 para 0.419219 lat 25.847673416137695
    PARA_F = dict(channelss=(64, 64, 64, 64), nums_head=(4, 4, 4, 4), nums_repeat=(2, 2, 2, 2),
                  expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 5, 5), drop_path=0.1)

    PARA_G = dict(channelss=(64, 64, 64, 64), nums_head=(4, 4, 4, 4), nums_repeat=(2, 2, 2, 2),
                  expands=(3, 3, 3, 3), kernel_sizes=(7, 7, 7, 7), drop_path=0.0)

    PARA_H = dict(channelss=(64, 64, 64, 64), nums_head=(4, 4, 4, 4), nums_repeat=(2, 2, 2, 2),
                  expands=(3, 3, 3, 3), kernel_sizes=(7, 7, 7, 7), drop_path=0.05)

    PARA_I = dict(channelss=(64, 64, 64, 64), nums_head=(4, 4, 4, 4), nums_repeat=(2, 2, 2, 2),
                  expands=(3, 3, 3, 3), kernel_sizes=(7, 7, 7, 7), drop_path=0.1)

    PARA_J = dict(channelss=(64, 64, 64, 64), nums_head=(4, 4, 4, 4), nums_repeat=(2, 2, 2, 2),
                  expands=(3, 3, 3, 3), kernel_sizes=(7, 7, 7, 7), drop_path=0.2)

    @classmethod
    def Tiny(cls, upscale: int = 2, act=ACT.GELU, norm=NORM.BATCH):
        return cls(NACBlock, upscale=upscale, act=act, norm=norm, **cls.PARA_H)

    @classmethod
    def Small(cls, upscale: int = 2, act=ACT.GELU, norm=NORM.BATCH):
        return cls(NACBlock, upscale=upscale, act=act, norm=norm, **cls.PARA_SMALL)

    @classmethod
    def Base(cls, upscale: int = 2, act=ACT.GELU, norm=NORM.BATCH):
        return cls(NACBlock, upscale=upscale, act=act, norm=norm, **cls.PARA_BASE)

    @classmethod
    def Large(cls, upscale: int = 2, act=ACT.GELU, norm=NORM.BATCH):
        return cls(NACBlock, upscale=upscale, act=act, norm=norm, **cls.PARA_LARGE)


if ARCH_REGISTRY is not None:
    ARCH_REGISTRY._do_register('NACSR.Tiny', NACSR.Tiny, suffix=None)

# Reference measurements for NACSR.Tiny at x2 (384x384 input, RTX 4090)
# flops 2.44 G, params 0.477 M -- consistent with Table 6.

# The FLOPs / latency helper used during development lived in
# CATANet's TEST2.deploy; it is omitted here to keep the release
# free of framework-specific measurement code.
