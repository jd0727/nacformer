from .attnlib import *


def _get_shortcut(in_channels: int, out_channels: int, stride: TS_Int2 = 1, act=ACT.GELU, norm=NORM.BATCH, ):
    if not np.prod(stride) == 1 or not in_channels == out_channels:
        return nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=out_channels, stride=stride, kernel_size=stride),
            nn.BatchNorm2d(out_channels)
        )
    else:
        return nn.Identity()


class MLPRes(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, expand: float = 1.0, stride: TS_Int2 = 1,
                 act=ACT.GELU, norm=NORM.BATCH, **kwargs):
        nn.Module.__init__(self)
        self.stride = ps_int2_repeat(stride)
        inner_channels = int(in_channels * expand)
        self.shortcut1 = _get_shortcut(in_channels, out_channels, stride=stride, act=act, norm=norm)
        self.norm1 = NORM.build(in_channels, norm=norm)
        self.conv1 = Ck1s1NA(in_channels=in_channels, out_channels=inner_channels, act=act, norm=norm)
        self.conv2 = CpadwNA(channels=inner_channels, stride=stride, kernel_size=stride + 2, act=act, norm=norm)
        self.conv3 = Ck1s1(in_channels=inner_channels, out_channels=out_channels)

    def forward(self, x):
        return self.shortcut1(x) + self.conv3(self.conv2(self.conv1(self.norm1(x))))


class NACBlock(MLPRes):
    def __init__(self, in_channels: int, out_channels: int, expand: float = 4.0, drop_path: float = 0.0,
                 feat_size: TS_Int2 = (14, 14), num_head=8, act=ACT.GELU, norm=NORM.BATCH, stride: TS_Int2 = 1,
                 kernel_size: TS_Int2 = 5, ratio=0.5, interval=3, index_blk=0, index_stg=0, **kwargs):
        MLPRes.__init__(self, in_channels, out_channels, expand=expand, stride=stride, act=act, norm=norm)
        self.feat_size = ps_int2_repeat(feat_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        feat_size = (self.feat_size[0] // self.stride[0], self.feat_size[1] // self.stride[1])

        # kernel_size == 0 disables the token mixer (used by the first stages of
        # NACSR and of the tiny backbone), leaving a pure convolutional block.
        if np.prod(kernel_size) == 0:
            self.norm2 = None
            self.attn = None
            self.proj = None
        else:
            self.norm2 = NORM.build(out_channels, norm=norm)
            self.attn = KernelAttentionNAC(
                in_channels=out_channels, qk_channels=out_channels, out_channels=out_channels, feat_size=feat_size,
                kernel_size=kernel_size, stride=1, dilation=1, num_head=num_head)
            self.proj = Ck1s1(in_channels=out_channels, out_channels=out_channels, )

    def forward(self, x):
        tmp = self.conv1(self.norm1(x))
        self.tmp = tmp
        out = self.shortcut1(x) + self.drop_path(self.conv3(self.conv2(tmp)))
        if self.attn is not None:
            out = out + self.drop_path(self.proj(self.attn(self.norm2(out))))
        return out


class NACFormerBkbn(nn.Module):

    def __init__(self, Block, img_size=(224, 224), in_channels=3, channelss=(32, 64, 160),
                 nums_repeat=(2, 2, 2), nums_head=(1, 2, 5), expands=(8, 8, 4, 4), drop_path=0.0, act=ACT.GELU,
                 norm=NORM.BATCH, kernel_sizes=(7, 7, 7), **kwargs):
        super().__init__()
        self._img_size = ps_int2_repeat(img_size)
        self._in_channels = in_channels
        self.channelss = channelss
        self.expands = expands
        self.nums_repeat = nums_repeat

        self.feat0_size = (self._img_size[0] // 2, self._img_size[1] // 2)
        self.feat1_size = (self._img_size[0] // 4, self._img_size[1] // 4)
        self.feat2_size = (self._img_size[0] // 8, self._img_size[1] // 8)
        self.feat3_size = (self._img_size[0] // 16, self._img_size[1] // 16)
        self.feat4_size = (self._img_size[0] // 32, self._img_size[1] // 32)

        dprs = [float(x) for x in np.linspace(0, drop_path, sum(nums_repeat))]
        dprs = [tuple(dprs[sum(nums_repeat[:i]):sum(nums_repeat[:i + 1])]) for i in range(len(nums_repeat))]

        self.embd = CpaNA(in_channels=in_channels, out_channels=channelss[0] // 2,
                          kernel_size=4, stride=2, act=act, norm=norm)
        self.stage1 = NACFormerBkbn.BlockRepeat(
            MLPRes, in_channels=channelss[0] // 2, out_channels=channelss[0], num_head=nums_head[0],
            num_repeat=nums_repeat[0], act=act, norm=norm, expand=expands[0], drop_path=dprs[0], stride=2,
            feat_size=self.feat0_size, index_stg=0, kernel_size=kernel_sizes[0], expand_last=expands[0], **kwargs)
        self.stage2 = NACFormerBkbn.BlockRepeat(
            Block, in_channels=channelss[0], out_channels=channelss[1], num_head=nums_head[1],
            num_repeat=nums_repeat[1], act=act, norm=norm, expand=expands[1], drop_path=dprs[1], stride=2,
            feat_size=self.feat1_size, index_stg=1, kernel_size=kernel_sizes[1], expand_last=expands[0], **kwargs)
        self.stage3 = NACFormerBkbn.BlockRepeat(
            Block, in_channels=channelss[1], out_channels=channelss[2], num_head=nums_head[2],
            num_repeat=nums_repeat[2], act=act, norm=norm, expand=expands[2], drop_path=dprs[2], stride=2,
            feat_size=self.feat2_size, index_stg=2, kernel_size=kernel_sizes[2], expand_last=expands[1], **kwargs)
        self.stage4 = NACFormerBkbn.BlockRepeat(
            Block, in_channels=channelss[2], out_channels=channelss[3], num_head=nums_head[3],
            num_repeat=nums_repeat[3], act=act, norm=norm, expand=expands[3], drop_path=dprs[3], stride=2,
            feat_size=self.feat3_size, index_stg=3, kernel_size=kernel_sizes[3], expand_last=expands[2], **kwargs)

    @property
    def img_size(self):
        return self._img_size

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
        feats = self.embd(imgs)
        feats1 = self.stage1(feats)
        feats2 = self.stage2(feats1)
        feats3 = self.stage3(feats2)
        feats4 = self.stage4(feats3)
        return feats4

    PARA_TINY = dict(channelss=(32, 64, 128, 256), nums_head=(2, 4, 8, 16), nums_repeat=(2, 2, 6, 4),
                     expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 7, 7), drop_path=0.05)

    # PARA_TINY = dict(channelss=(32, 64, 128, 192), nums_head=(2, 4, 8, 12), nums_repeat=(2, 2, 6, 4),
    #                  expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 7, 7), drop_path=0.05)
    # EP30-T1-EMA-PARA4.367232
    # PARA_TINY = dict(channelss=(32, 64, 128, 256), nums_head=(2, 4, 8, 16), nums_repeat=(2, 2, 6, 4),
    #                  expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 7, 7), drop_path=0.05)

    PARA_SMALL = dict(channelss=(48, 96, 192, 288), nums_head=(3, 6, 12, 18), nums_repeat=(2, 3, 6, 4),
                      expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 7, 7), drop_path=0.1)
    # EP30-T1-EMA-PARA3.70107
    # PARA_TINY = dict(channelss=(32, 64, 128, 224), nums_head=(2, 4, 8, 14), nums_repeat=(2, 2, 6, 4),
    #                  expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 7, 7), drop_path=0.05)

    # PARA_SMALL = dict(channelss=(48, 96, 192, 288), nums_head=(3, 6, 12, 18), nums_repeat=(2, 3, 6, 4),
    #                   expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 7, 7), drop_path=0.1)

    PARA_BASE = dict(channelss=(64, 128, 256, 384), nums_head=(4, 8, 16, 24), nums_repeat=(2, 3, 8, 4),
                     expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 7, 7), drop_path=0.2)

    # PARA_BASE = dict(channelss=(64, 128, 224, 384), nums_head=(4, 8, 14, 24), nums_repeat=(2, 3, 9, 6),
    #                  expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 7, 7), drop_path=0.1)

    PARA_LARGE = dict(channelss=(80, 160, 320, 480), nums_head=(5, 10, 20, 30), nums_repeat=(2, 3, 10, 4),
                      expands=(3, 3, 3, 3), kernel_sizes=(5, 5, 7, 7), drop_path=0.2)

    @classmethod
    def Tiny(cls, img_size=(224, 224), act=ACT.GELU, norm=NORM.BATCH):
        return cls(NACBlock, img_size=img_size, act=act, norm=norm, **NACFormerBkbn.PARA_TINY)

    @classmethod
    def Small(cls, img_size=(224, 224), act=ACT.GELU, norm=NORM.BATCH):
        return cls(NACBlock, img_size=img_size, act=act, norm=norm, **NACFormerBkbn.PARA_SMALL)

    @classmethod
    def Base(cls, img_size=(224, 224), act=ACT.GELU, norm=NORM.BATCH):
        return cls(NACBlock, img_size=img_size, act=act, norm=norm, **NACFormerBkbn.PARA_BASE)

    @classmethod
    def Large(cls, img_size=(224, 224), act=ACT.GELU, norm=NORM.BATCH):
        return cls(NACBlock, img_size=img_size, act=act, norm=norm, **NACFormerBkbn.PARA_LARGE)


class NACFormerMutiOut(NACFormerBkbn):

    def __init__(self, Block, img_size=(224, 224), in_channels=3, channelss=(32, 64, 160),
                 nums_repeat=(2, 2, 2), nums_head=(1, 2, 5), expands=(8, 8, 4, 4), drop_path=0.0, act=ACT.GELU,
                 norm=NORM.BATCH, **kwargs):
        NACFormerBkbn.__init__(self, Block, img_size=img_size, in_channels=in_channels, channelss=channelss,
                                nums_repeat=nums_repeat, nums_head=nums_head, expands=expands, drop_path=drop_path,
                                act=act, norm=norm, **kwargs)

    def forward(self, imgs):
        feats = self.embd(imgs)
        feats1 = self.stage1(feats)
        feats2 = self.stage2(feats1)
        feats3 = self.stage3(feats2)
        feats4 = self.stage4(feats3)
        return feats1, feats2, feats3, feats4


class ResHeadG(nn.Module):
    def __init__(self, in_channels, num_cls, act=ACT.GELU, norm=NORM.BATCH, expand: float = 3.0, num_repeat: int = 2,
                 drop_path: float = 0.1):
        nn.Module.__init__(self)
        self.shortcut = nn.AdaptiveAvgPool2d(1)
        inner_channels = int(in_channels * expand)
        self.bkbn = nn.ModuleList()
        for n in range(num_repeat):
            self.bkbn.append(
                nn.Sequential(
                    Ck1s1NA(in_channels, inner_channels, norm=norm, act=act),
                    Ck1s1(inner_channels, in_channels),
                    DropPath(drop_path) if drop_path > 0 else nn.Identity()
                ))
        self.out = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(in_channels, num_cls, bias=True)
        )

    def forward(self, x):
        stem = self.shortcut(x)
        for ly in self.bkbn:
            stem = stem + ly(stem)
        return self.out(stem)


class NACFormerMain(NACFormerBkbn):
    def __init__(self, Block, img_size=(224, 224), in_channels=3, channelss=(32, 64, 160),
                 nums_repeat=(2, 2, 2), nums_head=(1, 2, 5), expands=(8, 8, 4, 4),
                 drop_path=0.0, act=ACT.GELU, norm=NORM.BATCH, num_cls=20, **kwargs):
        super(NACFormerMain, self).__init__(Block=Block, img_size=img_size, in_channels=in_channels,
                                             channelss=channelss,
                                             nums_repeat=nums_repeat, nums_head=nums_head, expands=expands,
                                             drop_path=drop_path, act=act, norm=norm, **kwargs)

        self.head = ResHeadG(in_channels=channelss[-1], num_cls=num_cls, act=act, norm=norm,
                             expand=expands[-1], num_repeat=2, drop_path=drop_path)
        # self.head = ResHeadG(in_channels=channelss[-1], num_cls=num_cls, act=act, norm=norm, expand=3, num_repeat=1)
        # self.head = nn.Sequential(
        #     nn.AdaptiveAvgPool2d(1),
        #     nn.Flatten(start_dim=1),
        #     nn.Linear(channelss[-1], num_cls, bias=True),
        # )

    def forward(self, imgs):
        feats4 = super(NACFormerMain, self).forward(imgs)
        chots = self.head(feats4)
        return chots

    @classmethod
    def Tiny(cls, img_size=(224, 224), num_cls=1000, act=ACT.GELU, norm=NORM.BATCH, in_channels=3,
             interval=1000, ratio=0.5, ):
        return cls(NACBlock, img_size=img_size, act=act, norm=norm,
                   num_cls=num_cls, in_channels=in_channels, interval=interval, ratio=ratio,
                   **NACFormerBkbn.PARA_TINY)

    @classmethod
    def Small(cls, img_size=(224, 224), num_cls=1000, act=ACT.GELU, norm=NORM.BATCH, in_channels=3,
              interval=1000, ratio=0.5, ):
        return cls(NACBlock, img_size=img_size, act=act, norm=norm,
                   num_cls=num_cls, in_channels=in_channels, interval=interval, ratio=ratio,
                   **NACFormerBkbn.PARA_SMALL)

    @classmethod
    def Base(cls, img_size=(224, 224), num_cls=1000, act=ACT.GELU, norm=NORM.BATCH, in_channels=3,
             interval=1000, ratio=0.5, ):
        return cls(NACBlock, img_size=img_size, act=act, norm=norm,
                   num_cls=num_cls, in_channels=in_channels, interval=interval, ratio=ratio,
                   **NACFormerBkbn.PARA_BASE)

    @classmethod
    def Large(cls, img_size=(224, 224), num_cls=1000, act=ACT.GELU, norm=NORM.BATCH, in_channels=3,
              interval=1000, ratio=0.5, ):
        return cls(NACBlock, img_size=img_size, act=act, norm=norm,
                   num_cls=num_cls, in_channels=in_channels, interval=interval, ratio=ratio,
                   **NACFormerBkbn.PARA_LARGE)
