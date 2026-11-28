"""NAC layer: Neighborhood Attention fused with Depth-Wise Convolution.

The fused weight (gamma * A + theta * D) is never materialised; query, key,
value, the fusion coefficients and the convolution weight are combined inside
a single CUDA kernel (see nac_kernel/).
"""

from .nac2_func import *


# NAC: fused neighbourhood attention. gamma and theta play the role of Gamma and
# Theta in the paper; self.bias is the optional per-tap relative-position term.
class KernelAttentionNAC(nn.Module):
    def __init__(self, in_channels: int, qk_channels: int, out_channels: int, feat_size: TS_Int2 = (14, 14),
                 kernel_size: TS_Int2 = 7, stride: TS_Int2 = 1, dilation: TS_Int2 = 1, num_head: int = 8):
        nn.Module.__init__(self)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.qk_channels = qk_channels
        self.feat_size = ps_int2_repeat(feat_size)
        self.kernel_size = ps_int2_repeat(kernel_size)
        self.stride = ps_int2_repeat(stride)
        self.dilation = ps_int2_repeat(dilation)
        self.padding = conv_auto_pad(self.kernel_size, self.dilation)
        self.Nh = num_head
        self.cqk = self.qk_channels // self.Nh
        self.co = self.out_channels // self.Nh
        self.Nof = np.prod(self.kernel_size)
        self.bias = nn.Parameter(torch.randn(size=(1, self.Nh, self.Nof)) * 0.02)
        self.q = Ck1(in_channels=self.in_channels, out_channels=self.qk_channels, stride=self.stride)
        self.k = Ck1s1(in_channels=self.in_channels, out_channels=self.qk_channels)
        self.v = Ck1s1(in_channels=self.in_channels, out_channels=self.out_channels)

        self.theta = nn.Parameter(torch.randn(size=(1, self.Nh, self.co, self.Nof)) * 0.02)
        se_features = self.out_channels // 2
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(in_features=self.in_channels, out_features=se_features),
            nn.GELU()
        )
        self.se_g1 = nn.Linear(in_features=se_features, out_features=self.out_channels)
        self.se_g2 = nn.Linear(in_features=se_features, out_features=self.Nof)

        self.se_t1 = nn.Linear(in_features=se_features, out_features=self.out_channels)
        self.se_t2 = nn.Linear(in_features=se_features, out_features=self.Nof)

    def forward(self, x):
        B, _, Hi, Wi = x.size()
        q = self.q(x)
        _, _, Ho, Wo = q.size()
        k = self.k(x)
        v0 = self.v(x)
        x_se = self.se(x)

        g1 = torch.sigmoid(self.se_g1(x_se).view(B, self.Nh, self.co, 1))
        g2 = torch.sigmoid(self.se_g2(x_se).view(B, 1, 1, self.Nof))

        t1 = torch.sigmoid(self.se_t1(x_se).view(B, self.Nh, self.co, 1))
        t2 = torch.sigmoid(self.se_t2(x_se).view(B, 1, 1, self.Nof))
        gamma = g1 * g2
        theta = t1 * t2 * self.theta

        q = q.view(B, self.Nh, self.cqk, Ho, Wo)
        k = k.view(B, self.Nh, self.cqk, Hi, Wi)
        v = v0.view(B, self.Nh, self.co, Hi, Wi)

        out = qkb_agtv_ker.apply(q, k, self.bias, gamma, theta, v, self.kernel_size, self.stride)
        out = out.view(B, self.out_channels, Ho, Wo)
        return out


# <editor-fold desc='复合注意力-NAC'>
