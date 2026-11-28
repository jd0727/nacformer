import copy
import time
from abc import abstractmethod

import numpy as np

from .modules import *


def compare_funtion(func, *args,
                    loss_power: torch.Tensor, num_iter: int = 50,
                    grad_enabled: bool = True, forward_only: bool = True, device=torch.device('cpu'), ):
    loss_power = copy.deepcopy(loss_power).to(device).contiguous()
    args = list(args)
    for i in range(len(args)):
        if isinstance(args[i], torch.Tensor):
            args[i] = copy.deepcopy(args[i]).to(device).contiguous()
            if args[i].dtype == torch.float32:
                args[i].requires_grad = grad_enabled

    output = None
    time1 = 0
    forward_only = forward_only or not grad_enabled
    with torch.set_grad_enabled(grad_enabled):
        for i in range(num_iter + 1):
            output = func(*args)
            if not forward_only:
                sum_val = torch.sum(loss_power * output)
                sum_val.backward(retain_graph=True)
            if i == 0:
                torch.cuda.synchronize()
                time1 = time.time()
    torch.cuda.synchronize()
    time2 = time.time()
    print('Test time %f' % ((time2 - time1) / max(num_iter, 1)))

    grads = []
    for i, arg in enumerate(args):
        if isinstance(arg, torch.Tensor):
            if arg.grad is not None:
                grads.append(arg.grad)
            else:
                grads.append(torch.Tensor([0]))
        else:
            grads.append(None)

    return [output] + grads


def init_vit_weights(module: nn.Module, name: str = '', head_bias: float = 0., jax_impl: bool = False):
    if isinstance(module, nn.Linear):
        if name.startswith('head'):
            nn.init.zeros_(module.weight)
            nn.init.constant_(module.bias, head_bias)
        else:
            nn.init.trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
        nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)


#  <editor-fold desc='注意力传播'>
# q=(...,Lq,Fqk),k=(...,Lkv,Fqk),v=(...,Lkv,Fv)


def sh_attn_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    k_padding_mask: torch.Tensor = None, attn_mask: torch.Tensor = None) -> torch.Tensor:
    Fqk = q.size(-1)
    dots = torch.matmul(q * (Fqk ** -0.5), k.transpose(-2, -1))
    attn_mask_all = torch.zeros_like(dots, device=dots.device)
    if attn_mask is not None:
        attn_mask_all.masked_fill_(attn_mask.bool(), torch.as_tensor(-np.inf))
    if k_padding_mask is not None:
        attn_mask_all.masked_fill_(k_padding_mask, torch.as_tensor(-np.inf))
    dots = dots + attn_mask_all
    attn = F.softmax(dots - torch.max(dots, dim=-1, keepdim=True)[0].detach(), dim=-1)  # (N,nhead,Lq,Lkv)

    # w=int(np.sqrt(k.size(-2)))
    # attn2 = attn[0, :16,:]
    # attn2=attn2.reshape(-1, w, w)
    # show_arrs(attn2)
    # plt.pause(1e5)

    out = torch.matmul(attn, v)  # (N,nhead,Lq,Fv // nhead)
    return out


def mh_attn_forward(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, nhead: int = 8,
                    batch_first: bool = False, k_padding_mask: torch.Tensor = None,
                    attn_mask: torch.Tensor = None) -> torch.Tensor:
    if batch_first:
        N, Lq, Fqk = q.size()
        _, Lkv, Fv = v.size()
        q = q.contiguous().view(N, Lq, nhead, Fqk // nhead).permute(0, 2, 1, 3)  # (N, nhead,Lq,Fqk // nhead)
        k = k.contiguous().view(N, Lkv, nhead, Fqk // nhead).permute(0, 2, 1, 3)
        v = v.contiguous().view(N, Lkv, nhead, Fv // nhead).permute(0, 2, 1, 3)
    else:
        Lq, N, Fqk = q.size()
        Lkv, _, Fv = v.size()
        q = q.contiguous().view(Lq, N, nhead, Fqk // nhead).permute(1, 2, 0, 3)  # (N, nhead,Lq,Fqk // nhead)
        k = k.contiguous().view(Lkv, N, nhead, Fqk // nhead).permute(1, 2, 0, 3)
        v = v.contiguous().view(Lkv, N, nhead, Fv // nhead).permute(1, 2, 0, 3)
        k_padding_mask = None if k_padding_mask is None else k_padding_mask.contiguous().permute(1, 0)

    out = sh_attn_forward(q, k, v, k_padding_mask=k_padding_mask, attn_mask=attn_mask)
    if batch_first:
        out = out.permute(0, 2, 1, 3).reshape(N, Lq, Fv)
    else:
        out = out.permute(2, 0, 1, 3).reshape(Lq, N, Fv)
    return out


# if __name__ == '__main__':
#     q = torch.rand(size=(1, 3, 50))
#     k = torch.rand(size=(1, 10, 50))
#     v = torch.rand(size=(1, 10, 70))
#
#     y = mh_attn_forward(q, k, v, nhead=2)
#     print(y.size())

# </editor-fold>

class DropPath(nn.Module):
    def __init__(self, p: float = 0.0, scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.p = p
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        if self.p == 0. or not self.training:
            return x
        keep_prob = 1 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor


class WindowWiseOpt(nn.Module):

    @staticmethod
    def window_partition(x, Hw, Ww):
        B, H, W, C = x.size()
        x = x.view(B, H // Hw, Hw, W // Ww, Ww, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, -1, Hw, Ww, C)
        return windows

    @staticmethod
    def window_reverse(x_w, Hw, Ww, H, W):
        x = x_w.view(x_w.size(0), H // Hw, W // Ww, Hw, Ww, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(x_w.size(0), H, W, -1)
        return x

    @staticmethod
    def get_attn_mask(feat_size, window_size, shift_size):
        W, H = feat_size
        Ww, Hw = window_size
        Ws, Hs = shift_size
        img_mask = torch.zeros((H, W))  # 1 H W 1
        cnt = 0
        for h in (slice(0, -Hw), slice(-Hw, -Hs), slice(-Hs, None)):
            for w in (slice(0, -Ww), slice(-Ww, -Ws), slice(-Ws, None)):
                img_mask[h, w] = cnt
                cnt = cnt + 1
        mask_windows = WindowWiseOpt.window_partition(img_mask[None, :, :, None], Hw, Ww)  # Nw, Hw, Ww, 1
        mask_windows = mask_windows.view(-1, Hw * Ww)
        attn_mask = (mask_windows[:, None, :] != mask_windows[:, :, None]).bool()
        return attn_mask

    def __init__(self, window_size: TS_Int2 = (7, 7), feat_size: TS_Int2 = (14, 14), shift_size: TS_Int2 = (0, 0)):
        super().__init__()
        self.feat_size = feat_size
        self.shift_size = shift_size
        self.window_size = window_size  # Wh, Ww
        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            attn_mask = WindowWiseOpt.get_attn_mask(feat_size, window_size, shift_size)
        else:
            attn_mask = None
        self.attn_mask = attn_mask

    @abstractmethod
    def forward_window(self, x_w):
        pass

    def forward(self, x):
        H, W = self.feat_size
        Hw, Ww = self.window_size
        Ws, Hs = self.shift_size
        B, _, _, C = x.size()
        assert x.size(1) == H and x.size(2) == W, "input feature has wrong size"
        # 输入滑窗
        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            x = torch.roll(x, shifts=(-Hs, -Ws), dims=(1, 2))
        x_w = WindowWiseOpt.window_partition(x, Hw, Ww)  # nW*B, window_size, window_size, C
        x_w = self.forward_window(x_w)
        # 输出滑窗
        x = WindowWiseOpt.window_reverse(x_w, Hw, Ww, H, W)  # B H' W' C
        if self.shift_size[0] > 0 or self.shift_size[1] > 0:
            x = torch.roll(x, shifts=(Hs, Ws), dims=(1, 2))
        x = x.view(B, H, W, C)
        return x


class WindowAttention(WindowWiseOpt):

    def __init__(self, features, num_head=8,
                 feat_size=(14, 14), shift_size=(0, 0), window_size=(7, 7), drop_attn=0.0, drop_proj=0.0):
        super(WindowAttention, self).__init__(feat_size=feat_size, shift_size=shift_size, window_size=window_size)
        self.features = features
        self.num_head = num_head
        self.head_features = features // num_head
        self.scale = self.head_features ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.randn((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_head) * 0.02)  # 2*Wh-1 * 2*Ww-1, nH
        self.relative_position_index = create_relative_coords(window_size[1], window_size[0])

        self.qkv = nn.Linear(features, features * 3, bias=True)
        self.drop_attn = nn.Dropout(drop_attn)
        self.proj = nn.Linear(features, features)
        self.drop_proj = nn.Dropout(drop_proj)

    def forward_window(self, x_w):
        B, Nw, Hw, Ww, C = x_w.size()
        Ni = Hw * Ww
        q, k, v = self.qkv(x_w).reshape(B, Nw, Ni, 3, self.num_head, C // self.num_head). \
            permute(0, 1, 3, 4, 2, 5).unbind(dim=2)  # (B,Nw,3,num_head,Ni,C // self.num_head)

        attn = ((q * self.scale) @ k.transpose(-2, -1))  # (Bx,self.num_head,Ni,Ni)
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.to(x_w.device).long()].view(Ni, Ni, -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias

        if self.attn_mask is not None:
            attn.masked_fill(self.attn_mask[:, None, :, :].to(attn.device), torch.as_tensor(-np.inf))

        attn = torch.softmax(attn, dim=-1)
        attn = self.drop_attn(attn)
        x_w = (attn @ v).permute(0, 1, 3, 2, 4).reshape(B, Nw, Ni, C)
        x_w = self.drop_proj(self.proj(x_w))
        return x_w


DEVICE = torch.device('cpu')


def create_relative_coords(H, W):
    ys, xs = arange2dT(H, W)
    ys, xs = ys.contiguous().view(-1), xs.contiguous().view(-1)
    ys = ys[:, None] - ys[None, :]
    xs = xs[:, None] - xs[None, :]
    relative_position_index = (2 * W - 1) * (ys + H - 1) + (xs + W - 1)
    return relative_position_index


def arange2dT(sz0, sz1, device=DEVICE) -> (torch.Tensor, torch.Tensor):
    ys = torch.arange(sz0, device=device)[:, None].expand(sz0, sz1)
    xs = torch.arange(sz1, device=device)[None, :].expand(sz0, sz1)
    return ys, xs


class MLP(nn.Sequential):

    def __init__(self, in_features: int, out_features: int, inner_featuress: LTS_Int = (1, 1),
                 act=ACT.RELU, dropout: TS_Flt = 0.0, norm=NORM.LAYER):
        super().__init__()
        inner_featuress = [inner_featuress] if isinstance(inner_featuress, int) else inner_featuress
        in_featuress = [in_features] + list(inner_featuress)
        out_featuress = list(inner_featuress) + [out_features]
        for i, (inc, outc) in enumerate(zip(in_featuress, out_featuress)):
            self.add_module(str(i) + '_lin', nn.Linear(in_features=inc, out_features=outc))
            if norm is not None and i < len(inner_featuress):
                self.add_module(str(i) + '_norm', NORM.build(normalized_shape=outc, channels=outc, norm=norm))
            dropout_i = dropout[i] if isinstance(dropout, tuple) else dropout
            if dropout_i > 0.0:
                self.add_module(str(i) + '_drop', nn.Dropout(dropout_i))
            if act is not None and i < len(inner_featuress):
                self.add_module(str(i) + '_act', ACT.build(act))


def asT2uvsT(asT: torch.Tensor) -> torch.Tensor:
    return torch.stack([torch.cos(asT), torch.sin(asT)], dim=-1)


# <editor-fold desc='卷积模块参数计算工具'>

def conv_refp(input_size: TS_Int2 = (10, 10), kernel_size: TS_Int2 = 3, stride: TS_Int2 = 1,
              padding: TS_Int2 = 1, dilation: TS_Int2 = 1, normalize: bool = False) -> torch.Tensor:
    dilation = ps_int2_repeat(dilation)
    padding = ps_int2_repeat(padding)
    stride = ps_int2_repeat(stride)
    kernel_size = ps_int2_repeat(kernel_size)
    input_size = ps_int2_repeat(input_size)

    Wo, Ho = conv_output_size(input_size, kernel_size=kernel_size, dilation=dilation, padding=padding, stride=stride)

    ys, xs = arange2dT(Ho, Wo)
    xof = kernel_size[0] // 2 - padding[0]
    yof = kernel_size[0] // 2 - padding[0]
    grid_out = torch.stack([(xs + 0.5) * stride[0] + xof, (ys + 0.5) * stride[1] + yof], dim=-1)
    kys, kxs = arange2dT(kernel_size[1], kernel_size[0])
    kxs = kxs + 0.5 - kernel_size[0] / 2
    kys = kys + 0.5 - kernel_size[1] / 2
    grid_kernel = torch.stack([kxs * dilation[0], kys * dilation[1]], dim=-1)
    grid_ref = grid_out[:, :, None, None, :] + grid_kernel
    if normalize:
        norm = torch.Tensor([input_size]) / 2
        grid_ref = (grid_ref - norm) / norm
    return grid_ref


def conv_output_size(feat_size: TS_Int2 = 10, kernel_size: TS_Int2 = 1, dilation: TS_Int2 = 1, padding: TS_Int2 = 0,
                     stride: TS_Int2 = 1, ) -> Tuple[int, int]:
    dilation = ps_int2_repeat(dilation)
    padding = ps_int2_repeat(padding)
    stride = ps_int2_repeat(stride)
    kernel_size = ps_int2_repeat(kernel_size)
    Wo = (feat_size[0] - kernel_size[0] * dilation[0] + 2 * padding[0]) // stride[0] + 1
    Ho = (feat_size[1] - kernel_size[1] * dilation[1] + 2 * padding[1]) // stride[1] + 1
    return (Wo, Ho)


def conv_auto_pad(kernel_size: TS_Int2, dilation: TS_Int2) -> Tuple[int, int]:
    kernel_size = ps_int2_repeat(kernel_size)
    dilation = ps_int2_repeat(dilation)
    padding = ((kernel_size[0] - 1) * dilation[0] // 2, (kernel_size[1] - 1) * dilation[1] // 2)
    return padding


def convt_auto_pad_output(kernel_size: TS_Int2, padding: TS_Int2, stride: TS_Int2) -> Tuple[int, int]:
    kernel_size = ps_int2_repeat(kernel_size)
    padding = ps_int2_repeat(padding)
    stride = ps_int2_repeat(stride)
    padding_o = ((2 * padding[0] - kernel_size[0]) % stride[0], (2 * padding[1] - kernel_size[1]) % stride[1])
    return padding_o

# </editor-fold>
