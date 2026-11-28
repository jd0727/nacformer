import torch
import nac2

from custom.compare import try_fwdbkwd, max_diff, compare_funtion
from models.modules import conv_auto_pad
from utils import arange2dT, TV_Int2, ps_int2_repeat

import torch.nn.functional as F


# <editor-fold desc='核函数接口'>
class qk_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        attnmap, = nac2.qk_forward(
            query, key, kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(query, key, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return attnmap

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        query, key, = ctx.saved_tensors
        query_grad, key_grad = nac2.qk_backward(
            query, key, output_grad, kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (query_grad, key_grad, None, None)


class qkb_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
                kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        dotmap, = nac2.qkb_forward(
            query, key, bias, kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(query, key, bias, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return dotmap

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        query, key, bias, = ctx.saved_tensors
        query_grad, key_grad, bias_grad = nac2.qkb_backward(
            query, key, bias, output_grad, kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (query_grad, key_grad, bias_grad, None, None)


class qksb_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        dotmap, scldmap = nac2.qksb_forward(
            query, key, scale, bias, kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(query, key, scale, bias, dotmap)
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return scldmap

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        query, key, scale, bias, dotmap = ctx.saved_tensors
        query_grad, key_grad, scale_grad, bias_grad = nac2.qksb_backward(
            query, key, scale, bias, dotmap, output_grad, kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (query_grad, key_grad, scale_grad, bias_grad, None, None)


class av_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attnmap: torch.Tensor, value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        output, = nac2.av_forward(
            attnmap, value, kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(attnmap, value, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return output

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        attnmap, value = ctx.saved_tensors
        attnmap_grad, value_grad = nac2.av_backward(
            attnmap, value, output_grad, kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (attnmap_grad, value_grad, None, None)


class atv_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attnmap: torch.Tensor, theta: torch.Tensor, value: torch.Tensor,
                kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        output, = nac2.atv_forward(attnmap, theta, value,
                                   kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(attnmap, theta, value, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return output

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        attnmap, theta, value = ctx.saved_tensors
        attnmap_grad, theta_grad, value_grad = nac2.atv_backward(
            attnmap, theta, value, output_grad, kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (attnmap_grad, theta_grad, value_grad, None, None)


class agtv_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attnmap: torch.Tensor, gamma: torch.Tensor, theta: torch.Tensor, value: torch.Tensor,
                kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        output, = nac2.agtv_forward(attnmap, gamma, theta, value,
                                    kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(attnmap, gamma, theta, value, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return output

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        attnmap, gamma, theta, value = ctx.saved_tensors
        attnmap_grad, gamma_grad, theta_grad, value_grad = nac2.agtv_backward(
            attnmap, gamma, theta, value, output_grad,
            kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (attnmap_grad, gamma_grad, theta_grad, value_grad, None, None)


class qk_av_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        attnmap, output = nac2.qk_av_forward(
            query, key, value, kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(query, key, attnmap, value, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return output

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        query, key, attnmap, value = ctx.saved_tensors
        query_grad, key_grad, value_grad = nac2.qk_av_backward(
            query, key, attnmap, value, output_grad, kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (query_grad, key_grad, value_grad, None, None)


class qk_agtv_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor,
                gamma: torch.Tensor, theta: torch.Tensor, value: torch.Tensor,
                kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        attnmap, output = nac2.qk_agtv_forward(query, key, gamma, theta, value,
                                               kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(query, key, attnmap, gamma, theta, value, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return output

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        query, key, attnmap, gamma, theta, value = ctx.saved_tensors
        query_grad, key_grad, gamma_grad, theta_grad, value_grad = nac2.qk_agtv_backward(
            query, key, attnmap, gamma, theta, value, output_grad,
            kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (query_grad, key_grad, gamma_grad, theta_grad, value_grad, None, None)


class qkb_av_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
                value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        attnmap, output = nac2.qkb_av_forward(
            query, key, bias, value, kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(query, key, bias, attnmap, value, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return output

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        query, key, bias, attnmap, value = ctx.saved_tensors
        query_grad, key_grad, bias_grad, value_grad = nac2.qkb_av_backward(
            query, key, bias, attnmap, value, output_grad, kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (query_grad, key_grad, bias_grad, value_grad, None, None)

    # @staticmethod
    # def symbolic(g, query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
    #              value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    #     return g.op("QKB_AV", query, key, bias, value, kernel_size_i=kernel_size, stride_i=stride)


class qkb_agtv_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
                gamma: torch.Tensor, theta: torch.Tensor, value: torch.Tensor,
                kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        attnmap, output = nac2.qkb_agtv_forward(query, key, bias, gamma, theta, value,
                                                kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(query, key, bias, attnmap, gamma, theta, value, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return output

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        query, key, bias, attnmap, gamma, theta, value = ctx.saved_tensors
        query_grad, key_grad, bias_grad, gamma_grad, theta_grad, value_grad = nac2.qkb_agtv_backward(
            query, key, bias, attnmap, gamma, theta, value, output_grad,
            kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (query_grad, key_grad, bias_grad, gamma_grad, theta_grad, value_grad, None, None)

    @staticmethod
    def symbolic(g: torch.Graph, query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
                 gamma: torch.Tensor, theta: torch.Tensor, value: torch.Tensor,
                 kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        return g.op('qkb_agtv_ker', query, key, bias, gamma, theta, value)


class qksb_agtv_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                gamma: torch.Tensor, theta: torch.Tensor, value: torch.Tensor,
                kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        dotmap, attnmap, output = nac2.qksb_agtv_forward(
            query, key, scale, bias, gamma, theta, value, kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(query, key, scale, bias, dotmap, attnmap, gamma, theta, value, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return output

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        query, key, scale, bias, dotmap, attnmap, gamma, theta, value = ctx.saved_tensors
        query_grad, key_grad, scale_grad, bias_grad, gamma_grad, theta_grad, value_grad = nac2.qksb_agtv_backward(
            query, key, scale, bias, dotmap, attnmap, gamma, theta, value, output_grad,
            kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (query_grad, key_grad, scale_grad, bias_grad, gamma_grad, theta_grad, value_grad, None, None)


class qksb_av_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
        stride = ps_int2_repeat(stride)
        kernel_size = ps_int2_repeat(kernel_size)
        dotmap, attnmap, output = nac2.qksb_av_forward(
            query, key, scale, bias, value, kernel_size[0], kernel_size[1], stride[0], stride[1])
        ctx.save_for_backward(query, key, scale, bias, dotmap, attnmap, value, )
        ctx.stride = stride
        ctx.kernel_size = kernel_size
        return output

    @staticmethod
    def backward(ctx, output_grad: torch.Tensor):
        stride = ctx.stride
        kernel_size = ctx.kernel_size
        query, key, scale, bias, dotmap, attnmap, value = ctx.saved_tensors
        query_grad, key_grad, scale_grad, bias_grad, value_grad = nac2.qksb_av_backward(
            query, key, scale, bias, dotmap, attnmap, value, output_grad,
            kernel_size[0], kernel_size[1], stride[0], stride[1])
        return (query_grad, key_grad, scale_grad, bias_grad, value_grad, None, None)


# </editor-fold>

# <editor-fold desc='torch等价实现'>

def qk_torch(query: torch.Tensor, key: torch.Tensor,
             kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    stride = ps_int2_repeat(stride)
    kernel_size = ps_int2_repeat(kernel_size)
    B, Nh, Cqk, Hq, Wq = query.size()
    _, _, _, Hkv, Wkv = key.size()
    Nof = kernel_size[0] * kernel_size[1]
    Bh = B * Nh
    assert key.size() == (B, Nh, Cqk, Hkv, Wkv)

    query = query.view(Bh, Cqk, Hq * Wq, 1).permute(0, 2, 3, 1) * (Cqk ** (-0.5))

    key = key.view(Bh, Cqk, Hkv, Wkv)
    key_u = F.unfold(key, kernel_size=kernel_size, stride=stride, padding=conv_auto_pad(kernel_size, 1))
    key_u = key_u.view(Bh, Cqk, Nof, Hkv * Wkv).permute(0, 3, 1, 2)

    dotmap = query @ key_u
    dotmap = dotmap.view(B, Nh, Hq, Wq, Nof)
    return dotmap


def qkb_torch(query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
              kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    dotmap = qk_torch(query, key, kernel_size=kernel_size, stride=stride)
    bias = bias.unsqueeze(-2).unsqueeze(-2).expand_as(dotmap)
    dotmap = dotmap + bias

    return dotmap


def qksb_torch(query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
               kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    dotmap = qk_torch(query, key, kernel_size=kernel_size, stride=stride)
    bias = bias.unsqueeze(-2).unsqueeze(-2).expand_as(dotmap)
    scale = scale.unsqueeze(-2).unsqueeze(-2).expand_as(dotmap)
    dotmap = dotmap * scale + bias
    return dotmap


def av_torch(attnmap: torch.Tensor, value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    stride = ps_int2_repeat(stride)
    kernel_size = ps_int2_repeat(kernel_size)
    B, Nh, Hq, Wq, Nof = attnmap.size()
    _, _, Cv, Hkv, Wkv = value.size()
    Bh = B * Nh
    assert value.size(0) == B

    value = value.view(Bh, Cv, Hkv, Wkv)
    value_u = F.unfold(value, kernel_size=kernel_size, stride=stride, padding=conv_auto_pad(kernel_size, 1))
    value_u = value_u.view(B, Nh, Cv, Nof, Hq, Wq).permute(0, 1, 2, 4, 5, 3)

    out = torch.sum(attnmap.view(B, Nh, 1, Hq, Wq, Nof) * value_u, dim=-1)
    return out


def atv_torch(attnmap: torch.Tensor, theta: torch.Tensor,
              value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    stride = ps_int2_repeat(stride)
    kernel_size = ps_int2_repeat(kernel_size)
    B, Nh, Hq, Wq, Nof = attnmap.size()
    _, _, Cv, Hkv, Wkv = value.size()
    Bh = B * Nh
    assert value.size(0) == B

    value = value.view(Bh, Cv, Hkv, Wkv)
    value_u = F.unfold(value, kernel_size=kernel_size, stride=stride, padding=conv_auto_pad(kernel_size, 1))
    value_u = value_u.view(B, Nh, Cv, Nof, Hq, Wq).permute(0, 1, 2, 4, 5, 3)

    attnmap = attnmap.view(B, Nh, 1, Hq, Wq, Nof)
    theta = theta.view(B, Nh, Cv, 1, 1, Nof)
    cmp_attn = attnmap + theta
    out = torch.sum(cmp_attn * value_u, dim=-1)
    return out


def agtv_torch(attnmap: torch.Tensor, gamma: torch.Tensor, theta: torch.Tensor,
               value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    stride = ps_int2_repeat(stride)
    kernel_size = ps_int2_repeat(kernel_size)
    B, Nh, Hq, Wq, Nof = attnmap.size()
    _, _, Cv, Hkv, Wkv = value.size()
    Bh = B * Nh
    assert value.size(0) == B

    value = value.view(Bh, Cv, Hkv, Wkv)
    value_u = F.unfold(value, kernel_size=kernel_size, stride=stride, padding=conv_auto_pad(kernel_size, 1))
    value_u = value_u.view(B, Nh, Cv, Nof, Hq, Wq).permute(0, 1, 2, 4, 5, 3)

    attnmap = attnmap.view(B, Nh, 1, Hq, Wq, Nof)
    gamma = gamma.view(B, Nh, Cv, 1, 1, Nof)
    theta = theta.view(B, Nh, Cv, 1, 1, Nof)
    cmp_attn = attnmap * gamma + theta
    out = torch.sum(cmp_attn * value_u, dim=-1)
    return out


def qk_av_torch(query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    dotmap = qk_torch(query, key, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = av_torch(attnmap, value, kernel_size=kernel_size, stride=stride)
    return out


def qk_agtv_torch(query: torch.Tensor, key: torch.Tensor, gamma: torch.Tensor, theta: torch.Tensor,
                  value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    dotmap = qk_torch(query, key, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = agtv_torch(attnmap, gamma, theta, value, kernel_size=kernel_size, stride=stride)
    return out


def qkb_av_torch(query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
                 value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    dotmap = qkb_torch(query, key, bias, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = av_torch(attnmap, value, kernel_size=kernel_size, stride=stride)
    return out


def qkb_agtv_torch(query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor, gamma: torch.Tensor, theta: torch.Tensor,
                   value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    dotmap = qkb_torch(query, key, bias, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = agtv_torch(attnmap, gamma, theta, value, kernel_size=kernel_size, stride=stride)
    return out


def qksb_agtv_torch(query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor,
                    bias: torch.Tensor, gamma: torch.Tensor, theta: torch.Tensor,
                    value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    dotmap = qksb_torch(query, key, scale, bias, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = agtv_torch(attnmap, gamma, theta, value, kernel_size=kernel_size, stride=stride)
    return out


def qksb_av_torch(query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor,
                  bias: torch.Tensor, value: torch.Tensor, kernel_size: TV_Int2 = 1, stride: TV_Int2 = 1):
    dotmap = qksb_torch(query, key, scale, bias, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = av_torch(attnmap, value, kernel_size=kernel_size, stride=stride)
    return out


# </editor-fold>

# <editor-fold desc='一致性检验'>


def check_qk(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 1
    num_head = 1
    chan_qk = 3
    height_kv = 5
    width_kv = 5
    height_q = 5
    width_q = 5
    stride = 1
    kernel_size = 3

    num_offset = kernel_size ** 2
    query = torch.rand(batch, num_head, chan_qk, height_q, width_q).float()
    key = torch.rand(batch, num_head, chan_qk, height_kv, width_kv).float()
    loss_power = torch.rand(batch, num_head, height_q, width_q, num_offset).float()
    args = (query, key, kernel_size, stride)
    names = ('O', 'QG', 'KG')
    compare_funtion(qk_torch, qk_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_qkb(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 10
    num_head = 10
    chan_qk = 30
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    num_offset = kernel_size ** 2
    query = torch.rand(batch, num_head, chan_qk, height_q, width_q).float()
    key = torch.rand(batch, num_head, chan_qk, height_kv, width_kv).float()
    bias = torch.rand(num_head, num_offset).float()
    # bias = torch.rand(num_head, num_offset).float()
    loss_power = torch.rand(batch, num_head, height_q, width_q, num_offset).float()
    args = (query, key, bias, kernel_size, stride)
    names = ('O', 'QG', 'KG', 'BG')
    compare_funtion(qkb_torch, qkb_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_qksb(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 10
    num_head = 10
    chan_qk = 30
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    num_offset = kernel_size ** 2
    query = torch.rand(batch, num_head, chan_qk, height_q, width_q).float()
    key = torch.rand(batch, num_head, chan_qk, height_kv, width_kv).float()
    bias = torch.rand(num_head, num_offset).float()
    scale = torch.rand(num_head, num_offset).float()
    loss_power = torch.rand(batch, num_head, height_q, width_q, num_offset).float()
    args = (query, key, scale, bias, kernel_size, stride)
    names = ('O', 'QG', 'KG', 'SG', 'BG')
    compare_funtion(qksb_torch, qksb_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_av(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 10
    num_head = 10
    chan_v = 40
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    num_offset = kernel_size ** 2
    attnmap = torch.ones(batch, num_head, height_q, width_q, num_offset).float()
    value = torch.ones(batch, num_head, chan_v, height_kv, width_kv).float()
    loss_power = torch.rand(batch, num_head, chan_v, height_q, width_q).float()

    args = (attnmap, value, kernel_size, stride)
    names = ('O', 'AG', 'VG')
    compare_funtion(av_torch, av_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_atv(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 20
    num_head = 10
    chan_v = 40
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    num_offset = kernel_size ** 2
    attnmap = torch.rand(batch, num_head, height_q, width_q, num_offset).float()
    value = torch.rand(batch, num_head, chan_v, height_kv, width_kv).float()
    theta = torch.rand(batch, num_head, chan_v, num_offset).float()
    loss_power = torch.rand(batch, num_head, chan_v, height_q, width_q).float()
    args = (attnmap, theta, value, kernel_size, stride)
    names = ('O', 'AG', 'TG', 'VG')
    compare_funtion(atv_torch, atv_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_agtv(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 10
    num_head = 10
    chan_v = 16
    # height_kv = 56
    # width_kv = 56
    # height_q = 56
    # width_q = 56

    height_kv = 6
    width_kv = 6
    height_q = 6
    width_q = 6

    stride = 1
    kernel_size = 9
    num_offset = kernel_size ** 2
    attnmap = torch.rand(batch, num_head, height_q, width_q, num_offset).float()
    value = torch.rand(batch, num_head, chan_v, height_kv, width_kv).float()
    gamma = torch.rand(batch, num_head, chan_v, num_offset).float()
    theta = torch.rand(batch, num_head, chan_v, num_offset).float()
    loss_power = torch.rand(batch, num_head, chan_v, height_q, width_q).float()
    args = (attnmap, gamma, theta, value, kernel_size, stride)
    names = ('O', 'AG', 'GG', 'TG', 'VG')
    compare_funtion(agtv_torch, agtv_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_qk_av(device=torch.device('cuda:1'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 2
    num_head = 1
    chan_qk = 30
    chan_v = 40
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    query = torch.rand(batch, num_head, chan_qk, height_q, width_q).float()
    key = torch.rand(batch, num_head, chan_qk, height_kv, width_kv).float()
    value = torch.rand(batch, num_head, chan_v, height_kv, width_kv).float()
    loss_power = torch.rand(batch, num_head, chan_v, height_q, width_q).float()
    args = (query, key, value, kernel_size, stride)
    names = ('O', 'QG', 'KG', 'VG')
    compare_funtion(qk_av_torch, qk_av_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_qk_agtv(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 20
    num_head = 10
    chan_qk = 30
    chan_v = 40
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    num_offset = kernel_size ** 2
    query = torch.rand(batch, num_head, chan_qk, height_q, width_q).float()
    key = torch.rand(batch, num_head, chan_qk, height_kv, width_kv).float()
    value = torch.rand(batch, num_head, chan_v, height_kv, width_kv).float()
    gamma = torch.rand(batch, num_head, chan_v, num_offset).float()
    theta = torch.rand(batch, num_head, chan_v, num_offset).float()
    loss_power = torch.rand(batch, num_head, chan_v, height_q, width_q).float()
    args = (query, key, gamma, theta, value, kernel_size, stride)
    names = ('O', 'QG', 'KG', 'GG', 'TG', 'VG')
    compare_funtion(qk_agtv_torch, qk_agtv_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_qkb_av(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 20
    num_head = 10
    chan_qk = 30
    chan_v = 40
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    num_offset = kernel_size ** 2
    query = torch.rand(batch, num_head, chan_qk, height_q, width_q).float()
    key = torch.rand(batch, num_head, chan_qk, height_kv, width_kv).float()
    bias = torch.rand(num_head, num_offset).float()
    value = torch.rand(batch, num_head, chan_v, height_kv, width_kv).float()
    loss_power = torch.rand(batch, num_head, chan_v, height_q, width_q).float()
    args = (query, key, bias, value, kernel_size, stride)
    names = ('O', 'QG', 'KG', 'BG', 'VG')
    compare_funtion(qkb_av_torch, qkb_av_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_qkb_agtv(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 20
    num_head = 10
    chan_qk = 30
    chan_v = 40
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    num_offset = kernel_size ** 2
    query = torch.rand(batch, num_head, chan_qk, height_q, width_q).float()
    key = torch.rand(batch, num_head, chan_qk, height_kv, width_kv).float()
    bias = torch.rand(num_head, num_offset).float()
    value = torch.rand(batch, num_head, chan_v, height_kv, width_kv).float()
    gamma = torch.rand(batch, num_head, chan_v, num_offset).float()
    theta = torch.rand(batch, num_head, chan_v, num_offset).float()
    loss_power = torch.rand(batch, num_head, chan_v, height_q, width_q).float()
    args = (query, key, bias, gamma, theta, value, kernel_size, stride)
    names = ('O', 'QG', 'KG', 'BG', 'GG', 'TG', 'VG')
    compare_funtion(qkb_agtv_torch, qkb_agtv_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_qksb_agtv(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 20
    num_head = 10
    chan_qk = 30
    chan_v = 40
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    num_offset = kernel_size ** 2
    query = torch.rand(batch, num_head, chan_qk, height_q, width_q).float()
    key = torch.rand(batch, num_head, chan_qk, height_kv, width_kv).float()
    scale = torch.rand(num_head, num_offset).float()
    bias = torch.rand(num_head, num_offset).float()
    value = torch.rand(batch, num_head, chan_v, height_kv, width_kv).float()
    gamma = torch.rand(batch, num_head, chan_v, num_offset).float()
    theta = torch.rand(batch, num_head, chan_v, num_offset).float()
    loss_power = torch.rand(batch, num_head, chan_v, height_q, width_q).float()
    args = (query, key, scale, bias, gamma, theta, value, kernel_size, stride)
    names = ('O', 'QG', 'KG', 'SG', 'BG', 'GG', 'TG', 'VG')
    compare_funtion(qksb_agtv_torch, qksb_agtv_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


def check_qksb_av(device=torch.device('cuda:0'), num_iter=10, grad_enabled=True, forward_only=False):
    batch = 10
    num_head = 10
    chan_qk = 30
    chan_v = 40
    height_kv = 50
    width_kv = 50
    height_q = 50
    width_q = 50
    stride = 1
    kernel_size = 3
    num_offset = kernel_size ** 2
    query = torch.rand(batch, num_head, chan_qk, height_q, width_q).float()
    key = torch.rand(batch, num_head, chan_qk, height_kv, width_kv).float()
    scale = torch.rand(num_head, num_offset).float()
    bias = torch.rand(num_head, num_offset).float()
    value = torch.rand(batch, num_head, chan_v, height_kv, width_kv).float()
    loss_power = torch.rand(batch, num_head, chan_v, height_q, width_q).float()
    args = (query, key, scale, bias, value, kernel_size, stride)
    names = ('O', 'QG', 'KG', 'SG', 'BG', 'VG')
    compare_funtion(qksb_av_torch, qksb_av_ker.apply, args, names=names, loss_power=loss_power, num_iter=num_iter,
                    grad_enabled=grad_enabled, forward_only=forward_only,
                    device=device)


# </editor-fold>


if __name__ == '__main__':
    # check_av(device=torch.device('cpu'))
    check_av()
    # check_atv()
    # check_agtv(device=torch.device('cpu'))
    # check_qk_av()
    # check_qkb_agtv()
    # check_qksb_agtv()
    # check_qkb_av()
    # check_agtv(forward_only=False)
    # check_qksb_av()
    # check_qksb()
    # check_qkb(forward_only=True)
    # check_agtv(device=torch.device('cpu'))
    # check_qk(device=torch.device('cpu'))
