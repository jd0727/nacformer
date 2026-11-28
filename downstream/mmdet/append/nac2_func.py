import nac2

from .other import *


# <editor-fold desc='核函数接口'>
class qk_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
                kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
                kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
    def forward(ctx, attnmap: torch.Tensor, value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
                kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
                kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
                value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
                kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
                value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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


class qkb_agtv_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
                gamma: torch.Tensor, theta: torch.Tensor, value: torch.Tensor,
                kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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


class qksb_agtv_ker(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
                gamma: torch.Tensor, theta: torch.Tensor, value: torch.Tensor,
                kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
                value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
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
             kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    stride = ps_int2_repeat(stride)
    kernel_size = ps_int2_repeat(kernel_size)
    B, Nh, Cqk, Hq, Wq = query.size()
    _, _, _, Hkv, Wkv = key.size()
    Nof = kernel_size[0] * kernel_size[1]
    Bh = B * Nh
    assert key.size() == (B, Nh, Cqk, Hkv, Wkv)

    query = query.view(Bh, Cqk, Hq * Wq, 1).permute(0, 2, 3, 1)

    key = key.view(Bh, Cqk, Hkv, Wkv)
    key_u = F.unfold(key, kernel_size=kernel_size, stride=stride, padding=conv_auto_pad(kernel_size, 1))
    key_u = key_u.view(Bh, Cqk, Nof, Hkv * Wkv).permute(0, 3, 1, 2)

    dotmap = query @ key_u
    dotmap = dotmap.view(B, Nh, Hq, Wq, Nof)
    return dotmap


def qkb_torch(query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
              kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    dotmap = qk_torch(query, key, kernel_size=kernel_size, stride=stride)
    bias = bias.unsqueeze(-2).unsqueeze(-2).expand_as(dotmap)
    dotmap = dotmap + bias

    return dotmap


def qksb_torch(query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor,
               kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    dotmap = qk_torch(query, key, kernel_size=kernel_size, stride=stride)
    bias = bias.unsqueeze(-2).unsqueeze(-2).expand_as(dotmap)
    scale = scale.unsqueeze(-2).unsqueeze(-2).expand_as(dotmap)
    dotmap = dotmap * scale + bias
    return dotmap


def av_torch(attnmap: torch.Tensor, value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    stride = ps_int2_repeat(stride)
    kernel_size = ps_int2_repeat(kernel_size)
    B, Nh, Hq, Wq, Nof = attnmap.size()
    _, _, Cv, Hkv, Wkv = value.size()
    Bh = B * Nh
    assert value.size(0) == B

    value = value.view(Bh, Cv, Hkv, Wkv)
    value_u = F.unfold(value, kernel_size=kernel_size, stride=stride, padding=conv_auto_pad(kernel_size, 1))
    value_u = value_u.view(B, Nh, Cv, Nof, Hkv, Wkv).permute(0, 1, 2, 4, 5, 3)

    out = torch.sum(attnmap.view(B, Nh, 1, Hkv, Wkv, Nof) * value_u, dim=-1)
    return out


def agtv_torch(attnmap: torch.Tensor, gamma: torch.Tensor, theta: torch.Tensor,
               value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    stride = ps_int2_repeat(stride)
    kernel_size = ps_int2_repeat(kernel_size)
    B, Nh, Hq, Wq, Nof = attnmap.size()
    _, _, Cv, Hkv, Wkv = value.size()
    Bh = B * Nh
    assert value.size(0) == B

    value = value.view(Bh, Cv, Hkv, Wkv)
    value_u = F.unfold(value, kernel_size=kernel_size, stride=stride, padding=conv_auto_pad(kernel_size, 1))
    value_u = value_u.view(B, Nh, Cv, Nof, Hkv, Wkv).permute(0, 1, 2, 4, 5, 3)

    attnmap = attnmap.view(B, Nh, 1, Hq, Wq, Nof)
    gamma = gamma.view(B, Nh, Cv, 1, 1, Nof)
    theta = theta.view(B, Nh, Cv, 1, 1, Nof)
    cmp_attn = attnmap * gamma + theta
    out = torch.sum(cmp_attn * value_u, dim=-1)
    return out


def qk_av_torch(query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    dotmap = qk_torch(query, key, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = av_torch(attnmap, value, kernel_size=kernel_size, stride=stride)
    return out


def qk_agtv_torch(query: torch.Tensor, key: torch.Tensor, gamma: torch.Tensor, theta: torch.Tensor,
                  value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    dotmap = qk_torch(query, key, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = agtv_torch(attnmap, gamma, theta, value, kernel_size=kernel_size, stride=stride)
    return out


def qkb_av_torch(query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor,
                 value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    dotmap = qkb_torch(query, key, bias, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = av_torch(attnmap, value, kernel_size=kernel_size, stride=stride)
    return out


def qkb_agtv_torch(query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor, gamma: torch.Tensor, theta: torch.Tensor,
                   value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    dotmap = qkb_torch(query, key, bias, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = agtv_torch(attnmap, gamma, theta, value, kernel_size=kernel_size, stride=stride)
    return out


def qksb_agtv_torch(query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor,
                    bias: torch.Tensor, gamma: torch.Tensor, theta: torch.Tensor,
                    value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    dotmap = qksb_torch(query, key, scale, bias, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = agtv_torch(attnmap, gamma, theta, value, kernel_size=kernel_size, stride=stride)
    return out


def qksb_av_torch(query: torch.Tensor, key: torch.Tensor, scale: torch.Tensor,
                  bias: torch.Tensor, value: torch.Tensor, kernel_size: TS_Int2 = 1, stride: TS_Int2 = 1):
    dotmap = qksb_torch(query, key, scale, bias, kernel_size=kernel_size, stride=stride)
    attnmap = torch.softmax(dotmap, dim=-1)
    out = av_torch(attnmap, value, kernel_size=kernel_size, stride=stride)
    return out

# </editor-fold>
