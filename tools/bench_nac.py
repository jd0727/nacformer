"""Operator-level benchmark for the NAC layer (Table 9 protocol).

5 warm-up iterations, then 20 timed iterations measured as one block with
torch.cuda.synchronize() before and after; the mean is reported.

Example:
    python tools/bench_nac.py --batch 1 --channels 64 --size 56 --heads 8 --kernel 7
"""

import argparse
import time

import torch
import nac2


def count_delay(fn, num_warmup=5, num_iter=20):
    torch.cuda.synchronize()
    for _ in range(num_warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(num_iter):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / num_iter * 1000.0  # ms


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--channels', type=int, default=64)
    p.add_argument('--size', type=int, default=56)
    p.add_argument('--heads', type=int, default=8)
    p.add_argument('--kernel', type=int, default=7)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()

    dev = torch.device(args.device)
    torch.manual_seed(0)
    B, C, S, H, K = args.batch, args.channels, args.size, args.heads, args.kernel
    Ch, Nk = C // H, K * K

    q = torch.randn(B, H, Ch, S, S, device=dev)
    k = torch.randn(B, H, Ch, S, S, device=dev)
    v = torch.randn(B, H, Ch, S, S, device=dev)
    bias = torch.randn(B, H, Nk, device=dev) * 0.02
    gamma = torch.rand(B, H, Nk, device=dev)
    theta = torch.rand(B, H, Ch, device=dev)

    na = count_delay(lambda: nac2.qkb_av_forward(q, k, bias, v, K, K, 1, 1))
    nac = count_delay(lambda: nac2.qkb_agtv_forward(q, k, bias, gamma, theta, v, K, K, 1, 1))

    print('shape : B={} C={} {}x{} heads={} k={}'.format(B, C, S, S, H, K))
    print('NA  core (qkb_av)    : {:.4f} ms'.format(na))
    print('NAC core (qkb_agtv)  : {:.4f} ms  (+{:.1f}%)'.format(nac, (nac / na - 1) * 100))


if __name__ == '__main__':
    main()
