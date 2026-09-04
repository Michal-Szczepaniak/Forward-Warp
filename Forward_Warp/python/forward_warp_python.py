import torch
from torch.nn import Module, Parameter
from torch.autograd import Function


class Forward_Warp_Python:
    @staticmethod
    def forward(im0, flow, interpolation_mode):
        im1 = torch.zeros_like(im0)
        B = im0.shape[0]
        H = im0.shape[2]
        W = im0.shape[3]
        if interpolation_mode == 0:
            # Vectorized replacement for what used to be a triple-nested
            # per-pixel Python loop here (for b: for h: for w: ...) - on
            # CPU that's GIL-bound single-core Python, ~H*W iterations per
            # frame (2M+ at 1080p), which made any real-resolution CPU
            # splat run take drastically longer than the actual pixel math
            # warrants (measured: a single 1920x1080 batch of 10 frames
            # didn't finish one outer chunk's first few batches in several
            # minutes). More cores/threads can't fix a serial Python loop -
            # this replaces it with the exact same bilinear-splat math
            # expressed as batched tensor ops (floor/clamp/scatter_add_),
            # which both avoids the interpreter overhead and lets PyTorch's
            # own CPU kernels parallelize across cores.
            #
            # Mathematically identical to the loop this replaced: same
            # bilinear weights, same all-4-corners-in-bounds requirement
            # (a pixel whose splat footprint would touch the image border
            # contributes nothing, matching the original's exact condition
            # rather than clamping/clipping it in), same order-independent
            # accumulation (scatter_add_ sums duplicate destination indices
            # exactly like the original's `+=` did across source pixels
            # that land on the same output pixel).
            dtype = im0.dtype
            h_idx = torch.arange(H, device=im0.device, dtype=dtype).view(1, H, 1)
            w_idx = torch.arange(W, device=im0.device, dtype=dtype).view(1, 1, W)
            x = w_idx + flow[..., 0]  # [B,H,W]
            y = h_idx + flow[..., 1]  # [B,H,W]
            x0 = torch.floor(x)
            y0 = torch.floor(y)
            x1 = x0 + 1
            y1 = y0 + 1

            valid = ((x0 >= 0) & (x1 < W) & (y0 >= 0) & (y1 < H)).to(dtype)

            nw_k = (x1 - x) * (y1 - y) * valid
            ne_k = (x - x0) * (y1 - y) * valid
            sw_k = (x1 - x) * (y - y0) * valid
            se_k = (x - x0) * (y - y0) * valid

            # Clamped only for safe indexing - the corresponding weight is
            # already zeroed above via `valid` wherever a corner would
            # actually fall outside the image, so a clamped-but-invalid
            # index always contributes exactly 0.
            x0c = x0.clamp(0, W - 1).long()
            x1c = x1.clamp(0, W - 1).long()
            y0c = y0.clamp(0, H - 1).long()
            y1c = y1.clamp(0, H - 1).long()

            flat = im1.view(B, -1, H * W)
            src = im0.reshape(B, -1, H * W)
            n_chan = flat.shape[1]

            def scatter_corner(yc, xc, k):
                idx = (yc * W + xc).view(B, 1, H * W).expand(-1, n_chan, -1)
                flat.scatter_add_(2, idx, src * k.view(B, 1, H * W))

            scatter_corner(y0c, x0c, nw_k)
            scatter_corner(y0c, x1c, ne_k)
            scatter_corner(y1c, x0c, sw_k)
            scatter_corner(y1c, x1c, se_k)
        else:
            round_flow = torch.round(flow)
            for b in range(B):
                for h in range(H):
                    for w in range(W):
                        x = w + int(round_flow[b, h, w, 0])
                        y = h + int(round_flow[b, h, w, 1])
                        if x >= 0 and x < W and y >= 0 and y < H:
                            im1[b, :, y, x] = im0[b, :, h, w]
        return im1

    @staticmethod
    def backward(grad_output, im0, flow, interpolation_mode):
        B = grad_output.shape[0]
        C = grad_output.shape[1]
        H = grad_output.shape[2]
        W = grad_output.shape[3]
        im0_grad = torch.zeros_like(grad_output)
        flow_grad = torch.empty([B, H, W, 2])
        if interpolation_mode == 0:
            for b in range(B):
                for h in range(H):
                    for w in range(W):
                        x = w + flow[b, h, w, 0]
                        y = h + flow[b, h, w, 1]
                        x_f = int(torch.floor(x))
                        y_f = int(torch.floor(y))
                        x_c = x_f+1
                        y_c = y_f+1
                        nw = (x_f, y_f)
                        ne = (x_c, y_f)
                        sw = (x_f, y_c)
                        se = (x_c, y_c)
                        p = im0[b, :, h, w]
                        if nw[0] >= 0 and se[0] < W and nw[1] >= 0 and se[1] < H:
                            nw_k = (se[0]-x)*(se[1]-y)
                            ne_k = (x-sw[0])*(sw[1]-y)
                            sw_k = (ne[0]-x)*(y-ne[1])
                            se_k = (x-nw[0])*(y-nw[1])
                            nw_grad = grad_output[b, :, nw[1], nw[0]]
                            ne_grad = grad_output[b, :, ne[1], ne[0]]
                            sw_grad = grad_output[b, :, sw[1], sw[0]]
                            se_grad = grad_output[b, :, se[1], se[0]]
                            im0_grad[b, :, h, w] += nw_k*nw_grad
                            im0_grad[b, :, h, w] += ne_k*ne_grad
                            im0_grad[b, :, h, w] += sw_k*sw_grad
                            im0_grad[b, :, h, w] += se_k*se_grad
                            flow_grad_x = torch.zeros(C)
                            flow_grad_y = torch.zeros(C)
                            flow_grad_x -= (y_c-y)*p*nw_grad
                            flow_grad_y -= (x_c-x)*p*nw_grad
                            flow_grad_x += (y_c-y)*p*ne_grad
                            flow_grad_y -= (x-x_f)*p*ne_grad
                            flow_grad_x -= (y-y_f)*p*sw_grad
                            flow_grad_y += (x_c-x)*p*sw_grad
                            flow_grad_x += (y-y_f)*p*se_grad
                            flow_grad_y += (x-x_f)*p*se_grad
                            flow_grad[b, h, w, 0] = torch.sum(flow_grad_x)
                            flow_grad[b, h, w, 1] = torch.sum(flow_grad_y)
        else:
            round_flow = torch.round(flow)
            for b in range(B):
                for h in range(H):
                    for w in range(W):
                        x = w + int(round_flow[b, h, w, 0])
                        y = h + int(round_flow[b, h, w, 1])
                        if x >= 0 and x < W and y >= 0 and y < H:
                            im0_grad[b, :, h, w] = grad_output[b, :, y, x]
        return im0_grad, flow_grad
