"""Optional KataGo source-parity test for the compact NBT trunk, independent of CI.

Run with KataGo 7c2d949c89872bcb040e8ee1189cd3193ee4a3bb (not a runtime requirement):
PYTHONPATH=/path/to/KataGo/python:. python tools/verify_katago_nbt_core.py

The source reference's input/output adapters are intentionally not tested here:
GoCube deliberately replaces them. All nested block and final-normalization
parameters are individually mapped, with nonzero gamma/beta to check learned
affine terms, and only reference RoPE tables are changed to toroidal geometry.
"""
import math
import torch
from torch.nn import functional as F
from katago.train.model_pytorch import Model
from katago.train import modelconfigs
from gocube_golden.board_spec import BoardSpec
from gocube_golden.katago_nbt import KataGoNBT5Torus

CONFIG = "b5c192h3nbttfrs-fson-silu-rsnh"


def copy(dest, src):
    assert dest.numel() == src.numel()
    dest.copy_(src.reshape_as(dest))


def remap_projection(own, original):
    assert own.scale == original.norm.scale
    copy(own.gamma, original.norm.gamma)
    copy(own.beta, original.norm.beta)
    copy(own.projection.weight, original.conv.weight)


def measure(n):
    cfg = modelconfigs.get_config(CONFIG)
    torch.manual_seed(844)
    original = Model(cfg, n)
    original.initialize()
    original.eval()
    own = KataGoNBT5Torus(hidden=192, blocks=5, board=BoardSpec(n, n, 1.5)).eval()
    # Obtain reference cos/sin independently from the design formula, rathe
    # than taking the tables computed by the implementation under test.
    row, col = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    freq = (2 * math.pi/n) * torch.arange(1, 9, dtype=torch.float64)
    angles = torch.cat((row.flatten()[:, None] * freq, col.flatten()[:, None] * freq),
                       dim=1).repeat_interleave(2, dim=1)
    cos, sin = angles.cos().float(), angles.sin().float()
    torch.testing.assert_close(own.rope_cos, cos, atol=1e-7, rtol=1e-7)
    torch.testing.assert_close(own.rope_sin, sin, atol=1e-7, rtol=1e-7)
    with torch.no_grad():
        for name, p in original.named_parameters():
            if name.startswith(("blocks.", "norm_trunkfinal.")) and (
                    name.endswith(("gamma", "beta", "norm.weight", "norm1.weight"))):
                p.add_(0.1 * torch.randn_like(p))
        assert len(own.blocks) == len(original.blocks) == 5
        for ours, upstream in zip(own.blocks, original.blocks):
            remap_projection(ours.entry, upstream.normactconvp)
            remap_projection(ours.exit, upstream.normactconvq)
            assert len(ours.inner) == 2 and len(upstream.blockstack) == 4
            for j, unit in enumerate(ours.inner):
                attn, ffn = upstream.blockstack[2*j:2*j+2]
                assert not attn.learnable_rope and not attn.use_gab and not attn.use_tab
                assert not ffn.use_depthwise_conv and ffn.use_swiglu
                copy(unit.attention_norm.weight, attn.norm1.weight)
                copy(unit.ffn_norm.weight, ffn.norm.weight)
                for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    copy(getattr(unit, name).weight, getattr(attn, name).weight)
                for name in ("ffn_linear1", "ffn_linear_gate", "ffn_linear2"):
                    copy(getattr(unit, name).weight, getattr(ffn, name).weight)
                copy(attn.cos_cached, cos)
                copy(attn.sin_cached, sin)
        copy(own.output_norm.weight, original.norm_trunkfinal.gamma)
        copy(own.output_norm.bias, original.norm_trunkfinal.beta)
        b, c, s = 2, 192, n*n
        x = torch.randn(b, s, c)
        y = x.clone()
        mask = torch.ones(b, s, 1)
        mask_sum_hw = torch.full((b, 1, 1, 1), s, dtype=torch.float32)
        kwargs = dict(mask=mask, mask_sum_hw=mask_sum_hw,
                      mask_sum=float(b*s), extra_outputs=None)
        errors = []
        assert len(own.blocks) == len(original.blocks) == 5
        for ours, upstream in zip(own.blocks, original.blocks):
            x = ours(x, own.rope_cos, own.rope_sin)
            y = y + upstream(y, **kwargs)  # upstream returns only residual
            torch.testing.assert_close(x, y, atol=7e-6, rtol=2e-5)
            errors.append(float((x-y).abs().max()))
        y = y.transpose(1, 2).contiguous().reshape(b, c, n, n)
        y = original.act_trunkfinal(original.norm_trunkfinal(y,
                    mask=torch.ones(b, 1, n, n), mask_sum_hw=mask_sum_hw,
                    mask_sum=float(b*s))).flatten(2).transpose(1, 2)
        x = F.silu(own.output_norm(x))
        torch.testing.assert_close(x, y, atol=7e-6, rtol=2e-5)
        count_ref = sum(p.numel() for p in original.blocks.parameters()) + sum(
            p.numel() for p in original.norm_trunkfinal.parameters())
        count_own = sum(p.numel() for p in own.blocks.parameters()) + sum(
            p.numel() for p in own.output_norm.parameters())
        assert count_ref == count_own
        print(f"{n}x{n}: {count_own:,} core params, maximum block errors {errors}, "
              f"final {(x-y).abs().max().item():.3g}",
              flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for n in (9, 16, 19):
        measure(n)
