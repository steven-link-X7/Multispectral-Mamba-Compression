from functools import partial
import importlib.util
import math
from pathlib import Path
import sysconfig
from typing import Callable, Iterable, Union

import config as cfg
from einops import rearrange, repeat
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
except Exception:
    try:
        _interface_path = (
            Path(sysconfig.get_paths()["purelib"])
            / "mamba_ssm"
            / "ops"
            / "selective_scan_interface.py"
        )
        _spec = importlib.util.spec_from_file_location("_mamba_selective_scan", _interface_path)
        _mod = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        selective_scan_fn = _mod.selective_scan_fn
    except Exception:
        selective_scan_fn = None


def selective_scan_ref(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor = None,
    z: torch.Tensor = None,
    delta_bias: torch.Tensor = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
):
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3
    if A.is_complex():
        if is_variable_B:
            B = torch.view_as_complex(rearrange(B.float(), "... (L two) -> ... L two", two=2))
        if is_variable_C:
            C = torch.view_as_complex(rearrange(C.float(), "... (L two) -> ... L two", two=2))
    else:
        B = B.float()
        C = C.float()
    state = A.new_zeros((batch, dim, dstate))
    ys = []
    delta_a = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    if not is_variable_B:
        delta_bu = torch.einsum("bdl,dn,bdl->bdln", delta, B, u)
    elif B.dim() == 3:
        delta_bu = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    else:
        B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
        delta_bu = torch.einsum("bdl,bdnl,bdl->bdln", delta, B, u)
    if is_variable_C and C.dim() == 4:
        C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])
    last_state = None
    for i in range(u.shape[2]):
        state = delta_a[:, :, i] * state + delta_bu[:, :, i]
        if not is_variable_C:
            y = torch.einsum("bdn,dn->bd", state, C)
        elif C.dim() == 3:
            y = torch.einsum("bdn,bn->bd", state, C[:, :, i])
        else:
            y = torch.einsum("bdn,bdn->bd", state, C[:, :, :, i])
        if i == u.shape[2] - 1:
            last_state = state
        if y.is_complex():
            y = y.real * 2
        ys.append(y)
    y = torch.stack(ys, dim=2)
    out = y if D is None else y + u * rearrange(D, "d -> d 1")
    if z is not None:
        out = out * F.silu(z)
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, last_state)


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    batch, channels, height, width = x.size()
    if channels % groups != 0:
        return x
    x = x.view(batch, groups, channels // groups, height, width)
    x = x.transpose(1, 2).contiguous()
    return x.view(batch, channels, height, width)


class SFMHRB(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.branch_1 = nn.Conv2d(channels, channels, kernel_size=1)
        self.branch_3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.branch_5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels)
        self.branch_d = nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, groups=channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 4, channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.pre(x)
        out = torch.cat(
            [self.branch_1(x), self.branch_3(x), self.branch_5(x), self.branch_d(x)],
            dim=1,
        )
        out = channel_shuffle(out, groups=4)
        return self.act(identity + self.fuse(out))


class ChannelAttention(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class SS2D(nn.Module):

    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int = cfg.D_CONV,
        expand: float = cfg.EXPAND,
        dt_rank: Union[int, str] = cfg.DT_RANK,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        dropout: float = 0.0,
        conv_bias: bool = True,
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.scan_fn = selective_scan_fn
        factory_kwargs = {"device": device, "dtype": dtype}

        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else int(dt_rank)

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )

        self.channel_attention = ChannelAttention(self.d_inner)
        self.spatial_attention = SpatialAttention()
        self.act = nn.SiLU()

        x_proj_layers = [
            nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
            for _ in range(4)
        ]
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in x_proj_layers], dim=0))

        dt_proj_layers = [
            self._init_dt_proj(
                self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs
            )
            for _ in range(4)
        ]
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in dt_proj_layers], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in dt_proj_layers], dim=0))

        self.A_logs = self._init_a_log(self.d_state, self.d_inner, copies=4, device=device)
        self.Ds = self._init_d(self.d_inner, copies=4, device=device)
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    @staticmethod
    def _init_dt_proj(
        dt_rank: int,
        d_inner: int,
        dt_scale: float,
        dt_init: str,
        dt_min: float,
        dt_max: float,
        dt_init_floor: float,
        **factory_kwargs,
    ) -> nn.Linear:
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank**-0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise ValueError(f"Unsupported dt_init={dt_init}")
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def _init_a_log(d_state: int, d_inner: int, copies: int = 4, device=None) -> nn.Parameter:
        a = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device), "n -> d n", d=d_inner).contiguous()
        a_log = repeat(torch.log(a), "d n -> r d n", r=copies).flatten(0, 1)
        param = nn.Parameter(a_log)
        param._no_weight_decay = True
        return param

    @staticmethod
    def _init_d(d_inner: int, copies: int = 4, device=None) -> nn.Parameter:
        d = repeat(torch.ones(d_inner, device=device), "n1 -> r n1", r=copies).flatten(0, 1)
        param = nn.Parameter(d)
        param._no_weight_decay = True
        return param

    def _scan_4dir(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        length = h * w
        scans = 4
        x_hwwh = torch.stack(
            [x.view(b, -1, length), torch.transpose(x, dim0=2, dim1=3).contiguous().view(b, -1, length)],
            dim=1,
        ).view(b, 2, -1, length)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(b, scans, -1, length), self.x_proj_weight)
        dts, bs, cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(b, scans, -1, length), self.dt_projs_weight)

        xs = xs.float().view(b, -1, length)
        dts = dts.contiguous().float().view(b, -1, length)
        bs = bs.float().view(b, scans, -1, length)
        cs = cs.float().view(b, scans, -1, length)
        ds = self.Ds.float().view(-1)
        a_s = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_bias = self.dt_projs_bias.float().view(-1)

        out_y = self.scan_fn(
            xs,
            dts,
            a_s,
            bs,
            cs,
            ds,
            z=None,
            delta_bias=dt_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(b, scans, -1, length)

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(b, 2, -1, length)
        wh_y = torch.transpose(out_y[:, 1].view(b, -1, w, h), dim0=2, dim1=3).contiguous().view(b, -1, length)
        invwh_y = torch.transpose(inv_y[:, 1].view(b, -1, w, h), dim0=2, dim1=3).contiguous().view(b, -1, length)

        y = out_y[:, 0] + inv_y[:, 0] + wh_y + invwh_y
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(b, h, w, -1)
        return self.out_norm(y).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xz = self.in_proj(x)
        x_branch, gate = xz.chunk(2, dim=-1)

        gate = gate.permute(0, 3, 1, 2)
        gate = self.channel_attention(gate) * gate
        gate = self.spatial_attention(gate) * gate
        gate = gate.permute(0, 2, 3, 1).contiguous()

        x_branch = x_branch.permute(0, 3, 1, 2).contiguous()
        x_branch = self.act(self.conv2d(x_branch))
        y = self._scan_4dir(x_branch) * F.silu(gate)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class VSSBlock(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        norm_layer: Callable[..., nn.Module] = partial(nn.LayerNorm, eps=1e-6),
        attn_drop_rate: float = 0.0,
        *,
        d_state: int,
    ):
        super().__init__()
        d_model = hidden_dim // 2
        self.down = nn.Linear(hidden_dim, d_model)
        self.up = nn.Linear(d_model, hidden_dim)
        self.norm = norm_layer(d_model)
        self.ss2d = SS2D(d_model=d_model, dropout=attn_drop_rate, d_state=d_state)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_down = self.down(x)
        x_down = x_down + self.ss2d(self.norm(x_down))
        return self.up(x_down) + x


class VSSStage(nn.Module):
    def __init__(self, channels: int, depth: int, d_state: int):
        super().__init__()
        self.blocks = nn.ModuleList([VSSBlock(channels, d_state=d_state) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.permute(0, 2, 3, 1).contiguous()
        for block in self.blocks:
            y = block(y)
        return y.permute(0, 3, 1, 2).contiguous()


class CMConvBlock(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.GELU(),
        )
        self.channel_attention = ChannelAttention(channels)
        self.spatial_attention = SpatialAttention()
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.body(x)
        y = y * self.channel_attention(y)
        y = y * self.spatial_attention(y)
        return x + self.proj(y)


class CSFBlock(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, reduction: int = 4):
        super().__init__()
        dim = max(8, out_channels // reduction)
        self.down = nn.Conv2d(in_channels, dim, kernel_size=1, stride=1)
        self.conv_3x3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)
        self.conv_5x5 = nn.Conv2d(dim, dim, kernel_size=5, stride=1, padding=2)
        self.conv_7x7 = nn.Conv2d(dim, dim, kernel_size=7, stride=1, padding=3)
        self.spatial_attention = SpatialAttention()
        self.channel_attention = ChannelAttention(dim)
        self.up = nn.Conv2d(dim, out_channels, kernel_size=1, stride=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        fused = self.down(torch.cat([x, skip], dim=1))
        fused_c = fused * self.channel_attention(fused)
        fused_s = self.conv_3x3(fused) + self.conv_5x5(fused) + self.conv_7x7(fused)
        fused_s = fused_s * self.spatial_attention(fused_s)
        return self.up(fused_s + fused_c)


class CSSMUNetBody(nn.Module):

    def __init__(self, channels: int = cfg.HIDDEN_CHANNELS, depths: Iterable[int] = cfg.DEPTHS, *, d_state: int):
        super().__init__()
        depths = tuple(depths)
        if len(depths) != 3:
            raise ValueError("depths must specify three stage depths.")

        self.entry = nn.Sequential(CMConvBlock(channels), CMConvBlock(channels))
        self.down1 = nn.Conv2d(channels, channels, 4, 2, 1)
        self.enc1 = nn.Sequential(
            CMConvBlock(channels),
            VSSStage(channels, depth=depths[0], d_state=d_state),
            CMConvBlock(channels),
        )
        self.down2 = nn.Conv2d(channels, channels, 4, 2, 1)
        self.enc2 = nn.Sequential(
            CMConvBlock(channels),
            VSSStage(channels, depth=depths[1], d_state=d_state),
            CMConvBlock(channels),
        )
        self.bottleneck = nn.Sequential(
            VSSStage(channels, depth=depths[2], d_state=d_state),
            CMConvBlock(channels),
        )

        self.up2 = nn.ConvTranspose2d(channels, channels, 4, 2, 1)
        self.csf2 = CSFBlock(channels * 2, channels)
        self.dec2 = nn.Sequential(CMConvBlock(channels), VSSStage(channels, depth=1, d_state=d_state))

        self.up1 = nn.ConvTranspose2d(channels, channels, 4, 2, 1)
        self.csf1 = CSFBlock(channels * 2, channels)
        self.dec1 = nn.Sequential(CMConvBlock(channels), CMConvBlock(channels))

        self.out_proj = nn.Conv2d(channels, channels, 3, 1, 1)
        self.res_scale = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def _match_size(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] == ref.shape[-2:]:
            return x
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e0 = self.entry(x)
        e1 = self.enc1(self.down1(e0))
        e2 = self.enc2(self.down2(e1))
        y = self.bottleneck(e2)

        y = self._match_size(self.up2(y), e1)
        y = self.dec2(self.csf2(y, e1))
        y = self._match_size(self.up1(y), e0)
        y = self.dec1(self.csf1(y, e0))
        return x + self.res_scale * self.out_proj(y)


class CSSMUNet(nn.Module):

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = cfg.HIDDEN_CHANNELS, *, d_state: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            SFMHRB(hidden_channels),
        )
        self.body = CSSMUNetBody(channels=hidden_channels, depths=cfg.DEPTHS, d_state=d_state)
        self.tail = nn.Sequential(
            SFMHRB(hidden_channels),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, stride=1, padding=1),
        )
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.body(self.stem(x))
        return self.skip(x) + self.res_scale * self.tail(hidden)
