import config as cfg
from einops import rearrange
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class StemResidualBlock(nn.Module):
    def __init__(self, channels: int = cfg.HIDDEN_CHANNELS):
        super().__init__()
        self.body = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ChannelRecalibration(nn.Module):

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.avg_pool(x).squeeze(-1).transpose(1, 2)
        weight = torch.sigmoid(self.conv(weight)).transpose(1, 2).unsqueeze(-1)
        return x * weight


class SimilarityGuidedSpatialPath(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        self.branch_3 = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.branch_5 = nn.Sequential(
            nn.Conv2d(channels, channels, 5, 1, 2, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.branch_9 = nn.Sequential(
            nn.Conv2d(channels, channels, 9, 1, 4, groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
        )
        self.router = nn.Sequential(
            nn.Conv2d(2, 16, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, 1),
        )
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_map = x.mean(dim=1, keepdim=True)
        diff_h = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean(dim=1, keepdim=True)
        diff_v = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean(dim=1, keepdim=True)
        sim_h = F.pad(torch.exp(-diff_h), (1, 0, 0, 0), mode="replicate")
        sim_v = F.pad(torch.exp(-diff_v), (0, 0, 1, 0), mode="replicate")
        sim_map = 0.5 * (sim_h + sim_v)
        weights = torch.softmax(self.router(torch.cat([mean_map, sim_map], dim=1)), dim=1)

        out = (
            weights[:, 0:1] * self.branch_3(x)
            + weights[:, 1:2] * self.branch_5(x)
            + weights[:, 2:3] * self.branch_9(x)
        )
        return x + self.proj(out)


class SGSSIBlock(nn.Module):

    def __init__(self, channels: int = cfg.HIDDEN_CHANNELS):
        super().__init__()
        self.spatial = nn.Sequential(
            SimilarityGuidedSpatialPath(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
        )
        self.spectral = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 1),
        )
        self.merge = nn.Conv2d(channels * 2, channels, 1)
        self.recalibrate = ChannelRecalibration(channels)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        merged = self.merge(torch.cat([self.spatial(x), self.spectral(x)], dim=1))
        return self.act(x + self.recalibrate(merged))


class SpectralMultiHeadAttention(nn.Module):

    def __init__(self, dim: int, dim_head: int = cfg.DIM_HEAD, *, heads: int):
        super().__init__()
        inner_dim = dim_head * heads
        self.num_heads = heads
        self.dim_head = dim_head
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(inner_dim, dim, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
        )

    def forward(self, x_in: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x_in.shape
        x = x_in.reshape(b, h * w, c)
        q, k, v = self.to_q(x), self.to_k(x), self.to_v(x)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=self.num_heads), (q, k, v))
        q = F.normalize(q.transpose(-2, -1), dim=-1, p=2)
        k = F.normalize(k.transpose(-2, -1), dim=-1, p=2)
        v = v.transpose(-2, -1)
        attn = ((k @ q.transpose(-2, -1)) * self.rescale).softmax(dim=-1)
        out = (attn @ v).permute(0, 3, 1, 2).reshape(b, h * w, self.num_heads * self.dim_head)
        out_c = self.proj(out).view(b, h, w, c)
        out_p = self.pos_emb(x_in.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return out_c + out_p


class FeedForwardNetwork(nn.Module):
    def __init__(self, dim: int, expansion: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * expansion, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim * expansion, dim * expansion, 3, 1, 1, bias=False, groups=dim * expansion),
            nn.GELU(),
            nn.Conv2d(dim * expansion, dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class PreNormWrapper(nn.Module):
    def __init__(self, dim: int, fn: nn.Module):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fn(self.norm(x))


class MultiHeadAttentionStage(nn.Module):
    def __init__(self, dim: int, num_blocks: int = 1, dim_head: int = cfg.DIM_HEAD, *, heads: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        SpectralMultiHeadAttention(dim=dim, dim_head=dim_head, heads=heads),
                        PreNormWrapper(dim, FeedForwardNetwork(dim=dim, expansion=4)),
                    ]
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        for attn, ffn in self.blocks:
            x = attn(x) + x
            x = ffn(x) + x
        return x.permute(0, 3, 1, 2)


class ConvRefinementBlock(nn.Module):

    def __init__(self, channels: int = cfg.HIDDEN_CHANNELS):
        super().__init__()
        half = channels // 2
        self.norm = LayerNorm2d(channels)
        self.proj_in = nn.Conv2d(channels, channels * 2, 1)
        self.branch_a = nn.Sequential(
            nn.Conv2d(half, half, 7, 1, 3, groups=half),
            nn.Conv2d(half, half, 9, 1, 16, dilation=4, groups=half),
            nn.Conv2d(half, half, 1),
        )
        self.branch_b = nn.Sequential(
            nn.Conv2d(half, half, 5, 1, 2, groups=half),
            nn.Conv2d(half, half, 7, 1, 9, dilation=3, groups=half),
            nn.Conv2d(half, half, 1),
        )
        self.gate_a = nn.Conv2d(half, half, 7, 1, 3, groups=half)
        self.gate_b = nn.Conv2d(half, half, 5, 1, 2, groups=half)
        self.proj_out = nn.Conv2d(channels, channels, 1)
        self.scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn, value = torch.chunk(self.proj_in(self.norm(x)), 2, dim=1)
        part_a, part_b = torch.chunk(attn, 2, dim=1)
        modulated = torch.cat(
            [self.branch_a(part_a) * self.gate_a(part_a), self.branch_b(part_b) * self.gate_b(part_b)],
            dim=1,
        )
        return x + self.scale * self.proj_out(value * modulated)


class EvidenceStem(nn.Module):
    def __init__(self, in_channels: int, channels: int = cfg.HIDDEN_CHANNELS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, 1, 1),
            nn.ReLU(),
            StemResidualBlock(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiScaleInnovationBody(nn.Module):

    def __init__(self, channels: int = cfg.HIDDEN_CHANNELS, *, heads: int):
        super().__init__()
        self.enc1 = nn.Sequential(SGSSIBlock(channels), MultiHeadAttentionStage(channels, heads=heads), ConvRefinementBlock(channels))
        self.down1 = nn.Conv2d(channels, channels, 4, 2, 1)
        self.enc2 = nn.Sequential(SGSSIBlock(channels), MultiHeadAttentionStage(channels, heads=heads), ConvRefinementBlock(channels))
        self.down2 = nn.Conv2d(channels, channels, 4, 2, 1)
        self.bottleneck = nn.Sequential(
            SGSSIBlock(channels),
            MultiHeadAttentionStage(channels, num_blocks=2, heads=heads),
            ConvRefinementBlock(channels),
        )
        self.up1 = nn.ConvTranspose2d(channels, channels, 4, 2, 1)
        self.skip1 = nn.Conv2d(channels * 2, channels, 1)
        self.dec1 = nn.Sequential(SGSSIBlock(channels), MultiHeadAttentionStage(channels, heads=heads))
        self.up2 = nn.ConvTranspose2d(channels, channels, 4, 2, 1)
        self.skip2 = nn.Conv2d(channels * 2, channels, 1)
        self.dec2 = nn.Sequential(SGSSIBlock(channels), MultiHeadAttentionStage(channels, heads=heads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.enc1(x)
        x2 = self.enc2(self.down1(x1))
        x3 = self.bottleneck(self.down2(x2))
        y = self.dec1(self.skip1(torch.cat([self.up1(x3), x2], dim=1)))
        y = self.dec2(self.skip2(torch.cat([self.up2(y), x1], dim=1)))
        return y


class DualEvidencePredictor(nn.Module):

    def __init__(self, num_bands: int, ref_bands: int = 3, channels: int = cfg.HIDDEN_CHANNELS, *, heads: int):
        super().__init__()
        self.num_bands = num_bands
        self.ref_bands = ref_bands

        self.feat_stem = EvidenceStem(num_bands, channels)
        self.ref_stem = EvidenceStem(ref_bands, channels)
        self.context_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.ReLU(),
            SGSSIBlock(channels),
        )
        self.innovation_body = MultiScaleInnovationBody(channels, heads=heads)
        self.ref_base = nn.Conv2d(ref_bands, num_bands, 1)
        self.feat_base = nn.Conv2d(num_bands, num_bands, 1)
        self.base_gate = nn.Sequential(nn.Conv2d(num_bands + ref_bands, num_bands, 1), nn.Sigmoid())
        self.innovation_head = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(channels, num_bands, 3, 1, 1),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, feat_hat: torch.Tensor, ref_hat: torch.Tensor) -> torch.Tensor:
        joint_input = torch.cat([feat_hat, ref_hat], dim=1)
        context = self.context_fusion(torch.cat([self.feat_stem(feat_hat), self.ref_stem(ref_hat)], dim=1))
        decoded_context = self.innovation_body(context)

        gate = self.base_gate(joint_input)
        base_pred = gate * self.ref_base(ref_hat) + (1.0 - gate) * self.feat_base(feat_hat)
        return torch.sigmoid(base_pred + self.alpha * self.innovation_head(decoded_context))
