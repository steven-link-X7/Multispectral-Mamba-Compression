import math
from typing import Dict, List, Tuple

import config as cfg
from compressai.entropy_models import GaussianConditional
from compressai.layers import GDN
from compressai.models.google import CompressionModel
from compressai.models.utils import conv, deconv, update_registered_buffers
import torch
import torch.nn as nn

from .css_munet import CSSMUNet
from .dual_evidence_predictor import DualEvidencePredictor

NATIVE_CONFIGS: Dict[int, Tuple[int, int, int, int]] = {}


def get_scale_table(min_val: float, max_val: float, levels: int):
    return torch.exp(torch.linspace(math.log(min_val), math.log(max_val), levels))


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int = cfg.HIDDEN_CHANNELS):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.act = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.act(self.conv1(x)))


class SharedAnalysisTransform(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            conv(in_channels, cfg.HIDDEN_CHANNELS, kernel_size=5, stride=2),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeatureReconstruction(nn.Module):
    def __init__(self, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            deconv(cfg.HIDDEN_CHANNELS, out_channels, kernel_size=5, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReferenceEncoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, cfg.HIDDEN_CHANNELS, 5, 1, 2)
        self.act = nn.PReLU()
        self.block1 = ResidualConvBlock(cfg.HIDDEN_CHANNELS)
        self.down1 = nn.Conv2d(cfg.HIDDEN_CHANNELS, cfg.HIDDEN_CHANNELS, 4, 2, 1)
        self.block2 = ResidualConvBlock(cfg.HIDDEN_CHANNELS)
        self.down2 = nn.Conv2d(cfg.HIDDEN_CHANNELS, cfg.HIDDEN_CHANNELS, 4, 2, 1)
        self.block3 = ResidualConvBlock(cfg.HIDDEN_CHANNELS)
        self.down3 = nn.Conv2d(cfg.HIDDEN_CHANNELS, cfg.HIDDEN_CHANNELS, 4, 2, 1)
        self.block4 = ResidualConvBlock(cfg.HIDDEN_CHANNELS)
        self.conv2 = nn.Conv2d(cfg.HIDDEN_CHANNELS, out_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.conv1(x))
        x = self.down1(self.block1(x))
        x = self.down2(self.block2(x))
        x = self.down3(self.block3(x))
        return self.conv2(self.block4(x))


class ReferenceDecoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, cfg.HIDDEN_CHANNELS, 3, 1, 1)
        self.block1 = ResidualConvBlock(cfg.HIDDEN_CHANNELS)
        self.conv2 = nn.Conv2d(cfg.HIDDEN_CHANNELS, cfg.HIDDEN_CHANNELS, 3, 1, 1)
        self.conv3 = nn.Conv2d(cfg.HIDDEN_CHANNELS // 4, cfg.HIDDEN_CHANNELS, 3, 1, 1)
        self.block2 = ResidualConvBlock(cfg.HIDDEN_CHANNELS)
        self.conv4 = nn.Conv2d(cfg.HIDDEN_CHANNELS, cfg.HIDDEN_CHANNELS, 3, 1, 1)
        self.conv5 = nn.Conv2d(cfg.HIDDEN_CHANNELS // 4, cfg.HIDDEN_CHANNELS, 3, 1, 1)
        self.block3 = ResidualConvBlock(cfg.HIDDEN_CHANNELS)
        self.conv6 = nn.Conv2d(cfg.HIDDEN_CHANNELS, cfg.HIDDEN_CHANNELS, 3, 1, 1)
        self.conv7 = nn.Conv2d(cfg.HIDDEN_CHANNELS // 4, out_channels, 5, 1, 2)
        self.up1 = nn.PixelShuffle(2)
        self.up2 = nn.PixelShuffle(2)
        self.up3 = nn.PixelShuffle(2)
        self.act1 = nn.PReLU()
        self.act2 = nn.PReLU()
        self.act3 = nn.PReLU()
        self.act4 = nn.PReLU()
        self.act5 = nn.PReLU()
        self.act6 = nn.PReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(self.act1(self.conv1(x)))
        x = self.act2(self.up1(self.conv2(x)))
        x = self.block2(self.act3(self.conv3(x)))
        x = self.act4(self.up2(self.conv4(x)))
        x = self.block3(self.act5(self.conv5(x)))
        x = self.act6(self.up3(self.conv6(x)))
        return self.conv7(x)


class AuxiliaryEncoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            conv(in_channels, cfg.HIDDEN_CHANNELS),
            GDN(cfg.HIDDEN_CHANNELS),
            conv(cfg.HIDDEN_CHANNELS, cfg.HIDDEN_CHANNELS),
            GDN(cfg.HIDDEN_CHANNELS),
            conv(cfg.HIDDEN_CHANNELS, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AuxiliaryDecoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            deconv(in_channels, cfg.HIDDEN_CHANNELS),
            deconv(cfg.HIDDEN_CHANNELS, cfg.HIDDEN_CHANNELS),
            GDN(cfg.HIDDEN_CHANNELS, inverse=True),
            deconv(cfg.HIDDEN_CHANNELS, out_channels),
            GDN(out_channels, inverse=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualEncoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            conv(in_channels, cfg.HIDDEN_CHANNELS),
            GDN(cfg.HIDDEN_CHANNELS),
            conv(cfg.HIDDEN_CHANNELS, out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualDecoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            deconv(in_channels, cfg.HIDDEN_CHANNELS),
            deconv(cfg.HIDDEN_CHANNELS, out_channels),
            GDN(out_channels, inverse=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RERLRRefiner(nn.Module):

    def __init__(self, image_channels: int, latent_channels: int):
        super().__init__()
        self.mapper = nn.Sequential(
            nn.Conv2d(image_channels, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GELU(),
            nn.Conv2d(32, 48, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GELU(),
            nn.Conv2d(48, latent_channels, kernel_size=5, stride=2, padding=2),
        )
        nn.init.normal_(self.mapper[-1].weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.mapper[-1].bias)
        self.scale_param = nn.Parameter(torch.tensor(0.1))

    def forward(self, recon_error: torch.Tensor) -> torch.Tensor:
        eta = 0.5 * torch.tanh(self.scale_param)
        return eta * self.mapper(recon_error)


class PostProcessing(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, cfg.HIDDEN_CHANNELS, 3, 1, 1),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            ResidualConvBlock(cfg.HIDDEN_CHANNELS),
            nn.Conv2d(cfg.HIDDEN_CHANNELS, channels, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ScaleHyperprior(CompressionModel):
    def __init__(self, latent_channels: int, hyper_channels: int):
        super().__init__(entropy_bottleneck_channels=hyper_channels)
        self.hyper_encoder = nn.Sequential(
            conv(latent_channels, hyper_channels, stride=1, kernel_size=3),
            nn.ReLU(inplace=True),
            conv(hyper_channels, hyper_channels),
            nn.ReLU(inplace=True),
            conv(hyper_channels, hyper_channels),
        )
        self.hyper_decoder = nn.Sequential(
            deconv(hyper_channels, hyper_channels),
            nn.ReLU(inplace=True),
            deconv(hyper_channels, hyper_channels),
            nn.ReLU(inplace=True),
            conv(hyper_channels, latent_channels, stride=1, kernel_size=3),
            nn.ReLU(inplace=True),
        )
        self.gaussian_conditional = GaussianConditional(None)

    def forward(self, y: torch.Tensor):
        z = self.hyper_encoder(torch.abs(y))
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        scales = self.hyper_decoder(z_hat)
        y_hat, y_likelihoods = self.gaussian_conditional(y, scales)
        return y_hat, {"y": y_likelihoods, "z": z_likelihoods}

    def compress(self, y: torch.Tensor):
        z = self.hyper_encoder(torch.abs(y))
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.size()[-2:])
        scales = self.hyper_decoder(z_hat)
        indexes = self.gaussian_conditional.build_indexes(scales)
        y_strings = self.gaussian_conditional.compress(y, indexes)
        y_hat = self.gaussian_conditional.decompress(strings=y_strings, indexes=indexes)
        return y_hat, {"strings": [y_strings, z_strings], "shape": z.size()[-2:]}

    def decompress(self, strings, shape):
        z_hat = self.entropy_bottleneck.decompress(strings[1], shape)
        scales = self.hyper_decoder(z_hat)
        indexes = self.gaussian_conditional.build_indexes(scales)
        return self.gaussian_conditional.decompress(strings=strings[0], indexes=indexes)


class MultispectralPredictiveCodec(nn.Module):

    def __init__(
        self,
        num_channels: int = cfg.BANDS,
        reference_indices: Tuple[int, int, int] = cfg.REFERENCE_INDICES,
        hyper_channels: int = None,
        ref_latent_channels: int = None,
        feat_latent_channels: int = None,
        res_latent_channels: int = None,
        *,
        d_state: int,
        heads: int,
    ):
        super().__init__()
        if len(reference_indices) != 3:
            raise ValueError("Exactly three reference bands are required.")
        if min(reference_indices) < 0 or max(reference_indices) >= num_channels:
            raise ValueError("Reference band indices are out of range.")

        n = hyper_channels or NATIVE_CONFIGS[num_channels][0]
        c_i = ref_latent_channels or NATIVE_CONFIGS[num_channels][1]
        c_f = feat_latent_channels or NATIVE_CONFIGS[num_channels][2]
        c_r = res_latent_channels or NATIVE_CONFIGS[num_channels][3]

        self.num_channels = num_channels
        self.reference_indices = tuple(reference_indices)

        self.ref_encoder = ReferenceEncoder(3, c_i)
        self.ref_decoder = ReferenceDecoder(c_i, 3)
        self.ref_hyper = ScaleHyperprior(c_i, n)

        self.css_munet = CSSMUNet(num_channels, num_channels, hidden_channels=cfg.HIDDEN_CHANNELS, d_state=d_state)
        self.feat_encoder = AuxiliaryEncoder(num_channels, c_f)
        self.feat_decoder = AuxiliaryDecoder(c_f, num_channels)
        self.feat_hyper = ScaleHyperprior(c_f, n)

        self.predictor = DualEvidencePredictor(num_bands=num_channels, ref_bands=3, channels=cfg.HIDDEN_CHANNELS, heads=heads)

        self.shared_analysis = SharedAnalysisTransform(num_channels)
        self.res_encoder = ResidualEncoder(cfg.HIDDEN_CHANNELS, c_r)
        self.res_decoder = ResidualDecoder(c_r, cfg.HIDDEN_CHANNELS)
        self.res_hyper = ScaleHyperprior(c_r, n)
        self.re_rlr = RERLRRefiner(image_channels=num_channels, latent_channels=c_r)

        self.reconstruct = FeatureReconstruction(num_channels)
        self.post_processing = PostProcessing(num_channels)

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        if x.size(1) != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} bands, got {x.size(1)}.")

        x_ref = x[:, self.reference_indices, :, :]
        y_ref_hat, ref_likelihoods = self.ref_hyper(self.ref_encoder(x_ref))
        x_ref_hat = self.ref_decoder(y_ref_hat)

        feat = self.css_munet(x)
        y_feat_hat, feat_likelihoods = self.feat_hyper(self.feat_encoder(feat))
        feat_hat = self.feat_decoder(y_feat_hat)

        x_pre = self.predictor(feat_hat, x_ref_hat)

        z_x = self.shared_analysis(x)
        z_p = self.shared_analysis(x_pre)
        y_r0 = self.res_encoder(z_x - z_p)
        x_trial = self.post_processing(self.reconstruct(z_p + self.res_decoder(y_r0)))
        delta_y_r = self.re_rlr(x - x_trial)
        y_r = y_r0 + delta_y_r

        y_r_hat, res_likelihoods = self.res_hyper(y_r)
        r_f_hat = self.res_decoder(y_r_hat)
        x_hat = self.post_processing(self.reconstruct(z_p + r_f_hat))

        return {
            "x_hat": x_hat,
            "x_pre": x_pre,
            "x_trial": x_trial,
            "delta_y_r": delta_y_r,
            "likelihoods": {
                "ref": ref_likelihoods,
                "feat": feat_likelihoods,
                "res": res_likelihoods,
            },
        }

    def compress(self, x: torch.Tensor):
        if x.size(1) != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} bands, got {x.size(1)}.")

        x_ref = x[:, self.reference_indices, :, :]
        y_ref_hat, out_ref = self.ref_hyper.compress(self.ref_encoder(x_ref))
        x_ref_hat = self.ref_decoder(y_ref_hat)

        feat = self.css_munet(x)
        y_feat_hat, out_feat = self.feat_hyper.compress(self.feat_encoder(feat))
        feat_hat = self.feat_decoder(y_feat_hat)

        x_pre = self.predictor(feat_hat, x_ref_hat)
        z_x = self.shared_analysis(x)
        z_p = self.shared_analysis(x_pre)
        y_r0 = self.res_encoder(z_x - z_p)
        x_trial = self.post_processing(self.reconstruct(z_p + self.res_decoder(y_r0)))
        y_r = y_r0 + self.re_rlr(x - x_trial)

        y_r_hat, out_res = self.res_hyper.compress(y_r)
        r_f_hat = self.res_decoder(y_r_hat)
        x_hat = self.post_processing(self.reconstruct(z_p + r_f_hat))

        return x_hat, {
            "strings": {"ref": out_ref["strings"], "feat": out_feat["strings"], "res": out_res["strings"]},
            "shape": {"ref": out_ref["shape"], "feat": out_feat["shape"], "res": out_res["shape"]},
        }

    def decompress(self, strings, shape) -> torch.Tensor:
        x_ref_hat = self.ref_decoder(self.ref_hyper.decompress(strings["ref"], shape["ref"]))
        feat_hat = self.feat_decoder(self.feat_hyper.decompress(strings["feat"], shape["feat"]))
        x_pre = self.predictor(feat_hat, x_ref_hat)
        r_f_hat = self.res_decoder(self.res_hyper.decompress(strings["res"], shape["res"]))
        return self.post_processing(self.reconstruct(self.shared_analysis(x_pre) + r_f_hat))

    def aux_loss(self) -> List[torch.Tensor]:
        return [m.aux_loss() for m in self.modules() if isinstance(m, CompressionModel)]

    def update(self, scale_table, force: bool = False) -> bool:
        updated = False
        for stream in (self.ref_hyper, self.feat_hyper, self.res_hyper):
            updated |= stream.gaussian_conditional.update_scale_table(scale_table, force=force)
            updated |= stream.entropy_bottleneck.update(force=force)
        return updated

    def load_state_dict(self, state_dict, strict: bool = True):
        for prefix, stream in (
            ("ref_hyper", self.ref_hyper),
            ("feat_hyper", self.feat_hyper),
            ("res_hyper", self.res_hyper),
        ):
            update_registered_buffers(
                stream.gaussian_conditional,
                f"{prefix}.gaussian_conditional",
                ["_quantized_cdf", "_offset", "_cdf_length", "scale_table"],
                state_dict,
            )
            update_registered_buffers(
                stream.entropy_bottleneck,
                f"{prefix}.entropy_bottleneck",
                ["_quantized_cdf", "_offset", "_cdf_length"],
                state_dict,
            )
        return super().load_state_dict(state_dict, strict=strict)


class RateDistortionLoss(nn.Module):

    def __init__(self, lmbda: float, beta_ratio: float = cfg.BETA_RATIO):
        super().__init__()
        self.mse = nn.MSELoss()
        self.lmbda = lmbda
        self.beta = beta_ratio * lmbda

    def forward(self, output: Dict[str, object], target: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch, _, height, width = target.size()
        num_pixels = batch * height * width
        rate = sum(
            torch.log(lik).sum() / (-math.log(2.0) * num_pixels)
            for stream in output["likelihoods"].values()
            for lik in stream.values()
        )
        mse_rec = self.mse(output["x_hat"], target)
        mse_pre = self.mse(output["x_pre"], target)
        scale = float((2**16 - 1) ** 2)
        rd_loss = rate + self.lmbda * scale * mse_rec
        pre_loss = self.beta * scale * mse_pre
        return {
            "loss": rd_loss + pre_loss,
            "rd_loss": rd_loss,
            "pre_loss": pre_loss,
            "bpp_loss": rate,
            "mse_loss": mse_rec,
            "pre_mse_loss": mse_pre,
        }
