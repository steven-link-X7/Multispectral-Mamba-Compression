import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev
import struct

import config as cfg
import numpy as np
from pytorch_msssim import ms_ssim
import torch

from models import MultispectralPredictiveCodec
from models.codec import get_scale_table

STREAMS = ("ref", "feat", "res")
MAGIC = b"MMSC01\0\0"


def write_bitstream(path: Path, packet: dict, metadata: dict) -> dict:
    sizes = {k: [len(g[0]) for g in packet["strings"][k]] for k in STREAMS}
    header = json.dumps(
        dict(metadata, latent_shapes=packet["shape"], stream_sizes=sizes),
        separators=(",", ":"),
    ).encode("utf-8")
    with path.open("wb") as f:
        f.write(MAGIC + struct.pack(">I", len(header)) + header)
        for k in STREAMS:
            for group in packet["strings"][k]:
                f.write(group[0])
    return {k: sum(sizes[k]) for k in STREAMS}


def read_bitstream(path: Path):
    with path.open("rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"Invalid bitstream header: {path.name}")
        header_len = struct.unpack(">I", f.read(4))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        strings = {k: [[f.read(n)] for n in header["stream_sizes"][k]] for k in STREAMS}
        if f.read(1):
            raise ValueError(f"Trailing bytes in bitstream: {path.name}")
    return strings, header


def compute_metrics(raw_dn: np.ndarray, recon_dn: np.ndarray, dynamic_range: float) -> dict:
    mse_dn = float(np.mean(np.square(raw_dn - recon_dn)))
    rmse_dn = math.sqrt(max(mse_dn, 0.0))
    psnr_16bit = 10.0 * math.log10((65535.0**2) / max(mse_dn, 1e-12))
    psnr_range = 20.0 * math.log10(dynamic_range / max(rmse_dn, 1e-12))

    num = np.sum(raw_dn * recon_dn, axis=2)
    denom = np.maximum(np.sqrt(np.sum(raw_dn**2, axis=2) * np.sum(recon_dn**2, axis=2)), 1e-12)
    msa_rad = float(np.mean(np.arccos(np.clip(num / denom, -1.0, 1.0))))

    t_raw = torch.from_numpy(raw_dn).permute(2, 0, 1).unsqueeze(0)
    t_rec = torch.from_numpy(recon_dn).permute(2, 0, 1).unsqueeze(0)
    sim = float(ms_ssim(t_raw, t_rec, data_range=65535.0, size_average=True))
    ms_ssim_db = -10.0 * math.log10(max(1.0 - sim, 1e-12))

    return {
        "psnr_65535_db": psnr_16bit,
        "rmse_dn": rmse_dn,
        "psnr_range_db": psnr_range,
        "ms_ssim": sim,
        "ms_ssim_db": ms_ssim_db,
        "msa_rad": msa_rad,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate the multispectral predictive codec.")
    parser.add_argument("--bands", type=int, choices=tuple(cfg.CAPACITIES), default=cfg.BANDS)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=cfg.TEST_SIZE)
    parser.add_argument("--protocol", choices=("codec", "forward"), default="codec")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    files = sorted(p for p in args.test_dir.iterdir() if p.is_file())
    if not files:
        raise RuntimeError(f"No test files found in {args.test_dir}")
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    model = MultispectralPredictiveCodec(**cfg.model_kwargs(args.bands)).eval()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.requires_grad_(False)
    if args.protocol == "codec":
        scale_table = get_scale_table(cfg.SCALES_MIN, cfg.SCALES_MAX, cfg.SCALES_LEVELS)
        model.update(scale_table=scale_table, force=True)
    model.to(device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    expected = args.image_size * args.image_size * args.bands

    with torch.inference_mode():
        for path in files:
            data = np.fromfile(path, dtype=">u2")
            if data.size != expected:
                raise ValueError(f"{path.name}: expected {expected} uint16 values, got {data.size}")
            raw_dn = data.reshape(args.image_size, args.image_size, args.bands).astype(np.float32)
            vmin, vmax = float(raw_dn.min()), float(raw_dn.max())
            span = vmax - vmin
            if span <= 0:
                raise ValueError(f"Constant test image: {path.name}")
            norm = np.ascontiguousarray((raw_dn - vmin) / span, dtype=np.float32)
            x = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).to(device)

            fwd = model(x)
            est_bits = sum(
                torch.log(p).sum() / (-math.log(2.0))
                for stream in fwd["likelihoods"].values()
                for p in stream.values()
            )
            row = {
                "image": path.name,
                "likelihood_bpp": float(est_bits) / x.numel(),
                "payload_bpp": None,
                "file_bpp": None,
                "r_ref": None,
                "r_feat": None,
                "r_res": None,
            }

            if args.protocol == "codec":
                x_enc, packet = model.compress(x)
                bitstream_path = args.output_dir / f"{path.stem}.bin"
                counts = write_bitstream(
                    bitstream_path,
                    packet,
                    {"bands": args.bands, "height": args.image_size, "width": args.image_size, "min_dn": vmin, "range_dn": span},
                )
                strings, header = read_bitstream(bitstream_path)
                decode_min = float(header["min_dn"])
                decode_range = float(header["range_dn"])
                x_rec = model.decompress(strings, header["latent_shapes"])
                max_diff = float((x_enc - x_rec).abs().max())
                if max_diff > 1e-6:
                    raise RuntimeError(f"Encoder/decoder mismatch on {path.name}: {max_diff}")
                rates = [counts[k] * 8.0 / x.numel() for k in STREAMS]
                row.update(
                    payload_bpp=sum(rates),
                    file_bpp=bitstream_path.stat().st_size * 8.0 / x.numel(),
                    r_ref=rates[0],
                    r_feat=rates[1],
                    r_res=rates[2],
                )
            else:
                x_rec = fwd["x_hat"]
                decode_min = vmin
                decode_range = span

            recon_dn = (
                x_rec[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
                * decode_range + decode_min
            ).astype(np.float32)
            row.update(compute_metrics(raw_dn, recon_dn, span))
            rows.append(row)
            print(json.dumps(row), flush=True)

    with (args.output_dir / "per_image_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    numeric_keys = [k for k, v in rows[0].items() if isinstance(v, (int, float))]
    summary = {
        "bands": args.bands,
        "protocol": args.protocol,
        "num_images": len(rows),
        "metrics": {
            k: {
                "mean": mean(r[k] for r in rows),
                "std": stdev(r[k] for r in rows) if len(rows) > 1 else 0.0,
            }
            for k in numeric_keys
        },
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
