import argparse
import csv
import json
from pathlib import Path
import random
import time

import config as cfg
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

from models import MultispectralPredictiveCodec, RateDistortionLoss


class RawMultispectralDataset(Dataset):

    def __init__(self, directory: Path, bands: int, size: int):
        self.files = sorted(p for p in directory.iterdir() if p.is_file())
        if not self.files:
            raise RuntimeError(f"No sample files found in {directory}")
        self.bands = bands
        self.size = size
        self.samples = []

        expected = size * size * bands
        for path in self.files:
            raw = np.fromfile(path, dtype=">u2")
            if raw.size != expected:
                raise ValueError(f"{path.name}: expected {expected} uint16 values, got {raw.size}")
            cube = raw.reshape(size, size, bands).astype(np.float32)
            vmin = float(cube.min())
            vspan = float(cube.max()) - vmin
            norm = np.zeros_like(cube, dtype=np.float32) if vspan <= 0 else (cube - vmin) / vspan
            self.samples.append(np.ascontiguousarray(norm, dtype=np.float32))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.samples[idx]).permute(2, 0, 1)


def configure_optimizers(model: torch.nn.Module, lr: float, aux_lr: float):
    main_params = []
    aux_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".quantiles"):
            aux_params.append(param)
        else:
            main_params.append(param)
    optimizer = optim.Adam(main_params, lr=lr)
    aux_optimizer = optim.Adam(aux_params, lr=aux_lr)
    return optimizer, aux_optimizer


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    criterion: RateDistortionLoss,
    device: torch.device,
    metric_keys,
):
    model.eval()
    sums = {k: 0.0 for k in metric_keys}
    num_samples = 0

    for batch_x in val_loader:
        batch_x = batch_x.to(device, non_blocking=True)
        out = model(batch_x)
        losses = criterion(out, batch_x)
        if not all(torch.isfinite(v).all().item() for v in losses.values()):
            raise FloatingPointError("Non-finite validation loss encountered.")
        bs = batch_x.size(0)
        num_samples += bs
        for k in metric_keys:
            sums[k] += float(losses[k].detach()) * bs

    return {k: sums[k] / max(num_samples, 1) for k in metric_keys}


def main():
    parser = argparse.ArgumentParser(description="Train the multispectral predictive codec.")
    parser.add_argument("--bands", type=int, choices=tuple(cfg.CAPACITIES), default=cfg.BANDS)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lambda-rd", type=float, default=cfg.LAMBDA_RD)
    parser.add_argument("--beta-ratio", type=float, default=cfg.BETA_RATIO)
    parser.add_argument("--train-size", type=int, default=cfg.TRAIN_SIZE)
    parser.add_argument("--val-size", type=int, default=cfg.VAL_SIZE)
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE)
    parser.add_argument("--max-epochs", type=int, default=cfg.MAX_EPOCHS)
    parser.add_argument("--lr", type=float, default=cfg.LR)
    parser.add_argument("--aux-lr", type=float, default=cfg.AUX_LR)
    parser.add_argument("--lr-patience", type=int, default=cfg.LR_PATIENCE)
    parser.add_argument("--lr-factor", type=float, default=cfg.LR_FACTOR)
    parser.add_argument("--stop-lr", type=float, default=cfg.STOP_LR)
    parser.add_argument("--clip-norm", type=float, default=cfg.CLIP_NORM)
    parser.add_argument("--num-workers", type=int, default=cfg.NUM_WORKERS)
    parser.add_argument("--seed", type=int, default=cfg.SEED)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "config.json").write_text(
        json.dumps(vars(args), indent=2, default=str), encoding="utf-8"
    )

    train_set = RawMultispectralDataset(args.train_dir, bands=args.bands, size=args.train_size)
    val_set = RawMultispectralDataset(args.val_dir, bands=args.bands, size=args.val_size)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = MultispectralPredictiveCodec(**cfg.model_kwargs(args.bands)).to(device)
    optimizer, aux_optimizer = configure_optimizers(model, lr=args.lr, aux_lr=args.aux_lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=args.stop_lr,
    )
    criterion = RateDistortionLoss(lmbda=args.lambda_rd, beta_ratio=args.beta_ratio)

    last_path = args.output_dir / f"codec_{args.bands}band_lambda{args.lambda_rd}_last.pth.tar"
    best_path = args.output_dir / f"codec_{args.bands}band_lambda{args.lambda_rd}_best_rd.pth.tar"
    log_path = args.output_dir / "train_log.csv"
    start_epoch = 0
    best_val_rd = float("inf")

    if args.resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        aux_optimizer.load_state_dict(ckpt["aux_optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_rd = float(ckpt.get("best_val_rd", best_val_rd))

    metric_keys = ("loss", "rd_loss", "pre_loss", "bpp_loss", "mse_loss")
    terminated_by_lr = False

    for epoch in range(start_epoch, args.max_epochs):
        t0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])
        if current_lr <= args.stop_lr + 1e-12:
            terminated_by_lr = True
            break

        model.train()
        sums = {k: 0.0 for k in metric_keys}
        num_samples = 0

        for batch_x in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            aux_optimizer.zero_grad(set_to_none=True)

            out = model(batch_x)
            losses = criterion(out, batch_x)
            if not all(torch.isfinite(v).all().item() for v in losses.values()):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}")

            losses["loss"].backward()
            if args.clip_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
                if not torch.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite gradient norm at epoch {epoch + 1}")
            optimizer.step()

            aux_loss = sum(model.aux_loss())
            if not torch.isfinite(aux_loss):
                raise FloatingPointError(f"Non-finite auxiliary loss at epoch {epoch + 1}")
            aux_loss.backward()
            aux_optimizer.step()

            bs = batch_x.size(0)
            num_samples += bs
            for k in metric_keys:
                sums[k] += float(losses[k].detach()) * bs

        train_metrics = {k: sums[k] / max(num_samples, 1) for k in metric_keys}
        val_metrics = evaluate_validation(model, val_loader, criterion, device, metric_keys)

        scheduler.step(val_metrics["loss"])
        next_lr = float(optimizer.param_groups[0]["lr"])
        elapsed = time.perf_counter() - t0

        train_bpp = train_metrics["bpp_loss"] / args.bands
        val_bpp = val_metrics["bpp_loss"] / args.bands

        is_best = val_metrics["rd_loss"] < best_val_rd
        if is_best:
            best_val_rd = val_metrics["rd_loss"]

        state = {
            "epoch": epoch,
            "bands": args.bands,
            "lambda_rd": args.lambda_rd,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "aux_optimizer": aux_optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val_rd": best_val_rd,
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
        }
        torch.save(state, last_path)
        if is_best:
            torch.save(state, best_path)

        row = {
            "epoch": epoch + 1,
            "lr": current_lr,
            "next_lr": next_lr,
            "train_loss": train_metrics["loss"],
            "train_rd_loss": train_metrics["rd_loss"],
            "train_bpp_per_band": train_bpp,
            "val_loss": val_metrics["loss"],
            "val_rd_loss": val_metrics["rd_loss"],
            "val_bpp_per_band": val_bpp,
            "val_mse_loss": val_metrics["mse_loss"],
            "elapsed_sec": round(elapsed, 2),
        }
        write_header = not log_path.exists()
        with log_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

        print(
            f"Epoch {epoch + 1:04d} | lr={current_lr:.1e} -> {next_lr:.1e} | "
            f"train_loss={train_metrics['loss']:.5f} (bpp={train_bpp:.4f}) | "
            f"val_loss={val_metrics['loss']:.5f} | val_rd={val_metrics['rd_loss']:.5f} "
            f"(bpp={val_bpp:.4f}) | {elapsed:.1f}s",
            flush=True,
        )

        if next_lr <= args.stop_lr + 1e-12:
            terminated_by_lr = True
            break

    if terminated_by_lr:
        print(
            f"Training terminated because main learning rate reached {args.stop_lr:.1e}. "
            f"Best checkpoint: {best_path}",
            flush=True,
        )
    else:
        print(
            f"Training reached max_epochs={args.max_epochs} "
            f"(final LR={optimizer.param_groups[0]['lr']:.1e}). Best checkpoint: {best_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
