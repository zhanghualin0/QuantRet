"""Pretrain a QuantRet decoder.

    torchrun --nproc_per_node 4 train.py --config configs/qwen3_0p6b.yaml --out-dir out/0p6b_obl

Every optimizer step is followed by the parameter retraction selected with
``retraction`` (frob, spec or obl).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from quantret import ParameterRetraction, QuantRetLM, build_optimizer, make_data_source
from quantret.config import load_config, model_config_from
from quantret.retraction import RETRACTIONS


def lr_multiplier(step: int, warmup_steps: int, decay_steps: int, min_lr_factor: float) -> float:
    """Linear warmup followed by cosine decay to ``min_lr_factor``."""
    if warmup_steps > 0 and step <= warmup_steps:
        return step / warmup_steps
    if decay_steps <= warmup_steps:
        return 1.0
    progress = min(1.0, max(0.0, (step - warmup_steps) / (decay_steps - warmup_steps)))
    return min_lr_factor + (1.0 - min_lr_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def autocast(device: torch.device, precision: str):
    if precision == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def evaluate(model, data, iters: int, device: torch.device, precision: str) -> float:
    model.eval()
    total = 0.0
    for _ in range(iters):
        x, y = data.next_batch()
        with autocast(device, precision):
            _, loss = model(x, labels=y)
        total += float(loss)
    model.train()
    return total / max(1, iters)


def save_checkpoint(out_dir: Path, step: int, model, optimizer, config: dict, keep_last: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"step{step:06d}.pt"
    temporary = out_dir / f".{path.name}.tmp"
    torch.save(
        {"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": config},
        temporary,
    )
    os.replace(temporary, path)
    if keep_last > 0:
        for stale in sorted(out_dir.glob("step*.pt"))[:-keep_last]:
            stale.unlink()
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--retraction", choices=RETRACTIONS, default=None, help="override the config value")
    parser.add_argument("--steps", type=int, default=None, help="stop after this many optimizer steps")
    parser.add_argument("--out-dir", default="out/quantret")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--keep-last-checkpoints", type=int, default=2)
    parser.add_argument("--resume-from", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    if args.retraction is not None:
        config["retraction"] = args.retraction
    model_config = model_config_from(config)
    retraction_kind = str(config.get("retraction", "obl"))
    train_steps = int(config["train_steps"])
    steps = args.steps if args.steps is not None else train_steps
    warmup_steps = int(config.get("warmup_steps", 0))
    min_lr_factor = float(config.get("min_lr_factor", 0.1))
    batch_size = int(config.get("micro_batch_size", 8))
    grad_accum_steps = int(config.get("gradient_accumulation", 1))
    data_source = str(config.get("data_source", "shuffle_buffer"))

    # torchrun sets these variables; a plain ``python train.py`` runs one process.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    is_main = rank == 0
    if args.device == "auto":
        device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if distributed:
        if device.type != "cuda":
            raise RuntimeError("distributed training requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    precision = str(config.get("precision", "bf16" if device.type == "cuda" else "fp32"))

    def log(**record) -> None:
        if is_main:
            print(json.dumps(record), flush=True)

    torch.manual_seed(1234)
    base_model = QuantRetLM(model_config).to(device)
    retraction = ParameterRetraction(retraction_kind)
    retraction(base_model)
    optimizer = build_optimizer(
        base_model,
        muon_lr=float(config.get("muon_lr", 0.01)),
        adam_lr=float(config.get("adam_lr", 1e-3)),
    )
    base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    model = base_model
    if distributed:
        model = DistributedDataParallel(base_model, device_ids=[local_rank], broadcast_buffers=False)

    data_kwargs = {
        "shuffle_buffer_size": int(config.get("shuffle_buffer_size", 10_000)),
        "shuffle_seed": int(config.get("shuffle_seed", 42)),
    }
    train_data = make_data_source(
        data_source,
        model_config.vocab_size,
        batch_size,
        model_config.ctx_len,
        device,
        files=config.get("train_files"),
        rank=rank,
        world_size=world_size,
        **data_kwargs,
    )
    val_data = None
    if is_main and args.eval_every > 0:
        val_data = make_data_source(
            "shards",
            model_config.vocab_size,
            batch_size,
            model_config.ctx_len,
            device,
            files=config.get("val_files"),
        )

    start_step = 0
    if args.resume_from:
        checkpoint = torch.load(args.resume_from, map_location=device, weights_only=False)
        base_model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"])
        for _ in range(start_step * grad_accum_steps):
            train_data.next_batch()
        retraction = ParameterRetraction(retraction_kind)
        retraction(base_model)

    log(
        event="start",
        parameters=sum(param.numel() for param in base_model.parameters()),
        retraction=retraction_kind,
        precision=precision,
        world_size=world_size,
        global_batch_size=batch_size * grad_accum_steps * world_size,
        steps=steps,
        start_step=start_step,
    )

    model.train()
    for step in range(start_step + 1, steps + 1):
        multiplier = lr_multiplier(step, warmup_steps, train_steps, min_lr_factor)
        for group, base_lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = base_lr * multiplier
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro_step in range(grad_accum_steps):
            x, y = train_data.next_batch()
            # Synchronize gradients across processes on the last micro-batch only.
            sync = model.no_sync() if distributed and micro_step < grad_accum_steps - 1 else nullcontext()
            with sync:
                with autocast(device, precision):
                    _, loss = model(x, labels=y)
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite training loss")
                step_loss += float(loss.detach())
                (loss / grad_accum_steps).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        retraction(base_model)

        if step % args.log_every == 0 or step in (start_step + 1, steps):
            log(
                event="train",
                step=step,
                loss=step_loss / grad_accum_steps,
                grad_norm=float(grad_norm),
                lr_multiplier=multiplier,
            )
        if val_data is not None and (step % args.eval_every == 0 or step == steps):
            log(event="eval", step=step, val_loss=evaluate(base_model, val_data, args.eval_iters, device, precision))
        if is_main and args.checkpoint_every > 0 and (step % args.checkpoint_every == 0 or step == steps):
            path = save_checkpoint(
                Path(args.out_dir),
                step,
                base_model,
                optimizer,
                {**config, **model_config.to_dict()},
                args.keep_last_checkpoints,
            )
            log(event="checkpoint", step=step, path=str(path))

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
