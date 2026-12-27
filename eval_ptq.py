"""Evaluate a QuantRet checkpoint under round-to-nearest (RTN) fake quantization.

    python eval_ptq.py --config configs/qwen3_0p6b.yaml --checkpoint out/0p6b_obl/step045562.pt

Precision settings:
    fp        unquantized reference
    w4a16     4-bit weights
    w4a4      4-bit weights and 4-bit linear-layer inputs
    w4a4kv4   4-bit weights, linear-layer inputs, keys and values

The script reports the cross-entropy and perplexity of every setting on the
same validation tokens.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from quantret import ParameterRetraction, QuantRetLM
from quantret.config import load_config, model_config_from
from quantret.data import ContiguousEvalData
from quantret.quantization import add_activation_quantizers, quantize_weights_, set_kv_quantization
from quantret.retraction import RETRACTIONS

MODES = ("fp", "w4a16", "w4a4", "w4a4kv4")


@torch.inference_mode()
def evaluate(model: QuantRetLM, data, iterations: int) -> tuple[float, int]:
    """Mean next-token cross-entropy; the loss is computed from FP32 logits."""
    total = 0.0
    count = 0
    for _ in range(iterations):
        x, y = data.next_batch()
        logits, _ = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1))
        total += float(loss.double()) * y.numel()
        count += y.numel()
    return total / count, count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="checkpoint written by train.py")
    parser.add_argument("--retraction", choices=RETRACTIONS, default=None, help="override the config value")
    parser.add_argument("--val-files", default=None, help="override the config value")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ctx-len", type=int, default=1024)
    parser.add_argument("--eval-tokens", type=int, default=10_485_760, help="next-token predictions per setting")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None, help="write the JSON report to this path")
    args = parser.parse_args()

    config = load_config(args.config)
    model_config = model_config_from(config)
    retraction_kind = args.retraction or str(config.get("retraction", "obl"))
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    dtype_name = args.dtype or ("bf16" if device.type == "cuda" else "fp32")
    ctx_len = min(args.ctx_len, model_config.ctx_len)
    tokens_per_batch = args.batch_size * ctx_len
    iterations = args.eval_tokens // tokens_per_batch
    if iterations < 1:
        raise ValueError("--eval-tokens is smaller than one batch")

    def make_data():
        data = ContiguousEvalData(args.val_files or config["val_files"], args.batch_size, ctx_len, device)
        if iterations * tokens_per_batch > len(data.tokens) - 1:
            raise ValueError("the first validation shard holds fewer tokens than --eval-tokens")
        return data

    # Prepare the checkpoint in FP32: restore the constraints, absorb the
    # rotation into the vocabulary table, then cast the parameters.
    model = QuantRetLM(model_config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    step = checkpoint.get("step")
    model.to(device)
    ParameterRetraction(retraction_kind)(model)
    model.fuse_rotation_()
    if dtype_name == "bf16":
        model.to(dtype=torch.bfloat16)
    model.eval()

    report = {
        "checkpoint": args.checkpoint,
        "step": step,
        "retraction": retraction_kind,
        "dtype": dtype_name,
        "batch_size": args.batch_size,
        "ctx_len": ctx_len,
        "results": {},
    }
    weights_quantized = False
    activation_hooks: list = []
    # The settings are cumulative, so one model instance serves all of them.
    for mode in MODES:
        if mode not in args.modes:
            continue
        if mode != "fp" and not weights_quantized:
            quantize_weights_(model, bits=4)
            weights_quantized = True
        if mode in {"w4a4", "w4a4kv4"} and not activation_hooks:
            activation_hooks = add_activation_quantizers(model, bits=4)
        if mode == "w4a4kv4":
            set_kv_quantization(model, bits=4)
        ce, count = evaluate(model, make_data(), iterations)
        report["results"][mode] = {"ce": ce, "ppl": math.exp(ce), "tokens": count}
        print(json.dumps({"mode": mode, **report["results"][mode]}), flush=True)

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
