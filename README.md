# QuantRet

Minimal implementation of **QuantRet: Quantization-Robust Language Model Pretraining via Geometric Retractions** (ICLR 2027): the model, the optimizer with post-step retractions, training, and RTN quantization evaluation.

## Setup

```bash
pip install -r requirements.txt
```

## Data

```bash
python prepare_data.py --out-dir data/finewebedu_qwen3
```

The script tokenizes FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-100BT`) with the `Qwen/Qwen3-0.6B` tokenizer into 20B tokens. The first 100M tokens are held out for validation. The 1.7B configuration needs `--total-tokens 40000000000`.

## Training

```bash
torchrun --nproc_per_node 4 train.py --config configs/qwen3_0p6b.yaml --retraction obl --out-dir out/0p6b_obl --checkpoint-every 5000
```

- `--retraction`: `frob`, `spec` or `obl`.
- `--config`: `configs/qwen3_0p3b.yaml`, `configs/qwen3_0p6b.yaml` or `configs/qwen3_1p7b.yaml`.
- The global batch is `micro_batch_size × gradient_accumulation × GPUs = 2 × 16 × 4 = 128` sequences. With a different number of GPUs, change `gradient_accumulation` to keep the product at 128.
- `--resume-from <checkpoint>` continues a run.

## Evaluation

```bash
python eval_ptq.py --config configs/qwen3_0p6b.yaml --retraction obl --checkpoint out/0p6b_obl/step045562.pt
```

The script reports validation cross-entropy and perplexity under RTN quantization for `fp`, `w4a16`, `w4a4` and `w4a4kv4`. The defaults follow the paper: 10,485,760 next-token predictions, batch size 4, context length 1024.

## Acknowledgements

The Newton–Schulz iteration follows [Muon](https://github.com/KellerJordan/Muon) (`THIRD_PARTY_NOTICES.md`). The orthogonal map is optimized with Cayley SGD ([Li et al., 2020](https://arxiv.org/abs/2002.01113)).

## Citation

```bibtex
@inproceedings{zhang2027quantret,
  title     = {QuantRet: Quantization-Robust Language Model Pretraining via Geometric Retractions},
  author    = {Zhang, Hualin and Wu, Zixu and Luo, Zhengquan and Gu, Bin and Xu, Zhiqiang},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```
