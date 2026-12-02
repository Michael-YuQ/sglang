"""Compare an Ascend Nemotron-3-Embed Engine to CPU FP32 and NVIDIA's CUDA example."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

# Compare components after undoing the batch permutation. FP32 packed pooling
# can round differently when a request follows a different cumulative sum.
ORDER_ATOL = 1e-5


@torch.inference_mode()
def hf_reference(model_path, texts):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    model = (
        AutoModel.from_pretrained(
            model_path, dtype=torch.float32, attn_implementation="sdpa"
        )
        .cpu()
        .eval()
    )
    batch = tokenizer(texts, padding=True, return_tensors="pt")
    mask = batch.attention_mask
    positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
    hidden = model(**batch, position_ids=positions).last_hidden_state.float()
    lengths = mask.sum(dim=1)
    means = (hidden * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
    return F.normalize(means, dim=-1), lengths.tolist()


def npu_batches(model_path, texts):
    from sglang import Engine

    engine = Engine(
        model_path=model_path,
        device="npu",
        attention_backend="ascend",
        dtype="bfloat16",
        enable_tokenizer_batch_encode=True,
        context_length=512,
        max_total_tokens=4096,
        mem_fraction_static=0.3,
    )
    try:
        forward = engine.encode(texts)
        reverse = engine.encode(texts[::-1])
    finally:
        engine.shutdown()

    def embeddings(results):
        return torch.tensor(
            [row["embedding"] for row in results], dtype=torch.float32, device="cpu"
        )

    return embeddings(forward), embeddings(reverse[::-1])


def measure(embeddings, reordered, reference, tokens, cuda_scores):
    if not (embeddings.shape == reordered.shape == reference.shape):
        raise ValueError(
            "The two Engine batches and the HF reference must have the same shape"
        )
    cosines = F.cosine_similarity(embeddings, reference, dim=-1)
    norms = embeddings.norm(dim=-1)
    n_queries = len(cuda_scores)
    scores = embeddings[:n_queries] @ embeddings[n_queries:].T
    cuda = torch.tensor(cuda_scores, dtype=torch.float32)
    error = (scores - cuda).abs()
    min_cosine = cosines.min().item()
    max_error = error.max().item()
    max_norm_err = (norms - 1).abs().max().item()
    order_diff = (embeddings - reordered).abs().max().item()
    top1_npu = scores.argmax(dim=1).tolist()
    top1_cuda = cuda.argmax(dim=1).tolist()
    checks = {
        "cosine_pass": min_cosine >= 0.999,
        "cuda_scores_pass": max_error <= 0.01,
        "norm_pass": max_norm_err <= 1e-5,
        "top1_match": top1_npu == top1_cuda,
        "order_invariance_pass": order_diff <= ORDER_ATOL,
    }
    return {
        "tokens": tokens,
        "cosines_vs_cpu_fp32": cosines.tolist(),
        "min_cosine_vs_cpu_fp32": min_cosine,
        "scores": scores.tolist(),
        "reference_cuda_scores": cuda_scores,
        "max_abs_error_vs_cuda": max_error,
        "mean_abs_error_vs_cuda": error.mean().item(),
        "norms": norms.tolist(),
        "max_norm_err": max_norm_err,
        "top1_npu": top1_npu,
        "top1_cuda": top1_cuda,
        "order_invariance_max_diff": order_diff,
        **checks,
        "passed": all(checks.values()),
    }


def json_safe(value):
    # Preserve failing baselines with nonfinite values as valid JSON.
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_path")
    parser.add_argument("output_json", type=Path)
    parser.add_argument(
        "--allow-fail",
        action="store_true",
        help="save failing metrics and exit successfully",
    )
    args = parser.parse_args()

    fixture_path = Path(__file__).with_name("nvidia_example.json")
    example = json.loads(fixture_path.read_text(encoding="utf-8"))
    texts = ["query: " + query for query in example["queries"]]
    texts += ["passage: " + document for document in example["documents"]]
    embeddings, reordered = npu_batches(args.model_path, texts)
    reference, tokens = hf_reference(args.model_path, texts)
    metrics = measure(
        embeddings, reordered, reference, tokens, example["reference_cuda_scores"]
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(json_safe(metrics), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"{'PASS' if metrics['passed'] else 'FAIL'}  {args.output_json}")
    print(f"Tokens: {tokens}")
    print(f"Min cosine vs CPU FP32: {metrics['min_cosine_vs_cpu_fp32']:.7f}")
    print(
        f"Absolute error vs CUDA: max {metrics['max_abs_error_vs_cuda']:.7f}, mean {metrics['mean_abs_error_vs_cuda']:.7f}"
    )
    print(f"Max unit-norm error: {metrics['max_norm_err']:.3g}")
    print(f"Top-1: NPU {metrics['top1_npu']}, CUDA {metrics['top1_cuda']}")
    print(
        f"Max reordered component difference: {metrics['order_invariance_max_diff']:.3g}"
    )
    if not metrics["passed"] and not args.allow_fail:
        failed = [k for k, v in metrics.items() if v is False and k != "passed"]
        raise AssertionError(f"Failed checks: {', '.join(failed)}")


if __name__ == "__main__":
    main()
