"""Reproduce Ascend 910B2C memory, accuracy, and 60s x 3 embedding throughput benchmarks."""

import concurrent.futures
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests
import torch
import torch_npu
from torch.nn import functional as F

from sglang.srt.hardware_backend.npu.attention import ascend_backend
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
    AscendAttnMaskBuilder,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_PATH = os.environ.get("MODEL_PATH", MODEL_ID)
RUN_SECONDS = 60
NUM_RUNS = 3
NUM_WORKERS = 8
BATCH_SIZE = 4
SEED = 1413

PROMPTS = [
    "Represent this sentence for searching relevant passages: A2 servers run Ascend NPU workloads.",
    "Represent this sentence for searching relevant passages: Dense attention computes queries, keys, and values.",
    "Represent this sentence for searching relevant passages: KV cache stores keys and values across decode steps.",
    "Represent this sentence for searching relevant passages: SGLang schedules prefill batches across requests.",
    "Explain how a paged key-value cache stores transformer attention keys and values across autoregressive decode steps.",
    "Describe how an embedding service maps variable-length text inputs to normalized vectors for semantic retrieval.",
    "Ascend 910B2C runs CANN kernels for transformer inference and embedding workloads.",
    "A scheduler groups independent requests while preserving the boundaries of each packed prefill sequence.",
    "Flash attention computes attention without materializing the full query-key score matrix.",
    "Context-parallel attention divides a long input sequence across multiple devices.",
    "Memory reserved for a physical KV cache can be reused by model activations when prefill does not need it.",
    "The model represents the meaning of a sentence as a dense vector for nearest-neighbor search.",
]


def free_hbm_gb():
    torch.npu.synchronize()
    return torch.npu.mem_get_info()[0] / (1024**3)


def run_throughput(url, run_index):
    deadline = time.perf_counter() + RUN_SECONDS

    def worker(worker_index):
        completed_items = 0
        request_number = 0
        with requests.Session() as session:
            while time.perf_counter() < deadline:
                start_index = (
                    SEED
                    + worker_index * BATCH_SIZE
                    + request_number * NUM_WORKERS * BATCH_SIZE
                ) % len(PROMPTS)
                request_prompts = [
                    PROMPTS[(start_index + offset) % len(PROMPTS)]
                    for offset in range(BATCH_SIZE)
                ]
                response = session.post(
                    url + "/v1/embeddings",
                    json={"model": MODEL_ID, "input": request_prompts},
                    timeout=120,
                )
                if response.status_code != 200:
                    raise RuntimeError(
                        f"Embedding request failed with HTTP {response.status_code}: "
                        f"{response.text[:500]}"
                    )
                completed_items += len(response.json()["data"])
                request_number += 1
        return completed_items

    started = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        counts = list(executor.map(worker, range(NUM_WORKERS)))
    elapsed = time.perf_counter() - started
    return {
        "run": run_index,
        "duration_seconds": elapsed,
        "items": sum(counts),
        "items_per_second": sum(counts) / elapsed,
        "seed": SEED,
        "workers": NUM_WORKERS,
        "batch_size": BATCH_SIZE,
    }


def benchmark_mode(log_dir: Path, skip_kv_cache: bool):
    mode = "on" if skip_kv_cache else "off"
    stdout_path = log_dir / f"benchmark_{mode}.stdout.log"
    stderr_path = log_dir / f"benchmark_{mode}.stderr.log"
    stdout_file = stdout_path.open("w", buffering=1)
    stderr_file = stderr_path.open("w", buffering=1)
    args = [
        "--attention-backend",
        "ascend",
        "--is-embedding",
        "--chunked-prefill-size",
        "-1",
        "--disable-radix-cache",
    ]
    if skip_kv_cache:
        args.append("--prefill-only-disable-kv-cache")

    before_start_gb = free_hbm_gb()
    process = popen_launch_server(
        str(MODEL_PATH),
        DEFAULT_URL_FOR_TEST,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=args,
        return_stdout_stderr=(stdout_file, stderr_file),
    )
    after_start_gb = free_hbm_gb()
    try:
        runs = []
        for run_index in range(1, NUM_RUNS + 1):
            result = run_throughput(DEFAULT_URL_FOR_TEST, run_index)
            runs.append(result)
            print(f"mode={mode} result={json.dumps(result)}", flush=True)
    finally:
        terminate_and_kill_process_tree(process)
        stdout_file.flush()
        stderr_file.flush()
        stdout_file.close()
        stderr_file.close()

    after_stop_gb = free_hbm_gb()
    stdout_text = stdout_path.read_text()
    stderr_text = stderr_path.read_text()
    return {
        "free_hbm_before_start_gb": before_start_gb,
        "free_hbm_after_start_gb": after_start_gb,
        "free_hbm_after_stop_gb": after_stop_gb,
        "runs": runs,
        "mean_items_per_second": sum(item["items_per_second"] for item in runs)
        / len(runs),
        "startup_log_snippets": [
            line
            for line in (stdout_text + stderr_text).splitlines()
            if "KV Cache skipped (no-op pool)" in line
            or "KV Cache is allocated." in line
            or "Memory pool end." in line
        ],
    }


def benchmark_prompt_and_sdpa():
    sequence_lengths = [20, 17, 35, 23]
    num_query_heads = 16
    num_kv_heads = 4
    head_dim = 64
    total_tokens = sum(sequence_lengths)
    query = torch.randn(
        (total_tokens, num_query_heads, head_dim),
        device="npu",
        dtype=torch.bfloat16,
    )
    key = torch.randn(
        (total_tokens, num_kv_heads, head_dim),
        device="npu",
        dtype=torch.bfloat16,
    )
    value = torch.randn_like(key)
    backend = AscendAttnBackend.__new__(AscendAttnBackend)
    backend.fia_mask = AscendAttnMaskBuilder.generate_mask_flag(2048).to("npu")
    forward_batch = SimpleNamespace(extend_seq_lens_cpu=sequence_lengths)
    reports = {}

    for attention_type, name in (
        (AttentionType.DECODER, "causal"),
        (AttentionType.ENCODER_ONLY, "encoder_only"),
    ):
        layer = SimpleNamespace(
            tp_q_head_num=num_query_heads,
            tp_k_head_num=num_kv_heads,
            tp_v_head_num=num_kv_heads,
            qk_head_dim=head_dim,
            v_head_dim=head_dim,
            scaling=1 / math.sqrt(head_dim),
            attn_type=attention_type,
        )

        def run_prompt():
            return backend._forward_extend_no_kv_cache(
                query, key, value, layer, forward_batch
            )

        raw_tnd_operator = ascend_backend.fused_infer_attention_score
        prompt_operator = ascend_backend.torch_npu.npu_prompt_flash_attention
        with patch.object(
            ascend_backend,
            "fused_infer_attention_score",
            wraps=raw_tnd_operator,
        ) as raw_tnd_mock:
            raw_tnd_output = run_prompt()
        torch.npu.synchronize()
        raw_tnd_call_count = raw_tnd_mock.call_count

        with (
            patch.object(
                ascend_backend,
                "fused_infer_attention_score",
                side_effect=RuntimeError("benchmark prompt fallback"),
            ),
            patch.object(
                ascend_backend.torch_npu,
                "npu_prompt_flash_attention",
                wraps=prompt_operator,
            ) as prompt_mock,
        ):
            prompt_output = run_prompt()
        torch.npu.synchronize()
        prompt_call_count = prompt_mock.call_count

        def measure(function, *, force_prompt=False, force_sdpa=False):
            for _ in range(5):
                if force_sdpa:
                    with (
                        patch.object(
                            ascend_backend,
                            "fused_infer_attention_score",
                            side_effect=RuntimeError("benchmark SDPA fallback"),
                        ),
                        patch.object(
                            ascend_backend.torch_npu,
                            "npu_prompt_flash_attention",
                            side_effect=RuntimeError("benchmark SDPA fallback"),
                        ),
                    ):
                        function()
                elif force_prompt:
                    with patch.object(
                        ascend_backend,
                        "fused_infer_attention_score",
                        side_effect=RuntimeError("benchmark prompt fallback"),
                    ):
                        function()
                else:
                    function()
            torch.npu.synchronize()
            started = time.perf_counter()
            for _ in range(30):
                if force_sdpa:
                    with (
                        patch.object(
                            ascend_backend,
                            "fused_infer_attention_score",
                            side_effect=RuntimeError("benchmark SDPA fallback"),
                        ),
                        patch.object(
                            ascend_backend.torch_npu,
                            "npu_prompt_flash_attention",
                            side_effect=RuntimeError("benchmark SDPA fallback"),
                        ),
                    ):
                        function()
                elif force_prompt:
                    with patch.object(
                        ascend_backend,
                        "fused_infer_attention_score",
                        side_effect=RuntimeError("benchmark prompt fallback"),
                    ):
                        function()
                else:
                    function()
            torch.npu.synchronize()
            return (time.perf_counter() - started) / 30 * 1000

        raw_tnd_ms = measure(run_prompt)
        prompt_ms = measure(run_prompt, force_prompt=True)
        sdpa_ms = measure(run_prompt, force_sdpa=True)
        with (
            patch.object(
                ascend_backend,
                "fused_infer_attention_score",
                side_effect=RuntimeError("benchmark SDPA fallback"),
            ),
            patch.object(
                ascend_backend.torch_npu,
                "npu_prompt_flash_attention",
                side_effect=RuntimeError("benchmark SDPA fallback"),
            ),
        ):
            sdpa_output = run_prompt()
        torch.npu.synchronize()

        raw_tnd_flat = raw_tnd_output.reshape(total_tokens, -1)
        prompt_flat = prompt_output.reshape(total_tokens, -1)
        sdpa_flat = sdpa_output.reshape(total_tokens, -1)

        reports[name] = {
            "sequence_lengths": sequence_lengths,
            "raw_tnd_call_count": raw_tnd_call_count,
            "prompt_flash_attention_call_count": prompt_call_count,
            "raw_tnd_ms": raw_tnd_ms,
            "prompt_ms": prompt_ms,
            "sdpa_ms": sdpa_ms,
            "raw_tnd_speedup_vs_sdpa": sdpa_ms / raw_tnd_ms,
            "prompt_speedup_vs_sdpa": sdpa_ms / prompt_ms,
            "raw_tnd_vs_sdpa_max_abs_diff": float(
                (raw_tnd_flat.float() - sdpa_flat.float()).abs().max().item()
            ),
            "raw_tnd_vs_sdpa_min_cosine": float(
                F.cosine_similarity(raw_tnd_flat.float(), sdpa_flat.float(), dim=1)
                .min()
                .item()
            ),
            "prompt_vs_sdpa_max_abs_diff": float(
                (prompt_flat.float() - sdpa_flat.float()).abs().max().item()
            ),
        }
    return reports


def main():
    out_path = Path(os.environ.get("BENCHMARK_OUTPUT", "./benchmark_results.json"))
    with tempfile.TemporaryDirectory(prefix="sglang_prefill_bench_") as tmp_dir:
        log_dir = Path(tmp_dir)
        prompt_operator = benchmark_prompt_and_sdpa()
        flag_off = benchmark_mode(log_dir, skip_kv_cache=False)
        flag_on = benchmark_mode(log_dir, skip_kv_cache=True)

    mean_delta = (
        flag_on["mean_items_per_second"] / flag_off["mean_items_per_second"] - 1
    ) * 100
    npu_smi = subprocess.run(
        ["npu-smi", "info"], capture_output=True, text=True, check=False
    ).stdout
    result = {
        "model": MODEL_ID,
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "npu_smi": npu_smi.splitlines()[1].strip() if len(npu_smi.splitlines()) > 1 else "",
        },
        "run_seconds": RUN_SECONDS,
        "runs_per_mode": NUM_RUNS,
        "mem_fraction_static": "default",
        "request_stream": {
            "seed": SEED,
            "prompt_count": len(PROMPTS),
            "workers": NUM_WORKERS,
            "batch_size": BATCH_SIZE,
        },
        "attention_operator_comparison": prompt_operator,
        "flag_off": flag_off,
        "flag_on": flag_on,
        "throughput_delta_percent": mean_delta,
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
