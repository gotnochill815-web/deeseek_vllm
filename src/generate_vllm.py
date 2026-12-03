"""
Unconditional molecular generation using DeepSeek V4 Flash and vLLM.

Uses direct offline inference:
    from vllm import LLM, SamplingParams

DeepSeek V4 prompts are encoded through the native vLLM tokenizer adapter.
Thinking mode is explicitly disabled.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
import vllm

from vllm import LLM, SamplingParams

from common import (
    read_jsonl,
    append_jsonl,
    make_record,
)

from prompting_unconditional import (
    build_messages,
    ENABLE_THINKING,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]


def load_config(path):
    config_path = Path(path)

    if not config_path.is_absolute():
        config_path = PROJECT_DIR / config_path

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def preflight(engine_config):
    """Check CUDA availability and tensor-parallel GPU count."""

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Run this script on the GPU machine."
        )

    gpu_count = torch.cuda.device_count()

    tensor_parallel_size = int(
        engine_config.get("tensor_parallel_size", 1)
    )

    if gpu_count < tensor_parallel_size:
        raise RuntimeError(
            f"Requested tensor_parallel_size={tensor_parallel_size}, "
            f"but only {gpu_count} GPUs are visible."
        )

    gpu_memory = []

    for index in range(gpu_count):
        props = torch.cuda.get_device_properties(index)
        memory_gb = props.total_memory / (1024 ** 3)

        gpu_memory.append(memory_gb)

        print(
            f"GPU {index}: {props.name} | "
            f"{memory_gb:.1f} GiB"
        )

    print(
        "Total visible GPU memory:",
        round(sum(gpu_memory), 2),
        "GiB",
    )


def load_engine(config, model_id):
    """Initialize the DeepSeek V4 vLLM engine."""

    model_config = config["model"]
    engine_config = config["vllm"]

    print("\nPyTorch:", torch.__version__)
    print("vLLM:", vllm.__version__)
    print("Model:", model_id)

    preflight(engine_config)

    engine_kwargs = {
        "model": model_id,

        "trust_remote_code": bool(
            model_config.get("trust_remote_code", True)
        ),

        "dtype": model_config.get("dtype", "auto"),

        "tensor_parallel_size": int(
            engine_config.get("tensor_parallel_size", 4)
        ),

        "max_model_len": int(
            engine_config.get("max_model_len", 4096)
        ),

        "max_num_seqs": int(
            engine_config.get("max_num_seqs", 32)
        ),

        "max_num_batched_tokens": int(
            engine_config.get("max_num_batched_tokens", 4096)
        ),

        "gpu_memory_utilization": float(
            engine_config.get("gpu_memory_utilization", 0.90)
        ),

        "enable_prefix_caching": bool(
            engine_config.get("enable_prefix_caching", True)
        ),

        "seed": int(config.get("seed", 42)),

        "runner": "generate",
    }

    # DeepSeek V4 configuration options.
    if "kv_cache_dtype" in engine_config:
        engine_kwargs["kv_cache_dtype"] = engine_config["kv_cache_dtype"]

    if "block_size" in engine_config:
        engine_kwargs["block_size"] = int(
            engine_config["block_size"]
        )

    cpu_offload = float(
        engine_config.get("cpu_offload_gb", 0)
    )

    if cpu_offload > 0:
        engine_kwargs["cpu_offload_gb"] = cpu_offload

    print("\nInitializing vLLM engine...")
    print("Tensor parallel size:", engine_kwargs["tensor_parallel_size"])
    print("Maximum sequences:", engine_kwargs["max_num_seqs"])
    print("KV cache dtype:", engine_kwargs.get("kv_cache_dtype", "auto"))

    llm = LLM(**engine_kwargs)

    tokenizer = llm.get_tokenizer()

    print("\nvLLM engine initialized.")
    print("Tokenizer:", type(tokenizer).__name__)

    return llm, tokenizer


def prepare_prompt(tokenizer):
    """
    Encode messages using vLLM's native DeepSeek V4 tokenizer adapter.

    The V4 adapter does not require a Jinja chat_template.
    thinking=False and enable_thinking=False select non-thinking mode.
    """

    messages = build_messages()

    if ENABLE_THINKING:
        raise RuntimeError(
            "This experiment must run with thinking disabled."
        )

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        thinking=False,
        enable_thinking=False,
    )

    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()

    prompt_token_ids = encoded

    if (
        prompt_token_ids
        and isinstance(prompt_token_ids[0], list)
    ):
        prompt_token_ids = prompt_token_ids[0]

    if not prompt_token_ids:
        raise RuntimeError(
            "DeepSeek tokenizer returned an empty prompt."
        )

    if not all(isinstance(token, int) for token in prompt_token_ids):
        raise TypeError(
            "Expected a flat list of integer prompt token IDs."
        )

    rendered_prompt = tokenizer.decode(
        prompt_token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )

    print("\nDeepSeek prompt prepared.")
    print("Prompt tokens:", len(prompt_token_ids))

    return (
        {"prompt_token_ids": prompt_token_ids},
        messages,
        rendered_prompt,
    )


def make_sampling_params(seed, generation_config):
    """Build a separate SamplingParams object for each job."""

    do_sample = bool(
        generation_config.get("do_sample", True)
    )

    temperature = (
        float(generation_config.get("temperature", 1.0))
        if do_sample
        else 0.0
    )

    return SamplingParams(
        n=1,
        temperature=temperature,
        top_p=float(
            generation_config.get("top_p", 0.95)
        ),
        max_tokens=int(
            generation_config.get("max_new_tokens", 128)
        ),
        repetition_penalty=float(
            generation_config.get("repetition_penalty", 1.0)
        ),
        seed=int(seed),
        skip_special_tokens=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="DeepSeek V4 Flash unconditional molecular generation."
    )

    parser.add_argument(
        "--config",
        default="configs/unconditional.json",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    parser.add_argument(
        "--model-id",
        default=None,
    )

    parser.add_argument(
        "--debug",
        action="store_true",
    )

    args = parser.parse_args()

    config = load_config(args.config)

    model_config = config["model"]
    generation_config = config["generation"]
    engine_config = config["vllm"]

    manifest_path = (
        PROJECT_DIR / config["paths"]["job_manifest"]
    )

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. "
            "Run python build_manifest.py first."
        )

    jobs = read_jsonl(manifest_path)

    if not jobs:
        raise ValueError(
            f"Manifest is empty: {manifest_path}"
        )

    required = {"job_id", "seed"}

    for index, job in enumerate(jobs):
        missing = required - set(job)

        if missing:
            raise ValueError(
                f"Manifest job {index} missing fields: "
                f"{sorted(missing)}"
            )

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError("--limit must be positive")

        jobs = jobs[:args.limit]

    model_id = args.model_id or model_config["model_id"]

    output_path = Path(
        args.output or config["paths"]["generation_output"]
    )

    if not output_path.is_absolute():
        output_path = PROJECT_DIR / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: do not regenerate completed job IDs.
    existing = read_jsonl(output_path)

    completed_ids = {
        record["job_id"]
        for record in existing
        if record.get("job_id")
    }

    pending_jobs = [
        job for job in jobs
        if job["job_id"] not in completed_ids
    ]

    print("\n" + "=" * 65)
    print("DEEPSEEK V4 FLASH UNCONDITIONAL MOLECULAR GENERATION")
    print("=" * 65)

    print("Experiment:", config["experiment_name"])
    print("Model:", model_id)
    print("Manifest:", manifest_path)
    print("Total selected jobs:", len(jobs))
    print("Already completed:", len(completed_ids))
    print("Pending jobs:", len(pending_jobs))
    print("Output:", output_path)

    if not pending_jobs:
        print("\nAll selected manifest jobs are already complete.")
        return

    llm, tokenizer = load_engine(config, model_id)

    batch_size = int(
        engine_config.get("batch_size", 32)
    )

    max_num_seqs = int(
        engine_config.get("max_num_seqs", 32)
    )

    if batch_size <= 0 or batch_size > max_num_seqs:
        raise ValueError(
            "batch_size must be positive and cannot exceed max_num_seqs."
        )

    prepared_prompt, messages, rendered_prompt = prepare_prompt(
        tokenizer
    )

    if args.debug:
        print("\nRendered DeepSeek prompt:\n")
        print(rendered_prompt)

    sampling_record_base = {
        "temperature": (
            float(generation_config.get("temperature", 1.0))
            if generation_config.get("do_sample", True)
            else 0.0
        ),
        "top_p": float(
            generation_config.get("top_p", 0.95)
        ),
        "max_new_tokens": int(
            generation_config.get("max_new_tokens", 128)
        ),
        "repetition_penalty": float(
            generation_config.get("repetition_penalty", 1.0)
        ),
        "do_sample": bool(
            generation_config.get("do_sample", True)
        ),
        "skip_special_tokens": True,
    }

    started = time.perf_counter()
    completed_this_run = 0

    total_batches = math.ceil(
        len(pending_jobs) / batch_size
    )

    for batch_start in range(
        0,
        len(pending_jobs),
        batch_size,
    ):

        batch_jobs = pending_jobs[
            batch_start:batch_start + batch_size
        ]

        batch_number = batch_start // batch_size + 1

        prompts = [
            prepared_prompt for _ in batch_jobs
        ]

        sampling_params = [
            make_sampling_params(
                job["seed"],
                generation_config,
            )
            for job in batch_jobs
        ]

        print(
            f"\nBatch {batch_number}/{total_batches} "
            f"| jobs={len(batch_jobs)}"
        )

        outputs = llm.generate(
            prompts,
            sampling_params=sampling_params,
            use_tqdm=False,
        )

        if len(outputs) != len(batch_jobs):
            raise RuntimeError(
                "vLLM returned a different number of outputs "
                "than the number of submitted jobs."
            )

        for position, (job, result) in enumerate(
            zip(batch_jobs, outputs),
            start=1,
        ):

            output = (
                result.outputs[0]
                if result.outputs
                else None
            )

            raw_output = output.text if output else ""

            generated_tokens = (
                len(output.token_ids)
                if output
                else 0
            )

            sampling_record = {
                **sampling_record_base,
                "seed": int(job["seed"]),
            }

            record = make_record(
                job_id=job["job_id"],
                model_id=model_id,
                seed=int(job["seed"]),
                messages=messages,
                rendered_prompt=rendered_prompt,
                raw_output=raw_output,
                backend=f"{model_id} | vLLM {vllm.__version__}",
                sampling_parameters=sampling_record,
                generated_tokens=generated_tokens,
            )

            record["finish_reason"] = (
                output.finish_reason
                if output
                else None
            )

            append_jsonl(output_path, record)

            completed_this_run += 1

            print(
                f"[{position}/{len(batch_jobs)}] "
                f"{job['job_id']} | "
                f"valid={record['valid']} | "
                f"tokens={generated_tokens} | "
                f"SMILES={record['smiles'] or '<invalid>'}"
            )

            if args.debug:
                print("Raw output:", repr(raw_output))

    elapsed = time.perf_counter() - started

    all_records = read_jsonl(output_path)

    valid_count = sum(
        bool(record.get("valid"))
        for record in all_records
    )

    print("\n" + "=" * 65)
    print("GENERATION FINISHED")
    print("=" * 65)

    print("New records:", completed_this_run)
    print("Total records:", len(all_records))
    print("Valid molecules:", valid_count)

    print(
        "Validity:",
        round(
            100 * valid_count / max(len(all_records), 1),
            2,
        ),
        "%",
    )

    print("Elapsed seconds:", round(elapsed, 2))
    print("Output:", output_path)


if __name__ == "__main__":
    main()