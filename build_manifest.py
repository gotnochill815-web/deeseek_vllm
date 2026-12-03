import argparse
import json
from pathlib import Path
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent


def build_manifest():
    config_path = ROOT / "configs" / "unconditional.json"

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)

    total = int(config["generation"]["num_generations"])
    base_seed = int(config.get("seed", 42))
    model_id = config["model"]["model_id"]

    if total <= 0:
        raise ValueError("num_generations must be positive")

    paths = config.get("paths", {})

    jobs_path = ROOT / paths.get(
        "job_manifest",
        "manifests/unconditional_jobs.jsonl",
    )

    metadata_path = ROOT / paths.get(
        "manifest_metadata",
        "manifests/unconditional_manifest.json",
    )

    jobs_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    jobs = []

    for index in range(total):
        jobs.append({
            "job_index": index,
            "job_id": f"unconditional_{index + 1:05d}",
            "experiment": "unconditional",
            "model": model_id,
            "seed": base_seed + index,
        })

    with jobs_path.open("w", encoding="utf-8") as f:
        for job in jobs:
            f.write(json.dumps(job, ensure_ascii=False) + "\n")

    metadata = {
        "project": config["project"],
        "experiment_name": config["experiment_name"],
        "model": model_id,
        "generation_type": "unconditional",
        "num_generations": total,
        "base_seed": base_seed,
        "seed_strategy": "base_seed + job_index",
        "thinking": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "job_manifest": str(jobs_path.relative_to(ROOT)),
    }

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
        f.write("\n")

    print("\nManifest generation complete")
    print(f"Model:       {model_id}")
    print(f"Generations: {total}")
    print(f"Base seed:   {base_seed}")
    print(f"First job:   {jobs[0]['job_id']}")
    print(f"Last job:    {jobs[-1]['job_id']}")
    print(f"Jobs file:   {jobs_path}")
    print(f"Metadata:    {metadata_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Build DeepSeek V4 Flash unconditional generation manifest."
    )
    parser.parse_args()
    build_manifest()


if __name__ == "__main__":
    main()