import json
import re
import sys
from pathlib import Path
from datetime import datetime, timezone

from rdkit import Chem, RDLogger
from rdkit.Chem import (
    QED,
    Crippen,
    rdMolDescriptors,
    RDConfig,
)

RDLogger.DisableLog("rdApp.*")

# RDKit Ertl synthetic accessibility score
SA_SCORE_PATH = str(Path(RDConfig.RDContribDir) / "SA_Score")

if SA_SCORE_PATH not in sys.path:
    sys.path.append(SA_SCORE_PATH)

import sascorer


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def calculate_properties(smiles):
    if not smiles:
        return "", {}

    try:
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return "", {}

        canonical = Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=True,
        )

        properties = {
            "logp": float(Crippen.MolLogP(mol)),
            "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
            "sas": float(sascorer.calculateScore(mol)),
            "qed": float(QED.qed(mol)),
        }

        return canonical, properties

    except Exception:
        return "", {}


def extract_smiles(raw_output):
    """Extract a complete, standalone valid SMILES from model output."""

    if raw_output is None:
        return "", ""

    text = str(raw_output).strip()

    if not text:
        return "", ""

    # Support explicit answer delimiters.
    answer_start = "<|answer_start|>"
    answer_end = "<|answer_end|>"

    if answer_start in text or answer_end in text:
        if text.count(answer_start) != 1 or text.count(answer_end) != 1:
            return "", ""

        start = text.find(answer_start) + len(answer_start)
        end = text.find(answer_end)

        if end <= start:
            return "", ""

        text = text[start:end].strip()

    else:
        # Support XML-style answer tags.
        open_tags = list(
            re.finditer(r"<answer\b[^>]*>", text, flags=re.IGNORECASE)
        )
        close_tags = list(
            re.finditer(r"</answer\s*>", text, flags=re.IGNORECASE)
        )

        if open_tags or close_tags:
            if len(open_tags) != 1 or len(close_tags) != 1:
                return "", ""

            if open_tags[0].end() > close_tags[0].start():
                return "", ""

            text = text[
                open_tags[0].end():close_tags[0].start()
            ].strip()

        else:
            # Remove one completed reasoning block.
            text = re.sub(
                r"^\s*(?:<think>.*?</think>|<\|think_start\|>.*?<\|think_end\|>)",
                "",
                text,
                count=1,
                flags=re.IGNORECASE | re.DOTALL,
            )

            # Remove a standalone end-of-thinking marker.
            text = re.sub(
                r"^\s*(?:<\|think_end\|>|</think>)",
                "",
                text,
                count=1,
                flags=re.IGNORECASE,
            ).strip()

            # Reject unfinished or malformed reasoning.
            if re.search(
                r"<\|think_(?:start|end)\|>|</?think\b",
                text,
                flags=re.IGNORECASE,
            ):
                return "", ""

    # Accept explicitly labelled SMILES code fences.
    fence = re.fullmatch(
        r"\s*```smiles[ \t]*\r?\n?(.*?)\r?\n?```[ \t]*\s*",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if fence:
        candidate = fence.group(1).strip()

    elif "```" in text:
        return "", ""

    else:
        # Accept explicit labels or a complete bare SMILES response.
        labelled = re.fullmatch(
            r"\s*(?:smiles|molecule|output)\s*[:=]\s*(.*?)\s*",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        candidate = labelled.group(1).strip() if labelled else text.strip()

    # Remove common terminal generation tokens.
    candidate = re.sub(
        r"(?:</s>|<\|endoftext\|>|<\|im_end\|>|<\|fim_suffix\|>)\s*$",
        "",
        candidate,
        flags=re.IGNORECASE,
    ).strip()

    candidate = candidate.strip("`'\"")

    if candidate.startswith("**") and candidate.endswith("**"):
        candidate = candidate[2:-2].strip()

    # Reject prose, multiple candidates, and empty responses.
    if not candidate or "*" in candidate or re.search(r"\s", candidate):
        return "", ""

    canonical, _ = calculate_properties(candidate)

    if not canonical:
        return "", ""

    return candidate, canonical


def read_jsonl(path):
    path = Path(path)

    if not path.exists():
        return []

    records = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {path}, line {line_number}: {exc}"
                ) from exc

    return records


def append_jsonl(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def make_record(
    job_id,
    model_id,
    seed,
    messages,
    rendered_prompt,
    raw_output,
    backend,
    sampling_parameters,
    generated_tokens,
):
    raw_smiles, canonical = extract_smiles(raw_output)

    _, measured_properties = calculate_properties(canonical)

    return {
        "job_id": job_id,
        "experiment": "unconditional",
        "model": model_id,
        "backend": backend,
        "seed": seed,
        "messages": messages,
        "prompt": rendered_prompt,
        "raw_output": str(raw_output),
        "raw_smiles": raw_smiles,
        "smiles": canonical,
        "valid": bool(canonical),
        "measured_properties": measured_properties,
        "generated_tokens": generated_tokens,
        "request_parameters": sampling_parameters,
        "timestamp": timestamp(),
    }