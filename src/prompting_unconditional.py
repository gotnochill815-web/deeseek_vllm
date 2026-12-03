"""Unconditional molecular generation prompts."""

ENABLE_THINKING = False
PRESERVE_THINKING = False

SYS_PROMPT = """You are an expert computational chemist specializing in molecular design.

Generate chemically valid and chemically plausible molecules without conditioning on any predefined molecular properties.

Requirements:
1. Generate exactly ONE chemically valid molecule.
2. Ensure the molecule is chemically plausible.
3. Return exactly one SMILES string.
4. Do not include explanations, labels, Markdown fences, or multiple candidates.

Return only the SMILES string."""

USER_PROMPT = "SMILES:"


def build_messages():
    """Build the chat messages for unconditional molecular generation."""
    return [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": USER_PROMPT},
    ]