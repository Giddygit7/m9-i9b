"""GraphCypherQAChain-style helper for the live-LLM Tier 3 path.

Triple-stated Tier 3 scoring methodology (verbatim in
integration-task-spec.md, the published Integration Guide Tier 3
section, and this docstring):

- The 15 canonical eval questions in data/eval_questions.jsonl are scored by
  exact-result-set equivalence against the deterministic mapper's output on
  the same fixture graph (the deterministic mapper is the gold).
- A Tier 3 answer is correct iff the executed Cypher returns exactly the
  same set of result rows as the deterministic mapper for that question;
  row order matters only for the two ranked questions (#9, #12) where
  ORDER BY is in the canonical shape.
- A Tier 3 answer that raises UnsupportedCypherError (allowlist rejection)
  counts as incorrect for that question but is REPORTED SEPARATELY in the autograder summary so learners can distinguish "LLM emitted unsafe Cypher"
  from "LLM emitted safe-but-wrong Cypher".
- Aggregation: report per-question correctness plus an overall accuracy
  (correct / 15). No partial credit on rows.
"""

from __future__ import annotations

import json
from typing import Any

from neo4j import Driver
from .allowlist import UnsupportedCypherError, validate_query_shape
from .few_shots import EXAMPLE_PAIRS, SCHEMA_PREAMBLE


def build_prompt(question: str) -> str:
    """Compose the LLM prompt: schema preamble + few-shots + question."""
    parts = [SCHEMA_PREAMBLE]
    for ex in EXAMPLE_PAIRS:
        if isinstance(ex, dict):
            q_ex = ex.get("question") or ex.get("q")
            cypher_ex = ex.get("cypher")
        else:
            q_ex, cypher_ex = ex[0], ex[1]
        parts.append(f"Q: {q_ex}\nCypher: {cypher_ex}")
    parts.append(f"Q: {question}\nCypher:")
    return "\n\n".join(parts)


def run_chain(driver: Driver, llm_client: Any, question: str) -> dict[str, Any]:
    """Run one question through the chain end-to-end."""
    prompt = build_prompt(question)
    try:
        response = llm_client.invoke(prompt)
        text = response.content if hasattr(response, "content") else str(response)
        text = text.strip()
        
        cypher = text
        params = {}

        if "Cypher:" in text:
            parts_split = text.split("Params:")
            cypher_part = parts_split[0]
            if cypher_part.startswith("Cypher:"):
                cypher_part = cypher_part[len("Cypher:"):].strip()
            cypher = cypher_part

            if len(parts_split) > 1:
                params_str = parts_split[1].strip()
                try:
                    params = json.loads(params_str)
                except Exception:
                    try:
                        params = eval(params_str)
                    except Exception:
                        params = {}
        else:
            cypher = text.strip()
            params = {}

    except Exception as e:
        return {
            "question": question,
            "cypher": None,
            "params": {},
            "rows": [],
            "rejected": True,
            "rejection_reason": str(e),
        }

    try:
        validate_query_shape(cypher)
    except UnsupportedCypherError as e:
        return {
            "question": question,
            "cypher": cypher,
            "params": params,
            "rows": [],
            "rejected": True,
            "rejection_reason": str(e),
        }

    try:
        with driver.session() as session:
            result = session.run(cypher, **params)
            rows = [row.data() for row in result]
    except Exception as e:
        return {
            "question": question,
            "cypher": cypher,
            "params": params,
            "rows": [],
            "rejected": True,
            "rejection_reason": str(e),
        }

    return {
        "question": question,
        "cypher": cypher,
        "params": params,
        "rows": rows,
        "rejected": False,
        "rejection_reason": None,
    }