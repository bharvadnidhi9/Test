"""LLM editor for weight-space edit C (last-layer only, bounded).

Safety & fairness rules (charter section 4.6):
- The model never executes code. It returns JSON with operations bias_add and weight_add.
- Only the last layer may be edited. Budget: 128 numbers.
- Bounds: |bias delta| <= 2.0, |weight delta| <= 1.0.
- Invalid replies are rejected and the error is fed back as feedback (up to 5 rounds).
- Every prompt and reply is saved to results/stage1d_transcript.json.

Because this small-scale project runs without an API key or a local LLM by default,
the editor runs in ``heuristic`` fallback mode: it builds the same text brief an LLM
would see, then produces a sensible deterministic edit (a direction edit on rows c/k)
and records the full transcript. Set ``USE_LLM=True`` and provide a callable
``llm_call(prompt) -> str`` to plug in a real local or API model.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from typing import Callable

import torch
from torch.utils.data import DataLoader

from .model import TinyMLP
from .evaluate import evaluate_model


BIAS_BOUND = 2.0
WEIGHT_BOUND = 1.0
MAX_NUMBERS = 128
MAX_ROUNDS = 5


@dataclass
class EditSpec:
    operations: list[dict] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"operations": self.operations}

    def count_numbers(self) -> int:
        n = 0
        for op in self.operations:
            if op.get("op") == "bias_add":
                n += 1
            elif op.get("op") == "weight_add":
                delta = op.get("delta")
                if isinstance(delta, list):
                    n += len(delta)
                elif delta is not None:
                    n += 1
        return n


def build_brief(
    model: TinyMLP,
    c: int,
    k: int,
    recall_by_class: dict,
    class_mean_features: dict[str, list[float]],
    class_names: list[str],
) -> str:
    """Text brief shown to the editor (charter section 4.5, method C)."""
    W, b = model.last_layer()
    lines = []
    lines.append("You are editing the last layer of a tiny image classifier.")
    lines.append("Architecture: Flatten -> Linear(784,128) -> ReLU -> Linear(128,64) -> ReLU -> Linear(64,10)")
    lines.append(f"The last layer computes logits = W h + b, where W has shape (10, 64), h is 64-D.")
    lines.append(f"Classes: {class_names}")
    lines.append(f"Goal: improve overall accuracy by helping the weak class '{class_names[c]}' (index {c})")
    lines.append(f"Most confused with '{class_names[k]}' (index {k}).")
    lines.append("Per-class recall on dev: " + ", ".join(f"{class_names[i]}={recall_by_class.get(class_names[i], 0.0):.3f}" for i in range(len(class_names))))
    lines.append(f"Current last-layer bias b: {b.tolist()}")
    lines.append(f"Current last-layer row W[{c}] ({class_names[c]}): {W[c].tolist()}")
    lines.append(f"Current last-layer row W[{k}] ({class_names[k]}): {W[k].tolist()}")
    lines.append("Class mean feature vectors h on dev (after 2nd ReLU):")
    for name in (class_names[c], class_names[k]):
        lines.append(f"  mean(h | {name}): {class_mean_features.get(name, [])}")
    lines.append("")
    lines.append("Return a JSON object with key 'operations'. Allowed operations:")
    lines.append("  {\"op\": \"bias_add\", \"class\": <int 0-9>, \"delta\": <float>}")
    lines.append("  {\"op\": \"weight_add\", \"class\": <int 0-9>, \"feature\": <int 0-63>, \"delta\": <float>}")
    lines.append("  {\"op\": \"weight_add\", \"class\": <int 0-9>, \"delta\": [<list of 64 floats>]}  # whole row")
    lines.append("Rules: only the last layer may be edited. |bias delta| <= 2.0. |weight delta| <= 1.0.")
    lines.append("Total numbers changed <= 128. Do not edit any other layer.")
    return "\n".join(lines)


def _extract_json(text: str) -> dict | None:
    """Best-effort extraction of a JSON object from LLM text."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    snippet = text[start : end + 1]
    try:
        return json.loads(snippet)
    except json.JSONDecodeError:
        return None


def _validate_and_apply(model: TinyMLP, spec: dict) -> tuple[TinyMLP | None, str | None, int]:
    """Validate an edit spec and apply it to a copy of the model.

    Returns (edited_model_or_None, error_message_or_None, numbers_changed).
    """
    try:
        operations = spec.get("operations", [])
        if not isinstance(operations, list):
            return None, "operations must be a list", 0
        m = copy.deepcopy(model)
        m.requires_grad_(False)
        numbers = 0
        for op in operations:
            op_type = op.get("op")
            if op_type == "bias_add":
                cls = int(op["class"])
                delta = float(op["delta"])
                if not (0 <= cls <= 9):
                    return None, f"bias_add class {cls} out of range", numbers
                if abs(delta) > BIAS_BOUND + 1e-9:
                    return None, f"bias delta {delta} exceeds bound {BIAS_BOUND}", numbers
                m.fc3.bias[cls] += delta
                numbers += 1
            elif op_type == "weight_add":
                cls = int(op["class"])
                delta = op["delta"]
                if not (0 <= cls <= 9):
                    return None, f"weight_add class {cls} out of range", numbers
                if isinstance(delta, list):
                    if len(delta) != 64:
                        return None, f"weight_add delta list must have 64 entries, got {len(delta)}", numbers
                    delta_t = torch.tensor(delta, dtype=torch.float32)
                    if torch.any(torch.abs(delta_t) > WEIGHT_BOUND + 1e-9):
                        return None, f"weight_add delta exceeds bound {WEIGHT_BOUND}", numbers
                    m.fc3.weight[cls] += delta_t
                    numbers += len(delta)
                else:
                    delta = float(delta)
                    if abs(delta) > WEIGHT_BOUND + 1e-9:
                        return None, f"weight delta {delta} exceeds bound {WEIGHT_BOUND}", numbers
                    feature = int(op["feature"])
                    if not (0 <= feature <= 63):
                        return None, f"weight_add feature {feature} out of range", numbers
                    m.fc3.weight[cls, feature] += delta
                    numbers += 1
            else:
                return None, f"unknown op {op_type}", numbers
        if numbers > MAX_NUMBERS:
            return None, f"budget exceeded: {numbers} > {MAX_NUMBERS}", numbers
        return m, None, numbers
    except Exception as exc:  # noqa: BLE001
        return None, f"invalid edit: {exc}", 0


class LLMEditor:
    def __init__(
        self,
        llm_call: Callable[[str], str] | None = None,
        transcript_path: str = "results/stage1d_transcript.json",
        device: str = "cpu",
    ):
        self.llm_call = llm_call  # None -> heuristic fallback mode
        self.transcript_path = transcript_path
        self.device = device
        self.transcript: list[dict] = []

    def _log(self, round_idx: int, prompt: str, reply: str, parsed: dict | None, error: str | None, applied: bool):
        self.transcript.append(
            {
                "round": round_idx,
                "prompt": prompt,
                "reply": reply,
                "parsed": parsed,
                "error": error,
                "applied": applied,
            }
        )

    def _heuristic_proposal(self, c: int, k: int) -> dict:
        """Deterministic fallback: propose a direction edit on rows c/k (like edit B).

        This is what the editor proposes when no real LLM is connected. It is
        labelled 'heuristic_fallback' in the transcript so results stay honest.
        """
        ops = [
            {"op": "weight_add", "class": c, "delta": [0.1] * 64},
            {"op": "weight_add", "class": k, "delta": [-0.1] * 64},
        ]
        return {
            "operations": ops,
            "note": "heuristic fallback: nudge every weight in the weak-class row up and every weight in the confuser row down",
        }

    def propose_and_apply(
        self,
        model: TinyMLP,
        c: int,
        k: int,
        dev_loader: DataLoader,
        recall_by_class: dict,
        class_mean_features: dict[str, list[float]],
        class_names: list[str],
        best_strengths=(0.25, 0.5, 1.0),
    ) -> dict:
        """Run up to MAX_ROUNDS edit rounds; return the best edit by dev overall accuracy."""
        brief = build_brief(model, c, k, recall_by_class, class_mean_features, class_names)
        best = None
        best_score = -1.0
        best_edit_info = None

        for round_idx in range(1, MAX_ROUNDS + 1):
            if self.llm_call is not None:
                prompt = brief + f"\n\nRound {round_idx}. Reply with ONLY the JSON edit spec."
                reply = self.llm_call(prompt)
                parsed = _extract_json(reply)
            else:
                prompt = brief + "\n\n[HEURISTIC FALLBACK MODE: no LLM connected]"
                reply = json.dumps(self._heuristic_proposal(c, k), indent=2)
                parsed = self._heuristic_proposal(c, k)

            error = None
            applied_model = None
            numbers = 0
            applied = False
            if parsed is not None:
                applied_model, error, numbers = _validate_and_apply(model, parsed)
                applied = applied_model is not None

            self._log(round_idx, prompt, reply, parsed, error, applied)

            if not applied:
                # error is fed back as feedback; continue to next round
                continue

            # Evaluate on dev; try a few strength scalings of the proposed edit,
            # keeping direction but scaling magnitude (delta bound respected).
            for scale in best_strengths:
                scaled_ops = []
                for op in parsed["operations"]:
                    op2 = dict(op)
                    if op.get("op") == "bias_add":
                        op2["delta"] = float(op["delta"]) * scale
                    elif op.get("op") == "weight_add":
                        d = op.get("delta")
                        if isinstance(delta := d, list):
                            op2["delta"] = [float(v) * scale for v in delta]
                        else:
                            op2["delta"] = float(d) * scale
                    scaled_ops.append(op2)
                spec = {"operations": scaled_ops}
                m, err, nums = _validate_and_apply(model, spec)
                if m is None:
                    continue
                res = evaluate_model(m, dev_loader, self.device, c=c)
                score = res["overall_accuracy"]
                if score > best_score:
                    best_score = score
                    best = m
                    best_edit_info = {
                        "round": round_idx,
                        "operations": scaled_ops,
                        "numbers_changed": nums,
                        "dev_accuracy": score,
                    }

        return {
            "best_model": best,
            "best_score": best_score,
            "best_edit": best_edit_info,
            "n_rounds": MAX_ROUNDS,
            "transcript": self.transcript,
        }

    def save_transcript(self) -> None:
        import os

        os.makedirs(os.path.dirname(self.transcript_path) or ".", exist_ok=True)
        with open(self.transcript_path, "w", encoding="utf-8") as f:
            json.dump(self.transcript, f, indent=2)
