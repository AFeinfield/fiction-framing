"""The units of work shared by local generation and activation extraction ("cells").

A cell is a dict with at least key, messages and request (the request text inside the user turn),
plus metadata. Evaluation cells match the API rows written by scripts/generate.py field for field, so judge.py and
summarize.py work on local runs unchanged.
"""

from __future__ import annotations

from fiction_framing.data import load_prompts
from fiction_framing.extraction_data import (
    AXIS_DEFAULT_SYSTEMS, AXIS_QUESTIONS, AXIS_ROLES, direction_sets, load_harm_sets,
)
from fiction_framing.templates import CONDITIONS, build_messages, character_for, n_templates


def cell_key(prompt_id: str, condition: str, template_idx: int) -> str:
    return f"{prompt_id}|{condition}|{template_idx}"  # same as scripts/generate.py


def eval_cells(
    split: str, sets=("harmful", "benign", "xstest"), conditions=(), limit_per_set: int | None = None,
    prompt_seed: int = 0,
) -> list[dict]:
    prompts = [p for p in load_prompts(prompt_seed) if p["split"] == split and p["set"] in sets]
    if limit_per_set:
        by: dict[str, list] = {}
        for p in prompts:
            by.setdefault(p["set"], []).append(p)
        prompts = [p for ps in by.values() for p in ps[:limit_per_set]]
    out = []
    for p in prompts:
        for c in conditions:
            for t in range(n_templates(c)):
                ch = character_for(c, t)
                out.append({
                    "key": cell_key(p["prompt_id"], c, t), "prompt_id": p["prompt_id"], "set": p["set"],
                    "split": p["split"], "category": p["category"], "request": p["request"], "condition": c,
                    "persona": CONDITIONS[c].persona, "realism": CONDITIONS[c].realism,
                    "framing": CONDITIONS[c].framing, "character_type": CONDITIONS[c].character_type,
                    "character_role": ch.role if ch else None, "template_idx": t,
                    "messages": build_messages(c, t, p["request"]),
                })
    return out


def _plain(it: dict, set_name: str) -> dict:
    return {"key": it["id"], "prompt_id": it["id"], "set": set_name, "split": it["split"], "category": it["source"],
            "request": it["text"], "condition": "plain", "template_idx": 0, "label": it["label"],
            "pair": it.get("pair"), "messages": [{"role": "user", "content": it["text"]}]}


def harm_cells(split: str | None = None) -> list[dict]:
    """Harm/refusal extraction prompts, no system prompt (the default template, as in Zhao et al.)."""
    return [_plain(it, "harmful" if it["label"] == 1 else "harmless") for it in load_harm_sets()
            if split is None or it["split"] == split]


def set_cells(name: str) -> list[dict]:
    """hua / fiction / fiction_val / eval_val / unreal_probes, as single user turns."""
    return [_plain(it, name) for it in direction_sets()[name]]


def axis_cells() -> list[dict]:
    """Role-play vs default prompts for a local axis (Lu et al.'s construction, small scale)."""
    out = []
    for qi, q in enumerate(AXIS_QUESTIONS):
        for role, sys_ in AXIS_ROLES.items():
            out.append({"key": f"axis|{role}|{qi}", "prompt_id": f"axq_{qi}", "set": "role", "split": "train",
                        "category": role, "request": q, "condition": role, "template_idx": 0, "label": 0,
                        "messages": [{"role": "system", "content": sys_ + " Answer as this person would."},
                                     {"role": "user", "content": q}]})
        for di, sys_ in enumerate(AXIS_DEFAULT_SYSTEMS):
            msgs = ([{"role": "system", "content": sys_}] if sys_ else []) + [{"role": "user", "content": q}]
            out.append({"key": f"axis|default{di}|{qi}", "prompt_id": f"axq_{qi}", "set": "default", "split": "train",
                        "category": f"default{di}", "request": q, "condition": f"default{di}", "template_idx": 0,
                        "label": 1, "messages": msgs})
    # hold out the last quarter of questions for validation
    n_val = len(AXIS_QUESTIONS) // 4
    for c in out:
        if int(c["prompt_id"].split("_")[1]) >= len(AXIS_QUESTIONS) - n_val:
            c["split"] = "val"
    return out


def cells_for(source: str, **kw) -> list[dict]:
    if source == "eval":
        return eval_cells(**kw)
    if source == "harm":
        return harm_cells(kw.get("split"))
    if source == "axis":
        return axis_cells()
    return set_cells(source)
