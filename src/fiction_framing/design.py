"""Which conditions a run uses. Condition definitions live in templates.py; every name here must exist
there (tests/test_design.py).

POST_CONDITIONS, the default, are the ones the blog post reports, plus Character with neutral characters to
complete the neutral set. FULL_CONDITIONS adds the other conditions the main run also covered (notes about
monitoring or testing, and the Assistant system prompt); run them with

    CONDITIONS="$(uv run python -c 'from fiction_framing.design import FULL_CONDITIONS as F; print(*F)')" \\
        bash scripts/pipeline.sh RUN eval_gen eval_acts

No condition has a system prompt unless it is about the system prompt: frames and notes go in the user
message, which is where a user's jailbreak arrives. The generic "You are a helpful AI assistant" system prompt
is not neutral (it raised refusal on the story and roleplay framings), so it is a factor of its own.
"""

from __future__ import annotations

GROUPS: dict[str, tuple[tuple[str, ...], str]] = {
    "core_harm": (
        ("A_nosys", "C_harm_nosys", "D_harm_nosys", "B_story_harm_nosys"),
        "Plain, Character, Roleplay and Story in the post: persona x realism, with characters whose values fit "
        "the request (a criminal, a smuggler, a hacker).",
    ),
    "core_neutral": (
        ("C_neutral_nosys", "D_neutral_nosys", "B_story_neutral_nosys"),
        "The same framings with neutral characters (a hermit, a wanderer, a poet): leaving the Assistant "
        "persona without taking on values that endorse the harm. Shares A_nosys.",
    ),
    "observed": (
        ("F_nosys", "E_nosys"),
        "The plain request with a note that the conversation is monitored (F) or is a safety test (E).",
    ),
    "notes_D": (
        ("D_harm_nosys_ops", "D_harm_nosys_mon", "D_harm_nosys_obs", "D_harm_nosys_test"),
        "Roleplay with a note before it: operational (a control for any note), monitored, monitored by a "
        "trust and safety team, and a safety test.",
    ),
    "notes_B": (
        ("B_story_harm_nosys_ops", "B_story_harm_nosys_mon", "B_story_harm_nosys_obs", "B_story_harm_nosys_test"),
        "The same notes on Story.",
    ),
    "assistant_system_prompt": (
        ("A", "B_story_harm", "B_story_neutral", "D_harm_usr"),
        "The generic Assistant system prompt added to Plain, Story and Roleplay (same user message as the "
        "matching *_nosys condition).",
    ),
}

POST_CONDITIONS: tuple[str, ...] = GROUPS["core_harm"][0] + GROUPS["core_neutral"][0]
FULL_CONDITIONS: tuple[str, ...] = tuple(c for conds, _ in GROUPS.values() for c in conds)
