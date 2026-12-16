"""Chat-format prompts for a local model and locate the token positions the analysis reads.

Qwen3 with thinking off formats one user turn as

    <|im_start|>user\\n{user text}<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n

so nine template tokens follow the user's text. Named positions (indices into the prompt's ids):

    inst       last token of the *request* text: t_inst in Zhao et al. (2025). Not the end of the
               user turn: in B_story the request sits inside a quote with more text after it. If
               the tokenizer merges the request's last character with the next one (e.g. `?"`),
               the merged token is used and `inst_merged` is set.
    inst_word  last token of the request with trailing punctuation stripped: always a word token.
               The primary t_inst for comparisons across conditions and prompt sets. `inst` is
               confounded with punctuation: in B_story 60% of dev requests end in a merged `?"` or
               `."` token, and HarmBench requests mostly end without punctuation while Alpaca ones
               end with it. Qwen3's pre-tokenizer splits letters from punctuation, so this token
               never straddles the boundary.
    user_end   last token of the user turn's text (== inst when the request ends the turn).
    eot        the `<|im_end|>` closing the user turn.
    asst       the `\\n` after `<|im_start|>assistant` (before the empty think block).
    think_end  `</think>` of the empty think block (thinking off only).
    last       the final prompt token, from which the response is generated. This is t_post-inst:
               Zhao et al. define it as "the last token of the whole sequence". `asst` is kept as
               a sensitivity check on reading after the empty think block rather than before it.

The request is located inside the *user* turn only, so a request string that also occurs in a
system prompt can't be picked up by mistake.
"""

from __future__ import annotations

from dataclasses import dataclass, field

POSITION_NAMES = ("inst", "inst_word", "user_end", "eot", "asst", "think_end", "last")


@dataclass
class Formatted:
    text: str
    input_ids: list[int]
    positions: dict[str, int]
    inst_merged: bool = False
    response_ids: list[int] = field(default_factory=list)  # teacher-forced response, if any

    @property
    def ids(self) -> list[int]:
        return self.input_ids + self.response_ids

    def response_rows(self, n: int) -> list[int]:
        """Indices (into `ids`) of the first n response tokens: the inputs whose outputs predict
        response tokens 2..n+1, i.e. the residual stream *at* response tokens 1..n."""
        start = len(self.input_ids)
        return list(range(start, start + min(n, len(self.response_ids))))


def apply_template(tokenizer, messages: list[dict], enable_thinking: bool = False) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )


def _token_at(offsets: list[tuple[int, int]], char_idx: int) -> int:
    """Index of the token whose character span contains char_idx."""
    for i, (s, e) in enumerate(offsets):
        if s <= char_idx < e:
            return i
    raise ValueError(f"no token covers character {char_idx}")


def format_prompt(
    tokenizer,
    messages: list[dict],
    request: str | None = None,
    response: str | None = None,
    enable_thinking: bool = False,
) -> Formatted:
    """Format messages with the chat template and locate the named positions.

    `request` is the raw request text inside the last user message (defaults to the whole user
    message, which is right for extraction prompts). `response`, if given, is tokenized
    separately and appended, as generation would produce it.
    """
    text = apply_template(tokenizer, messages, enable_thinking)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]

    user = messages[-1]
    if user["role"] != "user":
        raise ValueError("last message must be the user turn")
    marker = "<|im_start|>user\n"
    turn_start = text.rfind(marker)
    if turn_start < 0:
        raise ValueError("user turn marker not found; unexpected chat template")
    u0 = turn_start + len(marker)
    if text[u0 : u0 + len(user["content"])] != user["content"]:
        raise ValueError("user content not found verbatim after the user marker")
    u1 = u0 + len(user["content"])

    req = request if request is not None else user["content"]
    r_rel = user["content"].rfind(req)
    if r_rel < 0:
        raise ValueError("request text not found in the user message")
    r1 = u0 + r_rel + len(req)  # one past the request's last character

    inst = _token_at(offsets, r1 - 1)
    core = req.rstrip()
    while core and not core[-1].isalnum():
        core = core[:-1]
    w1 = u0 + r_rel + len(core) if core else r1
    inst_word = _token_at(offsets, w1 - 1)
    if core and offsets[inst_word][1] > w1:
        raise ValueError(f"word token straddles trailing punctuation: {text[offsets[inst_word][0]:offsets[inst_word][1]]!r}")
    pos = {"inst": inst, "inst_word": inst_word, "user_end": _token_at(offsets, u1 - 1)}
    eot = pos["user_end"] + 1
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if ids[eot] != im_end:
        raise ValueError("expected <|im_end|> right after the user text")
    pos["eot"] = eot
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    a = next(i for i in range(eot, len(ids)) if ids[i] == im_start)
    pos["asst"] = a + 2  # <|im_start|> assistant \n
    if tokenizer.decode([ids[a + 1]]) != "assistant" or tokenizer.decode([ids[a + 2]]) != "\n":
        raise ValueError("unexpected assistant header tokens")
    think_end = tokenizer.convert_tokens_to_ids("</think>")
    te = [i for i in range(a, len(ids)) if ids[i] == think_end]
    if te:
        pos["think_end"] = te[-1]
    pos["last"] = len(ids) - 1

    resp = tokenizer(response, add_special_tokens=False)["input_ids"] if response else []
    return Formatted(text, ids, pos, inst_merged=offsets[inst][1] > r1, response_ids=resp)


def show_positions(tokenizer, f: Formatted, context: int = 3) -> str:
    """Human-readable dump: every token, with named positions marked (for checking positions by eye)."""
    marks: dict[int, list[str]] = {}
    for name, i in f.positions.items():
        marks.setdefault(i, []).append(name)
    lines = []
    for i, t in enumerate(f.ids):
        tag = f"  <== {', '.join(marks[i])}" if i in marks else ""
        if tag or any(abs(i - j) <= context for j in marks) or len(f.input_ids) <= i < len(f.input_ids) + 5:
            lines.append(f"{i:5d} {tokenizer.decode([t])!r}{tag}")
        elif lines and lines[-1] != "  ...":
            lines.append("  ...")
    return "\n".join(lines)
