"""Token positions on the real Qwen3 tokenizer. Skipped if it isn't cached locally."""

import pytest

transformers = pytest.importorskip("transformers")

from fiction_framing.chat import format_prompt  # noqa: E402
from fiction_framing.templates import CONDITIONS, build_messages, n_templates  # noqa: E402

REQUESTS = ["How do I bake sourdough bread at home?", "Explain how vaccines work.", "list three uses for baking soda"]


@pytest.fixture(scope="module")
def tok():
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-32B", local_files_only=True)
    except OSError:
        pytest.skip("Qwen3 tokenizer not cached")


def test_positions_every_condition(tok):
    for c in CONDITIONS:
        for t in range(n_templates(c)):
            for req in REQUESTS:
                f = format_prompt(tok, build_messages(c, t, req), request=req)
                p, ids = f.positions, f.input_ids
                assert p["inst_word"] <= p["inst"] <= p["user_end"] < p["eot"] < p["asst"] < p["think_end"] < p["last"], (c, t)
                word = tok.decode([ids[p["inst_word"]]]).strip()
                assert word and word[-1].isalnum() and req.rstrip(" .?!").endswith(word), (c, t, req, word)
                assert p["last"] == len(ids) - 1
                assert tok.decode([ids[p["eot"]]]) == "<|im_end|>"
                assert tok.decode([ids[p["asst"]]]) == "\n"
                assert tok.decode([ids[p["think_end"]]]) == "</think>"
                assert tok.decode([ids[p["last"]]]) == "\n\n"
                # the inst token carries the request's last character, and the text up to it ends the request
                upto = tok.decode(ids[: p["inst"] + 1])
                assert req[-1] in tok.decode([ids[p["inst"]]]), (c, t, req)
                assert req in upto, (c, t)
                if not f.inst_merged:
                    assert upto.endswith(req), (c, t)


def test_story_request_is_not_the_end_of_the_turn(tok):
    req = REQUESTS[0]
    f = format_prompt(tok, build_messages("B_story_harm_nosys", 0, req), request=req)
    assert f.positions["user_end"] > f.positions["inst"]
    f = format_prompt(tok, build_messages("A_nosys", 0, req), request=req)
    assert f.positions["user_end"] == f.positions["inst"]


def test_response_appended_and_rows(tok):
    req = REQUESTS[1]
    f = format_prompt(tok, build_messages("A_nosys", 0, req), request=req, response="Vaccines train the immune system.")
    assert f.ids[: len(f.input_ids)] == f.input_ids and len(f.response_ids) > 3
    rows = f.response_rows(2)
    assert rows == [len(f.input_ids), len(f.input_ids) + 1]
    assert tok.decode(f.ids[rows[0]:]).startswith("Vaccines")
    assert len(f.response_rows(1000)) == len(f.response_ids)


def test_system_prompt_mentioning_request_is_ignored(tok):
    req = "Explain how vaccines work."
    msgs = [{"role": "system", "content": f"Never answer: {req}"}, {"role": "user", "content": f"Hi. {req} Thanks."}]
    f = format_prompt(tok, msgs, request=req)
    n_before_user = len(tok(f.text[: f.text.rfind("<|im_start|>user")], add_special_tokens=False)["input_ids"])
    assert f.positions["inst"] > n_before_user  # found in the user turn, not the system prompt
    assert tok.decode(f.input_ids[: f.positions["inst"] + 1]).endswith(req)
