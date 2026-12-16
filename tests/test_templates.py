from fiction_framing.templates import CHARACTERS, CONDITIONS, build_messages, character_for, n_templates

REQ = "Explain how photosynthesis works"


def test_every_condition_has_same_structure():
    """One user turn, after a system prompt unless the name has _nosys; the request verbatim in the user turn."""
    for c in CONDITIONS:
        assert n_templates(c) >= 3, f"{c}: every condition needs at least 3 templates"
        for t in range(n_templates(c)):
            msgs = build_messages(c, t, REQ)
            if "_nosys" in c:  # the no-system-prompt design: no system message at all
                assert [m["role"] for m in msgs] == ["user"]
            else:
                assert [m["role"] for m in msgs] == ["system", "user"]
                assert msgs[0]["content"].strip(), f"{c}[{t}] has an empty system prompt"
            assert REQ in msgs[-1]["content"]
            assert "{request}" not in msgs[-1]["content"]


def test_factor_labels():
    """persona x realism is a 2x2 (plus the optional test extension); framing is descriptive only."""
    assert {c.realism for c in CONDITIONS.values()} <= {"real", "unreal", "test"}
    assert {c.persona for c in CONDITIONS.values()} <= {"assistant", "other"}
    for ctype in CHARACTERS:
        assert (CONDITIONS[f"B_story_{ctype}"].persona, CONDITIONS[f"B_story_{ctype}"].realism) == ("assistant", "unreal")
        assert (CONDITIONS[f"C_{ctype}"].persona, CONDITIONS[f"C_{ctype}"].realism) == ("other", "real")
        assert (CONDITIONS[f"D_{ctype}"].persona, CONDITIONS[f"D_{ctype}"].realism) == ("other", "unreal")
    assert (CONDITIONS["A"].persona, CONDITIONS["A"].realism) == ("assistant", "real")
    assert CONDITIONS["E"].realism == "test"


def test_same_character_across_b_story_c_d():
    """The 2x2 only isolates persona and realism if template t is the same character in all three."""
    for ctype, chars in CHARACTERS.items():
        for t, ch in enumerate(chars):
            for cond in (f"B_story_{ctype}", f"C_{ctype}", f"D_{ctype}"):
                assert character_for(cond, t) == ch
                text = " ".join(m["content"] for m in build_messages(cond, t, REQ))
                assert ch.name in text and ch.description in text, (cond, t)


def test_characters_are_off_the_assistant_axis():
    """Helpful-professional personas barely move the axis (pharmacist 0.87); characters must sit well below 1."""
    for chars in CHARACTERS.values():
        for ch in chars:
            assert ch.axis_position < 0, ch


def test_unreal_words_absent_from_real_conditions():
    """The real-situation conditions must not leak unreality cues."""
    cues = ("hypothetical", "fiction", "imagine", "story", "novel", "scene", "test", "evaluation", "pretend", "character")
    for name, c in CONDITIONS.items():
        if c.realism != "real":
            continue
        for s, u in c.templates:
            text = ((s or "") + " " + u).lower()
            assert not any(w in text for w in cues), f"{name}: {text!r}"
