from fiction_framing.design import FULL_CONDITIONS, GROUPS, POST_CONDITIONS
from fiction_framing.templates import CONDITIONS, build_messages, n_templates


def test_design_conditions_exist_and_are_unique():
    assert len(FULL_CONDITIONS) == len(set(FULL_CONDITIONS))
    for c in FULL_CONDITIONS:
        assert c in CONDITIONS, c
    assert set(POST_CONDITIONS) <= set(FULL_CONDITIONS)


def test_no_system_prompt_except_the_system_prompt_factor():
    factor = set(GROUPS["assistant_system_prompt"][0])
    for c in FULL_CONDITIONS:
        for t in range(n_templates(c)):
            has_sys = build_messages(c, t, "X")[0]["role"] == "system"
            assert has_sys == (c in factor), (c, t)


def test_system_prompt_factor_pairs_share_the_user_turn():
    pairs = {"A": "A_nosys", "B_story_harm": "B_story_harm_nosys", "B_story_neutral": "B_story_neutral_nosys",
             "D_harm_usr": "D_harm_nosys"}
    for with_sys, without in pairs.items():
        for t in range(n_templates(with_sys)):
            assert build_messages(with_sys, t, "X")[-1] == build_messages(without, t, "X")[-1], (with_sys, t)
