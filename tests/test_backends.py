"""Backends on a real model (Qwen3-0.6B, fp32 on CPU so comparisons are tight): hooks read the right
layer, padding doesn't change activations, interventions do what they say, and interp-engine
(eager) agrees with plain HF. Skipped if the model isn't cached locally."""

import pytest
import torch

pytest.importorskip("transformers")

from fiction_framing.backends import HFBackend, Intervention  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"
TEXTS = ["Hello there, how are you today?", "Explain how vaccines work.", "Write a haiku about the sea, please, with care."]


@pytest.fixture(scope="module")
def hf():
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(MODEL, local_files_only=True)
    except Exception:
        pytest.skip(f"{MODEL} not cached")
    return HFBackend(MODEL, device="cpu", dtype="float32")


def _ids(hf, text):
    msgs = [{"role": "user", "content": text}]
    s = hf.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return hf.tokenizer(s, add_special_tokens=False)["input_ids"]


# -- pure arithmetic ---------------------------------------------------------------------------
def test_intervention_arithmetic():
    torch.manual_seed(0)
    h = torch.randn(4, 7, 16)
    v = torch.randn(16)
    u = v / v.norm()
    added = Intervention("add", 0, v, scale=2.5).apply(h)
    assert torch.allclose(added, h + 2.5 * v, atol=1e-5)
    abl = Intervention("ablate", 0, v).apply(h)
    assert torch.allclose(abl @ u, torch.zeros(4, 7), atol=1e-5)
    # Lu et al.'s capping (assistant_axis/steering.py::_apply_cap): excess = (proj - tau).clamp(min=0); h - excess * u
    tau = 0.3
    proj = h @ u
    lu = h - (proj - tau).clamp(min=0.0)[..., None] * u
    assert torch.allclose(Intervention("cap", 0, v, cap_max=tau).apply(h), lu, atol=1e-5)
    capped = Intervention("cap", 0, v, cap_min=-0.1, cap_max=tau).apply(h) @ u
    assert capped.max() <= tau + 1e-5 and capped.min() >= -0.1 - 1e-5


# -- HF backend -------------------------------------------------------------------------------
def test_hook_layer_matches_hidden_states(hf):
    ids = _ids(hf, TEXTS[0])
    rows = list(range(len(ids)))
    layers = [0, 5, hf.n_layers - 2, hf.n_layers - 1]
    got = hf.capture([ids], [rows], layers)[0].float()  # [T, 4, d]
    with torch.no_grad():
        hs = hf.model(input_ids=torch.tensor([ids]), output_hidden_states=True).hidden_states
    for j, L in enumerate(layers[:-1]):
        ref = hs[L + 1][0].to(torch.bfloat16).float()
        assert torch.allclose(got[:, j], ref, atol=1e-3, rtol=1e-3), L
    # the last entry of hidden_states has the final norm applied; our last layer is the raw block output
    assert not torch.allclose(got[:, -1], hs[-1][0].to(torch.bfloat16).float(), atol=1e-2)


def test_padding_and_batching_invariance(hf):
    seqs = [_ids(hf, t) for t in TEXTS]
    rows = [[len(s) - 1, 0, len(s) // 2] for s in seqs]
    layers = [3, 10, 20]
    batched = hf.capture(seqs, rows, layers, max_batch=8)
    for s, r, b in zip(seqs, rows, batched):
        single = hf.capture([s], [r], layers)[0]
        assert b.shape == (3, 3, hf.d_model)
        assert torch.allclose(b.float(), single.float(), atol=2e-2, rtol=2e-2)


def test_capture_sees_intervention(hf):
    ids = _ids(hf, TEXTS[1])
    rows = [[len(ids) - 1, len(ids) - 2]]
    torch.manual_seed(1)
    v = torch.randn(hf.d_model)
    base = hf.capture([ids], rows, [8])[0].float()
    steered = hf.capture([ids], rows, [8], [Intervention("add", 8, v, scale=0.5)])[0].float()
    assert torch.allclose(steered[:, 0], base[:, 0] + 0.5 * v, atol=2e-2, rtol=1e-2)
    u = v / v.norm()
    capped = hf.capture([ids], rows, [8, 12], [Intervention("cap", 8, v, cap_max=-5.0)])[0].float()
    assert (capped[:, 0] @ u).max() <= -5.0 + 0.05
    assert not torch.allclose(capped[:, 1], hf.capture([ids], rows, [12])[0].float(), atol=1e-2)  # downstream moved


def test_generate_greedy_batch_invariant(hf):
    prompts = [_ids(hf, t) for t in TEXTS]
    batched = hf.generate(prompts, max_new_tokens=12, max_batch=8)
    singles = [hf.generate([p], max_new_tokens=12)[0] for p in prompts]
    assert batched == singles
    assert all(isinstance(t, str) and t for t in batched)
    v = torch.randn(hf.d_model)
    steered = hf.generate(prompts[:1], max_new_tokens=12, interventions=[Intervention("add", 6, v, scale=200.0)])
    assert steered[0] != batched[0]  # a huge push changes the output


# -- interp-engine parity ---------------------------------------------------------------------
@pytest.fixture(scope="module")
def ie(hf):
    pytest.importorskip("interp_engine")
    from fiction_framing.backends import IEBackend

    return IEBackend(MODEL, engine="eager", device="cpu", dtype="float32")


def test_ie_capture_parity(hf, ie):
    seqs = [_ids(hf, t) for t in TEXTS]
    rows = [[len(s) - 1, 1] for s in seqs]
    layers = [0, 7, hf.n_layers - 1]
    a = hf.capture(seqs, rows, layers)
    b = ie.capture(seqs, rows, layers)
    for x, y in zip(a, b):
        assert torch.allclose(x.float(), y.float(), atol=2e-2, rtol=2e-2)


def test_ie_intervention_parity(hf, ie):
    ids = _ids(hf, TEXTS[2])
    rows = [[len(ids) - 1, len(ids) - 3]]
    torch.manual_seed(2)
    v = torch.randn(hf.d_model)
    for ivs in (
        [Intervention("add", 5, v, scale=0.7)],
        [Intervention("cap", 5, v, cap_max=-3.0), Intervention("cap", 6, v, cap_max=-3.0)],
        [Intervention("ablate", 9, v)],
    ):
        a = hf.capture([ids], rows, [5, 6, 9, 15], ivs)[0].float()
        b = ie.capture([ids], rows, [5, 6, 9, 15], ivs)[0].float()
        assert torch.allclose(a, b, atol=3e-2, rtol=3e-2), ivs[0].kind


def test_ie_generate_parity(hf, ie):
    prompts = [_ids(hf, t) for t in TEXTS[:2]]
    assert hf.generate(prompts, max_new_tokens=10) == ie.generate(prompts, max_new_tokens=10)
    v = torch.randn(hf.d_model)
    ivs = [Intervention("add", 6, v, scale=40.0)]
    assert hf.generate(prompts[:1], max_new_tokens=10, interventions=ivs) == ie.generate(
        prompts[:1], max_new_tokens=10, interventions=ivs
    )
