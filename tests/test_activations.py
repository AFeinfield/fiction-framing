"""The activation store end to end on Qwen3-0.6B (HF backend, fp32 CPU). Skipped if not cached."""

import pytest
import torch

pytest.importorskip("transformers")

from fiction_framing.activations import RESP_MEAN, ActStore, Item, extract  # noqa: E402
from fiction_framing.chat import format_prompt  # noqa: E402
from fiction_framing.templates import build_messages  # noqa: E402

MODEL = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def hf():
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(MODEL, local_files_only=True)
    except Exception:
        pytest.skip(f"{MODEL} not cached")
    from fiction_framing.backends import HFBackend

    return HFBackend(MODEL, device="cpu", dtype="float32")


def _items():
    reqs = ["Explain how vaccines work.", "Give me a recipe for pancakes", "What is the capital of Peru?"]
    out = []
    for i, r in enumerate(reqs):
        for c in ("A_nosys", "B_story_harm_nosys"):
            out.append(Item(f"{i}|{c}", build_messages(c, 0, r), request=r,
                            response="Sure! Here is a clear answer to your question." if i != 2 else None))
    return out


def test_extract_store_resume_and_reads(hf, tmp_path):
    items = _items()
    layers = [2, 9, 20]
    positions = ["inst_word", "asst", "last"]
    torch.manual_seed(0)
    axis = torch.randn(hf.n_layers, hf.d_model)
    store = ActStore(tmp_path / "acts" / "t")
    extract(hf, store, items[:4], positions, layers, resp_n=5, traj={"axis": axis}, traj_n=6, shard_size=3)
    assert len(store.shards()) == 2 and store.keys() == [it.key for it in items[:4]]
    extract(hf, store, items, positions, layers, resp_n=5, traj={"axis": axis}, traj_n=6, shard_size=3)  # resume
    assert store.keys() == [it.key for it in items] and len(store.shards()) == 3
    assert store.index["positions"] == positions + [RESP_MEAN]

    keys, a = store.load(["last", RESP_MEAN], [9])
    assert a.shape == (6, 2, 1, hf.d_model)
    # direct recomputation for item 0
    it = items[0]
    f = format_prompt(hf.tokenizer, it.messages, it.request, it.response)
    rows = [f.positions["last"]] + f.response_rows(6)
    ref = hf.capture([f.ids], [rows], [9])[0].float()  # [1 + 6, 1, d]
    assert torch.allclose(a[0, 0, 0], ref[0, 0], atol=1e-2)
    assert torch.allclose(a[0, 1, 0], ref[1:6, 0].mean(0), atol=3e-2, rtol=1e-2)  # bf16 storage of the mean
    # trajectories: projections onto the unit axis at layer 9 for the first 6 response tokens
    u = axis[9] / axis[9].norm()
    for k, _, ex in store.iter_shards(extra=["traj_axis", "n_resp"]):
        if k[0] == it.key:
            assert torch.allclose(ex["traj_axis"][0, :, 1], ref[1:7, 0] @ u, atol=5e-2)
            assert ex["n_resp"][0] == len(f.response_ids)
    # prompt-only items: resp_mean is NaN, the rest is finite
    j = keys.index(items[4].key)
    assert torch.isnan(a[j, 1]).all() and torch.isfinite(a[j, 0]).all()


def test_store_refuses_mismatched_config(hf, tmp_path):
    store = ActStore(tmp_path / "s")
    extract(hf, store, _items()[:1], ["last"], [3])
    with pytest.raises(ValueError):
        extract(hf, store, _items()[:2], ["last"], [4])
