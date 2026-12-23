import json

import pandas as pd
import torch

from primol.llm_cache import aggregate_passes, build_directional_prompt, parse_causalities
from primol.losses import InfoNCELoss, scheduled_alpha


def test_infonce_loss_and_gradients():
    loss_fn = InfoNCELoss(temperature=0.5)
    anchors = torch.randn(4, 16, requires_grad=True)
    pos = torch.randn(4, 2, 16, requires_grad=True)
    neg = torch.randn(4, 3, 16, requires_grad=True)
    pos_mask = torch.tensor([[1, 1], [1, 0], [1, 1], [0, 0]], dtype=torch.bool)
    neg_mask = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 1, 0]], dtype=torch.bool)

    loss = loss_fn(anchors, pos, neg, pos_mask, neg_mask)
    assert torch.isfinite(loss)
    assert loss.item() > 0
    loss.backward()
    assert anchors.grad is not None
    assert torch.all(anchors.grad[3] == 0)


def test_scheduled_alpha_modes():
    assert scheduled_alpha(0, 100, 20.0, "constant", warm_start_epochs=0) == 20.0
    assert scheduled_alpha(10, 100, 20.0, "constant", warm_start_epochs=25) == 0.0
    assert scheduled_alpha(25, 100, 20.0, "constant", warm_start_epochs=25) == 20.0
    assert scheduled_alpha(25, 100, 20.0, "linear_ramp", warm_start_epochs=25, ramp_epochs=20) == 0.0
    assert scheduled_alpha(35, 100, 20.0, "linear_ramp", warm_start_epochs=25, ramp_epochs=20) == 10.0
    assert scheduled_alpha(50, 100, 20.0, "linear_ramp", warm_start_epochs=25, ramp_epochs=20) == 20.0
    assert scheduled_alpha(100, 100, 20.0, "cosine_decay", warm_start_epochs=25) == 0.0


def test_directional_prompt_is_label_blind():
    sys_p, usr_p = build_directional_prompt(
        "c1ccccc1O", ["c1ccccc1", "CO"], "Blood-brain barrier penetration", "BBB benchmark"
    )
    assert "causalities" in sys_p
    assert "Molecule SMILES: c1ccccc1O" in usr_p
    assert 'Candidate Substructure SMILES List: ["c1ccccc1", "CO"]' in usr_p
    assert "ground truth" not in usr_p.lower()


def test_parse_causalities():
    assert parse_causalities('{"causalities": [1, -1, 0]}', 3) == [1, -1, 0]
    assert parse_causalities('Here is JSON:\n```json\n{"causalities": [-1, 1]}\n```', 2) == [-1, 1]
    assert parse_causalities('{"causalities": [1, 2]}', 2) is None
    assert parse_causalities('{"causalities": [1]}', 2) is None


def test_aggregate_passes_directional_flip(tmp_path):
    calls = tmp_path / "calls.jsonl"
    records = [
        {"smiles": "M1", "pass_idx": 1, "ok": True, "causalities": [1, -1, 1]},
        {"smiles": "M1", "pass_idx": 2, "ok": True, "causalities": [1, -1, -1]},
        {"smiles": "M1", "pass_idx": 3, "ok": True, "causalities": [1, -1, 1]},
        {"smiles": "M0", "pass_idx": 1, "ok": True, "causalities": [1, -1]},
        {"smiles": "M0", "pass_idx": 2, "ok": True, "causalities": [1, -1]},
        {"smiles": "M0", "pass_idx": 3, "ok": True, "causalities": [1, -1]},
    ]
    with open(calls, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")

    df = pd.DataFrame({"SMILES": ["M1", "M0"], "Y": [1, 0]})
    frags = {"M1": ["A", "B", "C"], "M0": ["A", "B"]}
    all_ent, paired, stats = aggregate_passes(calls, df, frags, required_passes=3, directional_flip=True)

    assert all_ent["M1"]["plausibility"] == [1, -1, 0]
    assert all_ent["M0"]["plausibility"] == [-1, 1]
    assert set(paired.keys()) == {"M1", "M0"}
    assert stats["n_paired"] == 2
