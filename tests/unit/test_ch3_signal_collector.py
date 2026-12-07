"""Unit tests for ReadOnlySignalCollector and exact checkpoint attention signals."""
import math
import pytest

torch = pytest.importorskip("torch")

from state_inference.signals.collector import compute_exact_checkpoint_attn_signals


def test_exact_checkpoint_attn_signals_matches_naive_full_matrix():
    torch.manual_seed(0)
    bsz, n_q, n_kv, seq_len, head_dim = 1, 4, 2, 80, 16
    q = torch.randn(bsz, n_q, seq_len, head_dim)
    k = torch.randn(bsz, n_kv, seq_len, head_dim)
    v = torch.randn(bsz, n_kv, seq_len, head_dim)
    scaling = 1.0 / math.sqrt(head_dim)
    ckpts = [15, 47, 79]

    got = compute_exact_checkpoint_attn_signals(
        q, k, v, ckpts, scaling=scaling, kv_norm_window=16, cache_block_size=16, exclude_recent_blocks=1
    )
    assert len(got) == 3

    # Naive full-matrix causal attention verification for each checkpoint
    k_rep = k.repeat_interleave(n_q // n_kv, dim=1)
    scores = torch.matmul(q, k_rep.transpose(-1, -2)) * scaling
    mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)

    for idx, pos in enumerate(ckpts):
        p_row = probs[0, :, pos, : pos + 1]
        raw_ent = -(p_row * torch.log(p_row.clamp_min(1e-9))).sum(dim=-1)
        norm_ent = raw_ent / math.log(max(pos + 1, 2))
        assert math.isclose(got[idx]["attn_entropy_mean"], float(norm_ent.mean().item()), rel_tol=1e-5, abs_tol=1e-5)
        assert math.isclose(got[idx]["attn_entropy_min"], float(norm_ent.min().item()), rel_tol=1e-5, abs_tol=1e-5)
        assert math.isclose(got[idx]["attn_entropy_max"], float(norm_ent.max().item()), rel_tol=1e-5, abs_tol=1e-5)

    # First checkpoint pos=15 is in block 0 -> no eligible history blocks -> cache_sim_max == 0.0
    assert got[0]["cache_sim_max"] == 0.0
    # Later checkpoints have eligible history blocks -> finite cosine in [-1, 1]
    assert -1.0 <= got[2]["cache_sim_max"] <= 1.0
    assert got[1]["k_norm_rel"] > 0.0 and got[1]["v_norm_rel"] > 0.0
