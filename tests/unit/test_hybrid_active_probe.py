"""Unit tests for Channel 2 HybridActiveKVProbe: gradients, zero perturbation, KV isolation, causality."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import LlamaConfig, LlamaForCausalLM
from state_inference.kv_probe.hybrid_active_probe import HybridActiveKVProbe


def _tiny_llama():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        attn_implementation="sdpa",
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def test_hybrid_active_probe_zero_perturbation_isolation_and_causality():
    model = _tiny_llama()
    input_ids = torch.tensor([[1, 5, 9, 12, 3, 7, 15, 2, 8, 11]], dtype=torch.long)

    # 1. Baseline logits BEFORE attaching Channel 2 probe
    with torch.no_grad():
        base_logits = model(input_ids=input_ids, use_cache=False).logits.clone()

    # Attach only to sparse anchor layers [1, 3] (simulating hybrid architecture!)
    probe = HybridActiveKVProbe(model, rank=4, alpha=8.0, head_dims=(16, 8), full_attn_layers=[1, 3])
    assert all(not p.requires_grad for p in model.parameters() if p not in set(probe.trainable_parameters()))
    assert probe.trainable_param_count() > 0

    # 2. Capture frozen KV and train 1 step so LoRA B becomes NON-ZERO
    frozen_kv = probe.capture_full_attn_kv(input_ids)
    k1_before = frozen_kv.kv_by_layer[1][0].clone()
    v3_before = frozen_kv.kv_by_layer[3][1].clone()

    opt = torch.optim.AdamW(probe.trainable_parameters(), lr=1e-2)
    logits = probe.forward_from_kv(frozen_kv, prefix_lengths=[4, 7, 10])
    assert logits.shape == (3,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0.0, 1.0, 1.0]))
    loss.backward()

    # Verify gradients flow to probe embedding, LoRA A/B, and head
    assert probe.probe_embedding.grad is not None and probe.probe_embedding.grad.abs().sum().item() > 0
    assert any(m.lora_b.grad is not None and m.lora_b.grad.abs().sum().item() > 0 for m in probe._lora_modules)
    opt.step()
    # Ensure LoRA B is now genuinely non-zero
    assert any(m.lora_b.abs().sum().item() > 0 for m in probe._lora_modules)

    # 3. Verify read-only KV isolation (frozen_kv tensors untouched)
    assert torch.equal(frozen_kv.kv_by_layer[1][0], k1_before)
    assert torch.equal(frozen_kv.kv_by_layer[3][1], v3_before)

    # 4. Verify BIT-EXACT ZERO PERTURBATION to main model logits EVEN AFTER non-zero LoRA update!
    with torch.no_grad():
        after_logits = model(input_ids=input_ids, use_cache=False).logits
    assert float((base_logits - after_logits).abs().max().item()) == 0.0

    # 5. Verify strict prefix causality: mutating future positions >= 4 must NOT change checkpoint pos=4 score!
    probe.eval()
    with torch.no_grad():
        score_orig = probe.forward_from_kv(frozen_kv, prefix_lengths=[4, 8])
        kv_mut = {}
        for l_idx, (k, v) in frozen_kv.kv_by_layer.items():
            km, vm = k.clone(), v.clone()
            km[:, :, 4:, :] = 99.0
            vm[:, :, 4:, :] = -99.0
            kv_mut[l_idx] = (km, vm)
        from state_inference.kv_probe.hybrid_active_probe import FrozenFullAttnKV

        score_mut = probe.forward_from_kv(FrozenFullAttnKV(kv_mut, frozen_kv.seq_len), prefix_lengths=[4, 8])
    assert float((score_orig[0] - score_mut[0]).abs().item()) == 0.0
    assert float((score_orig[1] - score_mut[1]).abs().item()) > 1e-4
