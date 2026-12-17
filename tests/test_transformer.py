"""The attention layer without xformers (the path taken with ``use_xformers_attn=False``
or an attention scaling)."""

import torch

from ct_patientflow.models.transformer import Attention, precompute_freqs_cis


def test_attention_without_xformers_matches_softmax_attention():
    torch.manual_seed(0)
    batch, seq, heads, head_dim, dim = 3, 7, 2, 4, 8
    layer = Attention(
        dim=dim, n_heads=heads, head_dim=head_dim, use_xformers_attn=False
    )
    x = torch.randn(batch, seq, dim)
    freqs = precompute_freqs_cis(head_dim, seq, 10000.0)
    mask = torch.triu(torch.full((seq, seq), float("-inf")), diagonal=1)
    mask = mask.expand(batch, heads, seq, seq)

    out = layer(x, freqs, mask)

    q = layer.wq(x).view(batch, seq, heads, head_dim)
    k = layer.wk(x).view(batch, seq, heads, head_dim)
    v = layer.wv(x).view(batch, seq, heads, head_dim)
    from ct_patientflow.models.transformer import apply_rotary_emb

    q, k = apply_rotary_emb(q, k, freqs_cis=freqs)
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * head_dim**-0.5 + mask
    expected = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v)
    assert out.shape == (batch, seq, dim)
    torch.testing.assert_close(out, layer.wo(expected.reshape(batch, seq, dim)))
