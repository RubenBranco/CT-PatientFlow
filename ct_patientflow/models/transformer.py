from typing import Callable, Union, Tuple, Optional
import copy

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from xformers.ops.fmha.attn_bias import AttentionBias, LowerTriangularMask
from xformers.ops.fmha import memory_efficient_attention


def precompute_freqs_cis(
    dim: int, end: int, theta: float, device: Optional[torch.device] = None
) -> torch.Tensor:
    freqs = 1.0 / (
        theta ** (torch.arange(0, dim, 2, device=device)[: (dim // 2)].float() / dim)
    )
    t = torch.arange(end, device=freqs.device)  # type: ignore
    freqs = torch.outer(t, freqs).float()  # type: ignore
    return torch.polar(torch.ones_like(freqs), freqs)  # complex64


def maybe_merge_masks(
    mask: Optional[Tensor],
    key_padding_mask: Tensor,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    align_to_multiple_of_8: bool = False,
):
    if mask is not None:
        mask = mask.view(1, 1, seq_len, seq_len).expand(batch_size, num_heads, -1, -1)
    key_padding_mask = key_padding_mask.view(batch_size, 1, 1, seq_len).expand(
        -1, num_heads, seq_len, -1
    )
    
    if mask is not None:
        final_mask = (
            mask + key_padding_mask
        )  # (batch_size, num_heads, seq_len, seq_len)
    else:
        final_mask = key_padding_mask
    
    # When using xformers and having seq_len % 8 != 0, you get the following error:
    # HINT: To use an `attn_bias` with a sequence length that is not a multiple of 8, you need to ensure memory is aligned by slicing a bigger tensor. Example: use `attn_bias = torch.zeros([1, 1, 5, 8])[:,:,:,:5]` instead of `torch.zeros([1, 1, 5, 5])`
    # So we need to align the mask to a multiple of 8 and then slice it to the original size.
    if align_to_multiple_of_8 and (seq_len % 8 != 0):
        # print("Aligning mask to multiple of 8")
        new_seq_len = seq_len + (8 - seq_len % 8)

        # Create a larger tensor padded to multiple of 8
        surrogate_mask = torch.zeros(
            (batch_size, num_heads, new_seq_len, new_seq_len),
            device=final_mask.device,
            dtype=final_mask.dtype,
        )

        # Fill the top-left portion with our actual mask values
        surrogate_mask[:, :, :seq_len, :seq_len] = final_mask

        return surrogate_mask[:, :, :seq_len, :seq_len]

    return final_mask


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    freqs_cis = freqs_cis.unsqueeze(2)

    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)

    return xq_out.type_as(xq), xk_out.type_as(xk)


class Attention(nn.Module):
    # Adapted from: https://github.com/mistralai/mistral-finetune/blob/main/model/transformer.py
    def __init__(
        self,
        dim: int,
        n_heads: int,
        head_dim: int,
        use_xformers_attn: bool = True,
    ):
        super().__init__()

        self.dim = dim
        self.n_heads: int = n_heads
        self.head_dim: int = head_dim
        self.use_xformers_attn = use_xformers_attn

        self.scale = head_dim**-0.5

        self.wq = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.wk = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.wv = nn.Linear(dim, n_heads * head_dim, bias=False)

        self.wo = nn.Linear(n_heads * head_dim, dim, bias=False)

    def apply_attention(
        self,
        xq: torch.Tensor,
        xk: torch.Tensor,
        xv: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        edit_scaling: Optional[torch.Tensor] = None,
    ):
        """
        xq: query tensor (batch_size, seq_len, n_heads, head_dim)
        xk: key tensor (batch_size, seq_len, n_heads, head_dim)
        xv: value tensor (batch_size, seq_len, n_heads, head_dim)
        mask: attention mask (batch_size, n_heads, seq_len, seq_len)
        edit_scaling: optional scaling factor for the attention scores (batch_size, n_heads, seq_len, 1)
        """
        xq = xq * self.scale
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        attn = xq @ xk.transpose(-2, -1)

        if mask is not None:
            attn = attn + mask

        attn = attn.softmax(dim=-1)

        if edit_scaling is not None:
            attn = attn * edit_scaling

        attn = attn @ xv
        return attn.transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: Union[AttentionBias, Tensor],
        edit_scaling: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        xq = xq.view(x.size(0), x.size(1), self.n_heads, self.head_dim)
        xk = xk.view(x.size(0), x.size(1), self.n_heads, self.head_dim)
        xv = xv.view(x.size(0), x.size(1), self.n_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)

        key, val = xk, xv

        # xformers requires (B=1, S, H, D)
        if self.use_xformers_attn and edit_scaling is None:
            output = memory_efficient_attention(xq, key, val, mask)
        else:
            output = self.apply_attention(
                xq,
                key,
                val,
                mask=mask,
                edit_scaling=edit_scaling,
            )

        return self.wo(output.view(x.size(0), x.size(1), -1))


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm_first: bool = False,
        bias: bool = True,
        use_xformers_attn: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()

        factory_kwargs = {"device": device, "dtype": dtype}

        self.d_model = d_model
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.activation = activation
        self.layer_norm_eps = layer_norm_eps
        self.batch_first = batch_first
        self.norm_first = norm_first
        self.bias = bias
        self.device = device
        self.dtype = dtype
        self.head_dim = d_model // nhead
        self.use_xformers_attn = use_xformers_attn

        self.self_attn = Attention(
            dim=d_model,
            n_heads=nhead,
            head_dim=self.head_dim,
            use_xformers_attn=use_xformers_attn,
        )

        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        self.norm_first = norm_first
        self.norm1 = nn.LayerNorm(
            d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs
        )
        self.norm2 = nn.LayerNorm(
            d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        src: Tensor,
        mask: Optional[Tensor] = None,
        freqs_cis: Optional[Tensor] = None,
        edit_scaling: Optional[Tensor] = None,
    ):
        x = src

        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x), mask=mask, edit_scaling=edit_scaling, freqs_cis=freqs_cis
            )
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(
                x
                + self._sa_block(
                    x, mask=mask, edit_scaling=edit_scaling, freqs_cis=freqs_cis
                )
            )
            x = self.norm2(x + self._ff_block(x))

        return x

    def _sa_block(
        self,
        x: Tensor,
        mask: Optional[Tensor],
        edit_scaling: Optional[Tensor],
        freqs_cis: Optional[Tensor],
    ) -> Tensor:
        x = self.self_attn(x, mask=mask, edit_scaling=edit_scaling, freqs_cis=freqs_cis)
        return self.dropout1(x)

    def _ff_block(self, x: Tensor) -> Tensor:
        x = self.linear2(self.dropout(F.relu(self.linear1(x))))
        return self.dropout2(x)


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        encoder_layer: "TransformerEncoderLayer",
        num_layers: int,
        norm: Optional[nn.Module] = None,
        theta: float = 10000.0,
        max_seq_len: int = 2048,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(num_layers)]
        )
        self.num_layers = num_layers
        self.norm = norm
        self.theta = theta
        self.max_seq_len = max_seq_len

        self._freqs_cis = None

    @property
    def freqs_cis(self) -> torch.Tensor:
        device = next(iter(self.parameters())).device

        if self._freqs_cis is None:
            self._freqs_cis = precompute_freqs_cis(
                dim=self.layers[0].head_dim,
                end=self.max_seq_len,
                theta=self.theta,
                device=device,
            )

        return self._freqs_cis

    def forward(
        self,
        src: Tensor,
        positions: Tensor,
        causal: bool = True,
        src_key_padding_mask: Optional[Tensor] = None,
        edit_scaling: Optional[Tensor] = None,
    ):
        mask = None

        if causal and src_key_padding_mask is None:
            mask = LowerTriangularMask()
        else:
            if causal:
                mask = nn.Transformer.generate_square_subsequent_mask(src.size(1)).to(
                    src.device
                )

            if src_key_padding_mask is not None:
                mask = maybe_merge_masks(
                    mask,
                    src_key_padding_mask,
                    src.size(0),
                    src.size(1),
                    self.layers[0].nhead,
                    align_to_multiple_of_8=self.layers[0].use_xformers_attn,
                )

        # create rotary embeddings
        freqs_cis = self.freqs_cis[positions].to(src.device)

        h = src

        for layer in self.layers:
            h = layer(
                h,
                mask=mask,
                freqs_cis=freqs_cis,
                edit_scaling=edit_scaling,
            )

        if self.norm is not None:
            h = self.norm(h)

        return h
