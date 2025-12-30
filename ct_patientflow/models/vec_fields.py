from typing import Literal, Optional

import numpy as np
import torch
from torch import Tensor, nn

from ct_patientflow.models.transformer import TransformerEncoder, TransformerEncoderLayer


class PositionalEncodingCustomPositions(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_pos: int = 50):
        super().__init__()
        if dropout > 0.0:
            self.dropout = nn.Dropout(p=dropout)
        else:
            self.dropout = nn.Identity()

        self.d_model = d_model

        # Pre-compute div_term for efficiency
        self.div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(np.log(10000.0) / d_model)
        )

    def forward(self, pos: Tensor) -> Tensor:
        """
        Args:
            x: Tensor of shape (batch_size, seq_len, d_model)
            pos: Tensor of shape (batch_size, seq_len) containing position indices

        Returns:
            Positional encoding of shape (batch_size, seq_len, d_model)
        """
        batch_size, seq_len = pos.shape
        device = pos.device

        # Reshape pos to (batch_size, seq_len, 1) for broadcasting
        pos_reshaped = pos.unsqueeze(-1)

        # Create indices for even and odd dimensions
        even_idx = torch.arange(0, self.d_model, 2, device=device)
        odd_idx = torch.arange(1, self.d_model, 2, device=device)

        # Move div_term to the correct device
        div_term = self.div_term.to(device)

        # Initialize pe tensor
        pe = torch.zeros(batch_size, seq_len, self.d_model, device=device)

        # Compute positional encodings in a vectorized way
        pe[:, :, even_idx] = torch.sin(pos_reshaped * div_term)
        pe[:, :, odd_idx] = torch.cos(pos_reshaped * div_term)

        return self.dropout(pe)


class MLP(nn.Module):
    def __init__(
        self,
        dim: int,
        embedding_layer: Optional[nn.Module] = None,
        events_dim: Optional[int] = None,
        out_dim: Optional[int] = None,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
        time_varying: bool = False,
        pooling: Literal["mean", "attn"] = "attn",
        mha_pooling_layers: int = 2,
        project_after_pooling: bool = True,
        event_padding_cls: Optional[int] = None,
        dropout_rate: float = 0.05,
    ):
        super().__init__()

        self.dim = dim
        self.embedding_layer = embedding_layer
        self.events_dim = events_dim
        self.out_dim = out_dim or dim
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        self.time_varying = time_varying
        self.pooling = pooling
        self.project_after_pooling = project_after_pooling
        self.event_padding_cls = event_padding_cls

        if self.events_dim is not None:
            self.positional_encoding = PositionalEncodingCustomPositions(events_dim)

        if self.pooling == "attn" and self.events_dim is not None:
            self.mha = nn.MultiheadAttention(
                events_dim,
                num_heads=mha_pooling_layers,
                batch_first=True,
            )

        if project_after_pooling:
            # Simplified projection
            self.project_after_pooling_layer = nn.Linear(events_dim, events_dim)
        else:
            self.project_after_pooling_layer = nn.Identity()

        combined_dim = (
            dim
            + (1 if time_varying else 0)
            + (events_dim if events_dim is not None else 0)
        )

        # Build network layers
        layers = []

        # Input layer
        layers.extend(
            [
                nn.Linear(combined_dim, hidden_dim),
                nn.SiLU(),  # Keep SELU from original
                nn.LayerNorm(hidden_dim),
            ]
        )

        # Hidden layers - FIX: properly append LayerNorm to layers
        for _ in range(num_hidden_layers):
            layers.extend(
                [
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.LayerNorm(hidden_dim),  # Now properly added to layers
                ]
            )

        # Optional dropout before final layer
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))

        # Output layer
        layers.append(nn.Linear(hidden_dim, self.out_dim))

        self.layer_norm_attn = nn.LayerNorm(events_dim)
        self.layer_norm_cat = nn.LayerNorm(combined_dim)

        self.net = nn.Sequential(*layers)

    def forward(
        self, x, events: Optional[Tensor] = None, events_idx: Optional[Tensor] = None,
    ):
        if events is not None:
            attn_mask = (events != self.event_padding_cls).float()
            events = self.embedding_layer(events)
            events_pos = self.positional_encoding(events_idx)
            events = events + events_pos

            if self.pooling == "attn":
                events_attn, _ = self.mha(
                    query=events,
                    key=events,
                    value=events,
                    key_padding_mask=(1 - attn_mask).bool(),
                )
                # Simple residual connection
                events = events + events_attn
                events = self.layer_norm_attn(events)

            # Masked mean pooling
            expanded_attn_mask = attn_mask.unsqueeze(-1)
            events = events * expanded_attn_mask
            events = events.sum(dim=1) / expanded_attn_mask.sum(dim=1).clamp(min=1)

            # Project after pooling
            events = self.project_after_pooling_layer(events)

            # Combine with input vector
            x = torch.cat([x, events], dim=-1)
            x = self.layer_norm_cat(x)
        else:
            x = torch.cat([x, torch.zeros((x.size(0), self.events_dim)).type_as(x)], dim=-1)
            x = self.layer_norm_cat(x)

        return self.net(x)


class UnconditionedMLP(nn.Module):
    def __init__(
        self,
        dim: int,
        out_dim: Optional[int] = None,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
        time_varying: bool = False,
        dropout_rate: float = 0.05,
    ):
        super().__init__()

        self.dim = dim
        self.out_dim = out_dim or dim
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        self.time_varying = time_varying


        combined_dim = (
            dim
            + (1 if time_varying else 0)
        )

        # Build network layers
        layers = []

        # Input layer
        layers.extend(
            [
                nn.Linear(combined_dim, hidden_dim),
                nn.SiLU(),  # Keep SELU from original
                nn.LayerNorm(hidden_dim),
            ]
        )

        # Hidden layers - FIX: properly append LayerNorm to layers
        for _ in range(num_hidden_layers):
            layers.extend(
                [
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.LayerNorm(hidden_dim),  # Now properly added to layers
                ]
            )

        # Optional dropout before final layer
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))

        # Output layer
        layers.append(nn.Linear(hidden_dim, self.out_dim))

        self.net = nn.Sequential(*layers)

    def forward(
        self, x
    ):
        return self.net(x)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 50):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        return self.pe[:, : x.size(1)]


class TransformerVecField(nn.Module):
    def __init__(
        self,
        input_dim: int,
        transformer_encoder_n_heads: int,
        transformer_encoder_dim_forward: int,
        transformer_encoding_n_layers: int,
        learned_pe: bool = False,
        learned_time_embedding: bool = False,
        time_embedding_size: int = 32,
        causal: bool = True,
        embedding_layer: Optional[nn.Module] = None,
        events_dim: Optional[int] = None,
        events_padding_cls: Optional[int] = None,
        use_xformers_attn: bool = True,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.transformer_encoder_n_heads = transformer_encoder_n_heads
        self.transformer_encoder_dim_forward = transformer_encoder_dim_forward
        self.transformer_encoding_n_layers = transformer_encoding_n_layers
        self.learned_pe = learned_pe
        self.learned_time_embedding = learned_time_embedding
        self.time_embedding_size = time_embedding_size
        self.causal = causal
        self.embedding_layer = embedding_layer
        self.events_dim = events_dim
        self.events_padding_cls = events_padding_cls
        self.use_xformers_attn = use_xformers_attn
        self.dropout = nn.Dropout(0.1)

        self.events_embedding = embedding_layer

        if learned_time_embedding:
            self.flow_time_embedder = nn.Sequential(
                nn.Linear(1, time_embedding_size),
                nn.SiLU(),
                nn.Linear(time_embedding_size, time_embedding_size),
            )

        if learned_pe:
            self.pe = nn.Sequential(
                nn.Linear(1, time_embedding_size),
                nn.SiLU(),
                nn.Linear(time_embedding_size, time_embedding_size),
            )
        else:
            self.pe = PositionalEncoding(input_dim)

        self.events_pe = PositionalEncodingCustomPositions(events_dim)

        self.transformer_encoder = TransformerEncoder(
            TransformerEncoderLayer(
                d_model=input_dim,
                nhead=transformer_encoder_n_heads,
                dim_feedforward=transformer_encoder_dim_forward,
                use_xformers_attn=self.use_xformers_attn,
            ),
            num_layers=transformer_encoding_n_layers,
            max_seq_len=1000,
        )
        self.layer_norm_1 = nn.LayerNorm(input_dim)
        self.transformer_proj = nn.Linear(input_dim + time_embedding_size, input_dim)

        self.fc_output = nn.Linear(input_dim, input_dim)

    @staticmethod
    def get_sinusoidal_time_embedding(t: Tensor, embedding_dim: int) -> Tensor:
        half_dim = embedding_dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim) * -emb).type_as(t)
        emb = t.unsqueeze(1) * emb
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    def forward(
        self,
        t: Tensor,
        x: Tensor,
        conditional_static: Tensor,
        events: Optional[Tensor] = None,
        events_idx: Optional[Tensor] = None,
        seq_sizes: Optional[Tensor] = None,
        null_vector_event_size: Optional[int] = None,
    ) -> Tensor:
        if not t.ndim:
            t = t.repeat(x.size(0))
        if self.learned_time_embedding:
            t = self.flow_time_embedder(t.unsqueeze(1))
        else:
            t = self.get_sinusoidal_time_embedding(t, self.time_embedding_size)
        t = t.unsqueeze(1)

        # positional encoding
        if self.learned_pe:
            pe = self.pe(torch.arange(x.size(1)).unsqueeze(1).type_as(x))
            pe = pe.unsqueeze(0).repeat(x.size(0), 1, 1)
        else:
            pe = self.pe(x)
            pe = pe.repeat(x.size(0), 1, 1)

        if events is not None:
            event_attn_mask = events == self.events_padding_cls
            events = self.events_embedding(events)
        else:
            event_attn_mask = torch.zeros((x.size(0), null_vector_event_size)).to(x.device)
            events = torch.zeros((x.size(0), null_vector_event_size, self.events_dim)).type_as(x).long()

        if conditional_static is None:
            conditional_static = torch.zeros(
                (x.size(0), x.size(2))
            ).type_as(x)

        max_len_sequences = x.size(1)

        x = self.dropout(
            torch.concat(
                (
                    events,
                    conditional_static.unsqueeze(1),
                    t,
                    x,
                ),
                dim=1,
            )
        )

        key_padding_mask = torch.zeros((x.size(0), x.size(1))).long().to(x.device)
        key_padding_mask[:, : events.size(1)] = event_attn_mask

        batch_size = x.size(0)
        # Create position indices for each sequence
        pos_indices = (
            torch.arange(max_len_sequences)
            .to(x.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )

        key_padding_mask[:, events.size(1) + 2 :] = pos_indices >= seq_sizes.unsqueeze(
            1
        )
        key_padding_mask = key_padding_mask.float()
        key_padding_mask = key_padding_mask.masked_fill(
            key_padding_mask == 1.0, float("-inf")
        )

        transformer_kwgs = dict(
            causal=self.causal, src_key_padding_mask=key_padding_mask
        )

        x = self.transformer_encoder(
            x,
            torch.concat(
                (
                    events_idx,  # idxs in sequence where events happen
                    torch.zeros((x.size(0), 1)).to(
                        x.device
                    ),  # conditional static happens at time 0 i guess
                    torch.zeros((x.size(0), 1)).to(
                        x.device
                    ),  # ODE time at time 0 i guess
                    torch.arange(max_len_sequences)
                    .repeat(x.size(0), 1)
                    .to(x.device),  # time steps
                ),
                dim=1,
            ).long(),
            **transformer_kwgs,
        )
        x = self.layer_norm_1(x)
        x = self.fc_output(self.dropout(x))

        return x[:, events.size(1) + 2 :, :]


class UnconditionedTransformerVecField(nn.Module):
    def __init__(
        self,
        input_dim: int,
        transformer_encoder_n_heads: int,
        transformer_encoder_dim_forward: int,
        transformer_encoding_n_layers: int,
        learned_pe: bool = False,
        learned_time_embedding: bool = False,
        time_embedding_size: int = 32,
        causal: bool = True,
        use_xformers_attn: bool = True,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.transformer_encoder_n_heads = transformer_encoder_n_heads
        self.transformer_encoder_dim_forward = transformer_encoder_dim_forward
        self.transformer_encoding_n_layers = transformer_encoding_n_layers
        self.learned_pe = learned_pe
        self.learned_time_embedding = learned_time_embedding
        self.time_embedding_size = time_embedding_size
        self.causal = causal
        self.use_xformers_attn = use_xformers_attn
        self.dropout = nn.Dropout(0.1)

        if learned_time_embedding:
            self.flow_time_embedder = nn.Sequential(
                nn.Linear(1, time_embedding_size),
                nn.SiLU(),
                nn.Linear(time_embedding_size, time_embedding_size),
            )

        if learned_pe:
            self.pe = nn.Sequential(
                nn.Linear(1, time_embedding_size),
                nn.SiLU(),
                nn.Linear(time_embedding_size, time_embedding_size),
            )
        else:
            self.pe = PositionalEncoding(input_dim)

        self.transformer_encoder = TransformerEncoder(
            TransformerEncoderLayer(
                d_model=input_dim,
                nhead=transformer_encoder_n_heads,
                dim_feedforward=transformer_encoder_dim_forward,
                use_xformers_attn=self.use_xformers_attn,
            ),
            num_layers=transformer_encoding_n_layers,
            max_seq_len=1000,
        )
        self.layer_norm_1 = nn.LayerNorm(input_dim)
        self.transformer_proj = nn.Linear(input_dim + time_embedding_size, input_dim)

        self.fc_output = nn.Linear(input_dim, input_dim)

    @staticmethod
    def get_sinusoidal_time_embedding(t: Tensor, embedding_dim: int) -> Tensor:
        half_dim = embedding_dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim) * -emb).type_as(t)
        emb = t.unsqueeze(1) * emb
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    def forward(
        self,
        t: Tensor,
        x: Tensor,
        conditional_static: Tensor,
        seq_sizes: Optional[Tensor] = None,
    ) -> Tensor:
        if not t.ndim:
            t = t.repeat(x.size(0))
        if self.learned_time_embedding:
            t = self.flow_time_embedder(t.unsqueeze(1))
        else:
            t = self.get_sinusoidal_time_embedding(t, self.time_embedding_size)
        t = t.unsqueeze(1)

        # positional encoding
        if self.learned_pe:
            pe = self.pe(torch.arange(x.size(1)).unsqueeze(1).type_as(x))
            pe = pe.unsqueeze(0).repeat(x.size(0), 1, 1)
        else:
            pe = self.pe(x)
            pe = pe.repeat(x.size(0), 1, 1)

        if conditional_static is None:
            conditional_static = torch.zeros(
                (x.size(0), x.size(2))
            ).type_as(x)

        max_len_sequences = x.size(1)

        x = self.dropout(
            torch.concat(
                (
                    conditional_static.unsqueeze(1),
                    t,
                    x,
                ),
                dim=1,
            )
        )

        key_padding_mask = torch.zeros((x.size(0), x.size(1))).long().to(x.device)

        batch_size = x.size(0)
        # Create position indices for each sequence
        pos_indices = (
            torch.arange(max_len_sequences)
            .to(x.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )

        key_padding_mask[:, 2 :] = pos_indices >= seq_sizes.unsqueeze(
            1
        )
        key_padding_mask = key_padding_mask.float()
        key_padding_mask = key_padding_mask.masked_fill(
            key_padding_mask == 1.0, float("-inf")
        )

        transformer_kwgs = dict(
            causal=self.causal, src_key_padding_mask=key_padding_mask
        )

        x = self.transformer_encoder(
            x,
            torch.concat(
                (
                    torch.zeros((x.size(0), 1)).to(
                        x.device
                    ),  # conditional static happens at time 0 i guess
                    torch.zeros((x.size(0), 1)).to(
                        x.device
                    ),  # ODE time at time 0 i guess
                    torch.arange(max_len_sequences)
                    .repeat(x.size(0), 1)
                    .to(x.device),  # time steps
                ),
                dim=1,
            ).long(),
            **transformer_kwgs,
        )
        x = self.layer_norm_1(x)
        x = self.fc_output(self.dropout(x))

        return x[:, 2 :, :]
