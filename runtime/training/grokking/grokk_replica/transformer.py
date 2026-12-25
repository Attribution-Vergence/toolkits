import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActivationProxy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.captured_output: torch.Tensor | None = None
        self.value_buffer: torch.Tensor | None = None

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        self.captured_output = value.detach()
        self.value_buffer = self.captured_output
        return value


class AttentionMapProxy(nn.Module):
    def __init__(self, query_index: int = -1) -> None:
        super().__init__()
        self.query_index = query_index
        self.captured_output: torch.Tensor | None = None
        self.value_buffer: torch.Tensor | None = None

    def forward(self, attn_weights: torch.Tensor) -> torch.Tensor:
        q_dim = -2
        q_len = attn_weights.shape[q_dim]
        q = self.query_index if self.query_index >= 0 else q_len + self.query_index
        if q < 0 or q >= q_len:
            raise IndexError(f"attention_query_index={self.query_index} is outside query length {q_len}")
        index = [slice(None)] * attn_weights.ndim
        index[q_dim] = slice(q, q + 1)
        selected = attn_weights[tuple(index)]
        self.captured_output = selected.detach()
        self.value_buffer = self.captured_output
        return selected


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        heads,
        hidden_dim,
        attn_dim,
        dropout=0.1,
        attention_query_index=-1,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.attn_dim = attn_dim
        self.dropout = nn.Dropout(p=dropout)
        self.key_proj = nn.Linear(hidden_dim, self.attn_dim * self.heads)
        self.val_proj = nn.Linear(hidden_dim, self.attn_dim * self.heads)
        self.query_proj = nn.Linear(hidden_dim, self.attn_dim * self.heads)
        self.output_proj = nn.Linear(self.attn_dim * self.heads, hidden_dim)
        self.value_proxy = ActivationProxy()
        self.attention_output_proxy = ActivationProxy()
        self.attn_map_proxy = AttentionMapProxy(attention_query_index)
        # Captures the full [B,H,Q,K] routing map for all-query Attribution
        # Vergence. Parameter-free, so checkpoint state dicts are unchanged.
        self.attn_map_all_proxy = ActivationProxy()

    def forward(
        self,
        queries,
        keys,
        values,
        mask,
        past_kv=None,
    ):
        assert keys.shape[1] == values.shape[1], "keys and values time dimension must match"
        assert past_kv is None or past_kv[0].shape[1] == past_kv[1].shape[1], (
            "cached keys and values time dimension must match"
        )
        # queries/keys/values = (batch, time, hidden_dim)
        # mask = (batch, query_time, key_time) - bool tensor, True if should mask
        # past_kv = tuple of (past_k=(batch, time, head, hidden_dim), past_v=(batch, time, head, hidden_dim)) or None
        # returns:
        # attn_matrix = (batch, head, query_time, key_time)
        # attn_output = (batch, query_time, hidden_dim)
        # tuple of updated past_kv

        batch, time, _ = queries.shape
        key_heads = self.key_proj(keys).reshape(batch, time, self.heads, self.attn_dim)
        val_heads = self.val_proj(values).reshape(batch, time, self.heads, self.attn_dim)
        val_heads = self.value_proxy(val_heads.transpose(1, 2)).transpose(1, 2)
        query_heads = self.query_proj(values).reshape(batch, time, self.heads, self.attn_dim)
        if past_kv is not None:
            past_k, past_v = past_kv
            key_heads = torch.cat([past_k, key_heads], dim=1)
            val_heads = torch.cat([past_v, val_heads], dim=1)
        attn_matrix = F.softmax(
            (torch.einsum("bqhd,bkhd->hbqk", query_heads, key_heads) / math.sqrt(self.attn_dim)).masked_fill(
                mask, float("-inf")
            ),
            dim=-1,
        )
        attn_matrix = self.dropout(attn_matrix.transpose(0, 1).contiguous())
        self.attn_map_proxy(attn_matrix)
        self.attn_map_all_proxy(attn_matrix)
        per_head_output = torch.einsum("bkhd,bhqk->bqhd", val_heads, attn_matrix)
        per_head_output = self.attention_output_proxy(per_head_output.transpose(1, 2)).transpose(1, 2)
        combined_vals = per_head_output.reshape(batch, time, self.attn_dim * self.heads)
        attn_output = self.output_proj(combined_vals)
        return attn_output, attn_matrix, (key_heads, val_heads)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        heads,
        hidden_dim,
        attn_dim,
        intermediate_dim,
        dropout=0.1,
        pre_norm=True,
        attention_query_index=-1,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.attn = MultiHeadAttention(
            heads,
            hidden_dim,
            attn_dim,
            dropout=dropout,
            attention_query_index=attention_query_index,
        )
        self.ff1 = nn.Linear(hidden_dim, intermediate_dim)
        self.ff2 = nn.Linear(intermediate_dim, hidden_dim)
        self.layer_norm1 = nn.LayerNorm(hidden_dim)
        self.layer_norm2 = nn.LayerNorm(hidden_dim)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(self, x, attn_mask, past_kv=None):
        if not self.pre_norm:
            attn_output, attn_matrix, past_kv = self.attn(x, x, x, attn_mask, past_kv=past_kv)
            x = self.layer_norm1(self.dropout1(attn_output) + x)
            mlp_out = self.ff2(self.dropout2(F.gelu(self.ff1(x))))
            x = self.layer_norm2(self.dropout3(mlp_out) + x)
        else:
            x_norm1 = self.layer_norm1(x)
            attn_output, attn_matrix, past_kv = self.attn(x_norm1, x_norm1, x_norm1, attn_mask, past_kv=past_kv)
            x = self.dropout1(attn_output) + x
            x_norm2 = self.layer_norm2(x)
            mlp_out = self.ff2(self.dropout2(F.gelu(self.ff1(x_norm2))))
            x = self.dropout3(mlp_out) + x
        return x, attn_matrix, past_kv


class Transformer(nn.Module):
    def __init__(
        self,
        vocab_size,
        max_length,
        heads,
        hidden_dim,
        attn_dim,
        intermediate_dim,
        num_blocks,
        block_repeats,
        output_size,
        dropout=0.1,
        pre_norm=True,
        attention_query_index=-1,
    ):
        super().__init__()
        self.pre_norm = pre_norm
        self.hidden_dim = hidden_dim
        self.block_repeats = block_repeats
        self.max_length = max_length
        self.transformer_blocks = nn.ModuleList(
            modules=[
                TransformerBlock(
                    heads,
                    hidden_dim,
                    attn_dim,
                    intermediate_dim,
                    dropout=dropout,
                    pre_norm=pre_norm,
                    attention_query_index=attention_query_index,
                )
                for _ in range(num_blocks)
            ],
        )
        self.embeddings = nn.Embedding(
            vocab_size,
            hidden_dim,
        )
        self.positions = nn.Embedding(
            max_length,
            hidden_dim,
        )
        self.output = nn.Linear(
            hidden_dim,
            output_size,
        )
        self.dropout = nn.Dropout(
            p=dropout,
        )
        if self.pre_norm:
            self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        past_kvs: list | None = None,
    ) -> tuple[
        torch.Tensor,  # output
        list[torch.Tensor],  # attentions_over_layers_list
        list[tuple[torch.Tensor, torch.Tensor]],  # new_past_kvs
        list[torch.Tensor],  # hidden_states_over_layers_list
    ]:
        # Note: The objects have the following shapes:
        # > x = (batch, time)
        # > attn_mask = (batch, query_time, key_time)
        # > past_kvs = list of past_kvs for each layer

        attentions_over_layers_list: list = []
        hidden_states_over_layers_list: list = []

        new_past_kvs = []
        initial_pos = 0
        if past_kvs is not None:
            initial_pos = past_kvs[0][0].shape[1]

        if initial_pos + x.shape[1] > self.max_length:
            msg: str = f"sequence too long: {initial_pos + x.shape[1] = } > {self.max_length = }"
            raise ValueError(
                msg,
            )

        if x.dtype in (torch.long, torch.int64, torch.int32):
            token_embeddings = self.embeddings(x)
        elif x.ndim == 3 and x.shape[-1] == self.embeddings.num_embeddings:
            token_embeddings = x.to(self.embeddings.weight.dtype) @ self.embeddings.weight
        else:
            msg = (
                "x must be integer token ids [batch, time] or continuous one-hot/probability "
                f"inputs [batch, time, {self.embeddings.num_embeddings}], got shape={tuple(x.shape)} dtype={x.dtype}"
            )
            raise ValueError(msg)

        x = self.dropout(
            token_embeddings * math.sqrt(self.hidden_dim)
            + self.positions.weight[initial_pos : initial_pos + x.shape[1], :],
        )
        step = 0
        for _ in range(self.block_repeats):
            for i in range(len(self.transformer_blocks)):
                x, attn, past_kv = self.transformer_blocks[i](
                    x,
                    attn_mask,
                    past_kv=past_kvs[step] if past_kvs is not None else None,
                )
                attentions_over_layers_list.append(attn)
                hidden_states_over_layers_list.append(x)

                new_past_kvs.append(past_kv)
                step += 1

        if self.pre_norm:
            x = self.norm(x)

        # `x` now corresponds to the last hidden state of the last block

        return (
            self.output(x),
            attentions_over_layers_list,
            new_past_kvs,
            hidden_states_over_layers_list,
        )


def xavier_init(model):
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)


def kaiming_init(model):
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.kaiming_uniform_(p, a=math.sqrt(5))
