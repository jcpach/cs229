import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATv2Conv

# ============================================================================
# Temporal Attention
# ============================================================================


class TemporalAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1, causal=False):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.causal = causal
        self.dropout = nn.Dropout(dropout)

    def _get_causal_mask(self, T, device):
        return torch.triu(torch.ones(T, T, device=device), diagonal=1).bool()

    def forward(self, x):
        B, T, S, D = x.shape
        x_flat = x.permute(0, 2, 1, 3).reshape(B * S, T, D)

        mask = self._get_causal_mask(T, x.device) if self.causal else None
        out, _ = self.attn(x_flat, x_flat, x_flat, attn_mask=mask)

        return self.dropout(out.reshape(B, S, T, D).permute(0, 2, 1, 3))


# ============================================================================
# Cross Attention
# ============================================================================


class CrossAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key_value):
        B, T_dec, S, D = query.shape
        T_enc = key_value.size(1)

        q = query.permute(0, 2, 1, 3).reshape(B * S, T_dec, D)
        kv = key_value.permute(0, 2, 1, 3).reshape(B * S, T_enc, D)

        out, _ = self.attn(q, kv, kv)
        return self.dropout(out.reshape(B, S, T_dec, D).permute(0, 2, 1, 3))


# ============================================================================
# Spatial-Temporal Layer
# ============================================================================


class SpatialTemporalLayer(nn.Module):
    """
    Combined spatial (GATv2) + temporal attention.
    """

    def __init__(self, d_model, n_heads, dropout=0.1, causal=False):
        super().__init__()

        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.norm1 = nn.LayerNorm(d_model)
        self.spatial = GATv2Conv(
            in_channels=d_model,
            out_channels=d_model // n_heads,
            heads=n_heads,
            concat=True,  # Output: n_heads * (d_model // n_heads) = d_model
            dropout=dropout,
            add_self_loops=True,  # Allow sensors to attend to themselves
            edge_dim=1,  # Scalar edge weights
            share_weights=False,
        )
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.temporal = TemporalAttention(d_model, n_heads, dropout, causal)

    def forward(self, x, edge_index, edge_attr=None):
        """
        Args:
            x: (B, T, S, D)
            edge_index: (2, E)
            edge_attr: (E, 1) edge features
        """
        B, T, S, D = x.shape
        E = edge_index.size(1)
        device = x.device

        # === Spatial attention ===
        h = self.norm1(x)
        h = h.reshape(B * T * S, D)

        # Batch graphs: replicate edge_index B*T times with node offsets
        batch_size = B * T
        offsets = torch.arange(batch_size, device=device) * S
        batched_edge_index = (edge_index.unsqueeze(0) + offsets.view(-1, 1, 1)).view(
            2, -1
        )

        # Replicate edge attributes
        batched_edge_attr = None
        if edge_attr is not None:
            batched_edge_attr = edge_attr.repeat(batch_size, 1)

        # GATv2Conv forward
        h = self.spatial(h, batched_edge_index, edge_attr=batched_edge_attr)
        h = h.reshape(B, T, S, D)
        x = x + self.drop1(h)

        # === Temporal attention ===
        x = x + self.temporal(self.norm2(x))

        return x


# ============================================================================
# Encoder & Decoder Blocks
# ============================================================================


class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.st_layer = SpatialTemporalLayer(d_model, n_heads, dropout, causal=False)

        self.norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, edge_index, edge_attr=None):
        x = self.st_layer(x, edge_index, edge_attr)
        x = x + self.ffn(self.norm(x))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.st_layer = SpatialTemporalLayer(d_model, n_heads, dropout, causal=True)

        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = CrossAttention(d_model, n_heads, dropout)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, encoder_out, edge_index, edge_attr=None):
        x = self.st_layer(x, edge_index, edge_attr)
        x = x + self.cross_attn(self.norm_cross(x), encoder_out)
        x = x + self.ffn(self.norm_ffn(x))
        return x


# ============================================================================
# Full Model
# ============================================================================


class STTransformerGATv2(nn.Module):
    """
    Spatial-Temporal Transformer using PyTorch Geometric's GATv2Conv.
    """

    def __init__(
        self,
        n_sensors: int = 3033,
        n_features: int = 14,
        d_model: int = 256,
        n_heads: int = 8,
        n_encoder_layers: int = 4,
        n_decoder_layers: int = 2,
        d_ff: int = 1024,
        seq_in: int = 12,
        seq_out: int = 12,
        dropout: float = 0.1,
        use_mask_embedding: bool = True,
    ):
        super().__init__()
        self.n_sensors = n_sensors
        self.seq_in = seq_in
        self.seq_out = seq_out
        self.d_model = d_model
        self.use_mask_embedding = use_mask_embedding

        # Input projection
        self.input_proj = nn.Linear(n_features, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        # Missing input embedding
        if use_mask_embedding:
            self.missing_emb = nn.Parameter(torch.randn(1, 1, 1, d_model) * 0.02)

        # Positional embeddings
        self.spatial_emb = nn.Embedding(n_sensors, d_model)
        self.temporal_emb = nn.Embedding(seq_in + seq_out, d_model)
        self.emb_dropout = nn.Dropout(dropout)

        # Encoder
        self.encoder = nn.ModuleList(
            [
                EncoderBlock(d_model, n_heads, d_ff, dropout)
                for _ in range(n_encoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(d_model)

        # Decoder
        self.decoder = nn.ModuleList(
            [
                DecoderBlock(d_model, n_heads, d_ff, dropout)
                for _ in range(n_decoder_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(d_model)

        # Future queries
        self.future_query = nn.Parameter(torch.randn(1, seq_out, 1, d_model) * 0.02)

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, edge_index, edge_weight=None, input_mask=None):
        """
        Args:
            x: Input features (B, T_in, S, F)
            edge_index: Sparse graph edges (2, E)
            edge_weight: Edge weights (E,) - will be reshaped to (E, 1)
            input_mask: Binary mask where 1=valid, 0=missing (B, T_in, S, 1)

        Returns:
            predictions: (B, T_out, S, 1)
        """
        B, T_in, S, F = x.shape

        # Convert edge_weight to edge_attr format (E,) -> (E, 1)
        edge_attr = None
        if edge_weight is not None:
            edge_attr = (
                edge_weight.unsqueeze(-1) if edge_weight.dim() == 1 else edge_weight
            )

        # Encode input
        h = self.input_norm(self.input_proj(x))

        # Add missing embedding where inputs are invalid
        if self.use_mask_embedding and input_mask is not None:
            missing_indicator = 1.0 - input_mask
            h = h + missing_indicator * self.missing_emb

        # Add positional embeddings
        h = h + self.spatial_emb.weight.view(1, 1, S, -1)
        h = h + self.temporal_emb.weight[:T_in].view(1, T_in, 1, -1)
        h = self.emb_dropout(h)

        # Encoder
        for layer in self.encoder:
            h = layer(h, edge_index, edge_attr)
        encoder_out = self.encoder_norm(h)

        # Decoder
        dec = self.future_query.expand(B, -1, S, -1).clone()
        dec = dec + self.spatial_emb.weight.view(1, 1, S, -1)
        dec = dec + self.temporal_emb.weight[T_in : T_in + self.seq_out].view(
            1, self.seq_out, 1, -1
        )
        dec = self.emb_dropout(dec)

        for layer in self.decoder:
            dec = layer(dec, encoder_out, edge_index, edge_attr)
        dec = self.decoder_norm(dec)

        return self.output_proj(dec)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
