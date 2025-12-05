import numpy as np
from scipy import sparse
from pathlib import Path
import torch


def load_adjacency(
    path: Path,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    normalize: str = "row",  # "row", "symmetric", or None
    add_self_loops: bool = True,
    self_loop_weight: float = 1.0,
    sparse_out: bool = False,
) -> torch.Tensor:
    """
    Load weighted adjacency matrix for GNN.

    Args:
        path: Directory containing adjacency_matrix/ subfolder
        normalize: "row" (D^-1 A), "symmetric" (D^-1/2 A D^-1/2), or None
        add_self_loops: Add self-connections before normalization
        self_loop_weight: Weight for self-loops (1.0 or match avg edge weight)
        sparse_out: Return sparse tensor (more memory efficient)

    Returns:
        Adjacency matrix (S, S)
    """
    # Load binary adjacency and weights
    adj: sparse.csr_matrix = sparse.load_npz(path / "adjacency_binary.npz")
    weights = np.load(path / "edge_weight.npy").astype(np.float32)

    assert weights.shape[0] == adj.nnz, (
        f"Weight/edge mismatch: {weights.shape[0]} vs {adj.nnz}"
    )

    # Apply weights
    adj_w = adj.astype(np.float32)
    adj_w.data = weights

    # Add self-loops
    if add_self_loops:
        S = adj_w.shape[0]
        adj_w = adj_w + self_loop_weight * sparse.eye(S, dtype=np.float32)

    # Normalize
    if normalize == "row":
        # D^(-1) A — row sums to 1
        deg = np.array(adj_w.sum(axis=1)).flatten()
        deg_inv = np.where(deg > 0, 1.0 / deg, 0.0)
        adj_w = sparse.diags(deg_inv) @ adj_w

    elif normalize == "symmetric":
        # D^(-1/2) A D^(-1/2) — symmetric, used in GCN
        deg = np.array(adj_w.sum(axis=1)).flatten()
        deg_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
        D_inv_sqrt = sparse.diags(deg_inv_sqrt)
        adj_w = D_inv_sqrt @ adj_w @ D_inv_sqrt

    # Convert to torch
    if sparse_out:
        adj_w = adj_w.tocoo()
        indices = torch.tensor(np.vstack([adj_w.row, adj_w.col]), dtype=torch.long)
        values = torch.tensor(adj_w.data, dtype=dtype)
        A = torch.sparse_coo_tensor(indices, values, adj_w.shape, device=device)
    else:
        A = torch.tensor(adj_w.toarray(), dtype=dtype, device=device)

    return A
