"""The networks (C-HMCNN's and Surj's) and C-HMCNN's hierarchy constraint.

``ChmcnnNet``: C-HMCNN's ``ConstrainedFFNNModel`` without the constraint inside (it is applied
by ``Constraint`` instead, so every net can run with or without it).  Layers are created in the
same order, so the same seed gives the same initial weights.

``SurjNet`` (Sec. 3.3): the same three fully connected layers, the last one mapping to the
embedding dimension D; cosine similarity between that output and each of the V frozen node
embeddings (Eq. 4); another fully connected layer ``V -> V``; sigmoid.  With ``z=None`` the
labels are one-hot (``Z = I``, ``D = V``): the "w/o ontology learning" baseline of Table 5.

``Constraint`` is C-HMCNN's max-constraint module (MCM): every node gets the maximum score of
its descendants.  On FunCat and ``_others`` it is a dense masked maximum (``descendant_mask`` /
``max_over_descendants``, checked against C-HMCNN's own function in the tests); on GO (4k labels)
it is ``BlockDiagonalR``, which computes the same values in O(B·E) memory.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import torch
from torch import nn

from sparse_r import BlockDiagonalR


def descendant_mask(a: np.ndarray) -> torch.Tensor:
    """``mask[i, j] = 1`` when j is i itself or one of its descendants (float64, V x V).

    ``a[i, j] = 1`` means j is i's parent, so the graph's edges point child -> parent and the
    nodes that can reach i are exactly its descendants.
    """
    n = len(a)
    g = nx.from_numpy_array(np.asarray(a), create_using=nx.DiGraph)
    mask = torch.eye(n, dtype=torch.float64)
    for node in range(n):
        below = sorted(nx.ancestors(g, node))
        if below:
            mask[node, below] = 1.0
    return mask


def max_over_descendants(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Each node's score replaced by the largest score in its subtree (batch x V, float64).

    ``torch.max`` rather than ``amax``: on ties (frequent under MCLoss, where negatives are
    zeroed) it routes the whole gradient to one index, as C-HMCNN does; ``amax`` splits it and
    changes the trained weights.
    """
    return torch.max(scores.double().unsqueeze(1) * mask, dim=2).values


class ChmcnnNet(nn.Module):
    """input -> h -> h -> V, ReLU and dropout between layers, sigmoid."""

    def __init__(self, input_dim: int, hidden_dim: int, n_labels: int, dropout: float = 0.7):
        super().__init__()
        self.fc = nn.ModuleList([nn.Linear(input_dim, hidden_dim),
                                 nn.Linear(hidden_dim, hidden_dim),
                                 nn.Linear(hidden_dim, n_labels)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.fc[:-1]:
            x = self.drop(torch.relu(layer(x)))
        return torch.sigmoid(self.fc[-1](x))


class SurjNet(nn.Module):
    """FC layers -> cosine with frozen label embeddings -> FC(V, V) -> sigmoid."""

    def __init__(self, input_dim: int, hidden_dim: int, n_labels: int,  # pylint: disable=too-many-arguments,too-many-positional-arguments
                 z: torch.Tensor | None = None, dropout: float = 0.7):
        super().__init__()
        z = torch.eye(n_labels) if z is None else torch.as_tensor(z, dtype=torch.float32)
        if z.shape[0] != n_labels:
            raise ValueError(f"{z.shape[0]} embeddings for {n_labels} labels")
        self.register_buffer("z", nn.functional.normalize(z, dim=1))
        self.fc = nn.ModuleList([nn.Linear(input_dim, hidden_dim),
                                 nn.Linear(hidden_dim, hidden_dim),
                                 nn.Linear(hidden_dim, z.shape[1])])
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(n_labels, n_labels)

    def similarities(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.fc[:-1]:
            x = self.drop(torch.relu(layer(x)))
        return nn.functional.normalize(self.fc[-1](x), dim=1) @ self.z.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.out(self.similarities(x)))


class Constraint:
    """C-HMCNN's MCM (``__call__``) and MCLoss input (``mcloss_output``) for adjacency ``a``."""

    def __init__(self, a: np.ndarray, device, sparse: bool):
        self.sparse = sparse
        if sparse:
            child, parent = np.nonzero(a)
            g = nx.DiGraph()
            g.add_nodes_from(range(len(a)))
            g.add_edges_from(zip(child.tolist(), parent.tolist()))
            self.r = BlockDiagonalR(g, column_index={i: i for i in range(len(a))})
        else:
            self.r = descendant_mask(a).to(device)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.sparse:
            return self.r.reconcile(x.double())
        return max_over_descendants(x, self.r)

    def mcloss_output(self, output: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """C-HMCNN/main.py's training output: MCM of the positives' own scores, MCM elsewhere."""
        constr = self(output)
        pos = self(labels * output.double())
        return (1 - labels) * constr + labels * pos
