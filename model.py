"""
model.py

KeGCN-R: a two-stage fraud detection model for the ICIJ ownership graph.

Stage 1: Pre-train KG embeddings using RotatE on the ownership triples.
         This gives every node a vector that reflects where it sits in the
         global ownership structure — not just local degree.

Stage 2: Feed those embeddings into an R-GCN (one weight matrix per relation
         type) and train with a confidence-weighted BCE loss that down-weights
         training examples we're unsure about.

Reference: https://arxiv.org/abs/2502.19305
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import RGCNConv, to_hetero


class EntityRiskGNN(nn.Module):
    """
    The main classifier. Takes the heterogeneous ICIJ graph and outputs
    a fraud probability for every entity node.

    Architecture:
        Input features (per node type)
            → Linear projection to shared embedding dim
            → 2× HeteroConv (R-GCN style, one weight matrix per edge type)
            → MLP head → sigmoid
    """

    def __init__(self, feature_dims: dict, hidden_dim: int = 64, dropout: float = 0.3):
        """
        feature_dims: dict mapping node type name → input feature count
                      e.g. {"entity": 9, "officer": 7, "intermediary": 7, "address": 1}
        """
        super().__init__()

        # Project each node type to the same hidden dim so they can talk to each other
        self.input_proj = nn.ModuleDict({
            ntype: nn.Linear(fdim, hidden_dim)
            for ntype, fdim in feature_dims.items()
        })

        # Two rounds of message passing across the heterogeneous graph.
        # RGCNConv handles the "one weight matrix per relation type" part.
        # We wrap it with to_hetero so it handles multiple node types.
        self.conv1 = RGCNConv(hidden_dim, hidden_dim, num_relations=5)
        self.conv2 = RGCNConv(hidden_dim, hidden_dim, num_relations=5)

        self.dropout = nn.Dropout(dropout)

        # Final MLP on entity nodes only
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x_dict: dict, edge_index_dict: dict) -> torch.Tensor:
        # Project all node types to shared dim
        h = {ntype: F.relu(self.input_proj[ntype](x)) for ntype, x in x_dict.items()}

        # Flatten to homogeneous representation for RGCNConv.
        # We track offsets so we can split back out at the end.
        node_types = list(h.keys())
        offsets = {}
        cursor = 0
        flat_x_list = []
        for ntype in node_types:
            offsets[ntype] = cursor
            cursor += h[ntype].shape[0]
            flat_x_list.append(h[ntype])
        flat_x = torch.cat(flat_x_list, dim=0)  # [total_nodes, hidden_dim]

        # Flatten all edge indices, shifting src/dst by their type's offset
        all_edge_src, all_edge_dst, all_edge_type = [], [], []
        rel_idx = 0
        for (src_type, rel_name, dst_type), edge_index in edge_index_dict.items():
            src_off = offsets.get(src_type, 0)
            dst_off = offsets.get(dst_type, 0)
            all_edge_src.append(edge_index[0] + src_off)
            all_edge_dst.append(edge_index[1] + dst_off)
            all_edge_type.append(torch.full((edge_index.shape[1],), rel_idx, dtype=torch.long))
            rel_idx += 1

        flat_edge_index = torch.stack([
            torch.cat(all_edge_src),
            torch.cat(all_edge_dst)
        ], dim=0)
        flat_edge_type = torch.cat(all_edge_type)

        # Two rounds of message passing
        flat_x = F.relu(self.conv1(flat_x, flat_edge_index, flat_edge_type))
        flat_x = self.dropout(flat_x)
        flat_x = F.relu(self.conv2(flat_x, flat_edge_index, flat_edge_type))
        flat_x = self.dropout(flat_x)

        # Pull out entity node embeddings and classify
        entity_start = offsets["entity"]
        entity_end   = entity_start + h["entity"].shape[0]
        entity_emb   = flat_x[entity_start:entity_end]

        return self.classifier(entity_emb).squeeze(-1)   # [n_entities]

    def get_embeddings(self, x_dict: dict, edge_index_dict: dict) -> torch.Tensor:
        """
        Returns the post-GNN entity embeddings (before the classifier head).
        Used by GNNExplainer and for visualization.
        """
        # Same forward pass but stop before the MLP
        h = {ntype: F.relu(self.input_proj[ntype](x)) for ntype, x in x_dict.items()}

        node_types = list(h.keys())
        offsets = {}
        cursor = 0
        flat_x_list = []
        for ntype in node_types:
            offsets[ntype] = cursor
            cursor += h[ntype].shape[0]
            flat_x_list.append(h[ntype])
        flat_x = torch.cat(flat_x_list, dim=0)

        all_edge_src, all_edge_dst, all_edge_type = [], [], []
        rel_idx = 0
        for (src_type, rel_name, dst_type), edge_index in edge_index_dict.items():
            src_off = offsets.get(src_type, 0)
            dst_off = offsets.get(dst_type, 0)
            all_edge_src.append(edge_index[0] + src_off)
            all_edge_dst.append(edge_index[1] + dst_off)
            all_edge_type.append(torch.full((edge_index.shape[1],), rel_idx, dtype=torch.long))
            rel_idx += 1

        flat_edge_index = torch.stack([
            torch.cat(all_edge_src), torch.cat(all_edge_dst)
        ], dim=0)
        flat_edge_type = torch.cat(all_edge_type)

        flat_x = F.relu(self.conv1(flat_x, flat_edge_index, flat_edge_type))
        flat_x = F.relu(self.conv2(flat_x, flat_edge_index, flat_edge_type))

        entity_start = offsets["entity"]
        entity_end   = entity_start + h["entity"].shape[0]
        return flat_x[entity_start:entity_end]


class ConfidenceWeightedBCE(nn.Module):
    """
    The standard BCEWithLogitsLoss but each sample has a confidence weight c_i.
    Samples we're unsure about (noisy labels) get down-weighted.

    This matters here because the fraud labels come from OFAC/UN sanctions
    intersection — so a lot of truly fraudulent entities simply aren't labeled.

    loss = -mean( c_i * [y_i * log(p_i) + (1 - y_i) * log(1 - p_i)] )
    """

    def __init__(self, pos_weight: float = 5.0):
        """
        pos_weight: upweight the minority fraud class.
                    If ~5% of entities are fraud, pos_weight=19 balances it.
                    Start lower (5.0) and tune.
        """
        super().__init__()
        self.pos_weight = torch.tensor([pos_weight])

    def forward(self, logits: torch.Tensor, labels: torch.Tensor,
                confidence: torch.Tensor) -> torch.Tensor:
        pw = self.pos_weight.to(logits.device)
        raw_loss = F.binary_cross_entropy_with_logits(
            logits, labels.float(), pos_weight=pw, reduction="none"
        )
        # Weight each sample by how confident we are in that label
        weighted = raw_loss * confidence
        return weighted.mean()
