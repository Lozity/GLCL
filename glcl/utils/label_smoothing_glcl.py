"""GLCL soft supervision for instance and class-prototype memories."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def label_smoothing_dynamic(
    cfg, target, pos_feature=None, feature=None, epoch=5, temperature=1
):
    """Original warm-up interface. Distribute the mass uniformly before GLCL starts."""
    labels = target.detach().clone().float()
    labels[labels == -1] = 0
    if epoch >= cfg.model.generate_label_epoch:
        return labels
    batch, classes = labels.shape
    epsilon = cfg.model.eps
    weights = labels.new_full((batch, classes, classes), epsilon / (classes - 1))
    weights.diagonal(dim1=1, dim2=2).zero_()
    weights[labels == 0] = 0
    labels[labels == 1] = 1 - epsilon
    return (labels + weights.sum(dim=1)).clamp(0, 1)


class LearnableLabelSmoothing(nn.Module):
    """Apply FELCL and GCL to the same memory, with shared projections."""

    def __init__(self, feature_dim=2048, class_nums=80, hidden_dim=512):
        super().__init__()
        self.feature_dim = feature_dim
        self.class_nums = class_nums

        self.q_pro = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim, bias=False),
        )
        self.k_pro = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim, bias=False),
        )
        self.v_pro = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim, bias=False),
        )

        self.gnn_time_step = 3
        self.gnn_fc_1_w = nn.Linear(2 * feature_dim, feature_dim)
        self.gnn_fc_1_u = nn.Linear(feature_dim, feature_dim)
        self.gnn_fc_2_w = nn.Linear(2 * feature_dim, feature_dim)
        self.gnn_fc_2_u = nn.Linear(feature_dim, feature_dim)
        self.gnn_fc_3_w = nn.Linear(2 * feature_dim, feature_dim)
        self.gnn_fc_3_u = nn.Linear(feature_dim, feature_dim)

    def forward(self, target, pos_feature, feature, epsilon=0.05, temperature=1.0):
        """Take labels [B,C], memory [C,N,D] and image features [B,C,D].

        Each returned [B,C] tensor is a binary classification target.
        Feature extraction is detached but the projections and graph gates
        receive gradients through both instance and prototype supervision.
        """
        b, n, feature_dim = feature.shape
        target_ = target.detach().clone().float()
        target_[target_ == -1] = 0
        example_num = pos_feature.shape[1]

        # Keep empty memory slots finite before all classes have been observed.
        pos_feature = F.normalize(pos_feature.detach(), dim=-1)
        feature = F.normalize(feature.detach(), dim=-1)

        # FELCL attends over the slots of each destination class.
        query = self.q_pro(feature)
        key = self.k_pro(pos_feature)
        value = self.v_pro(pos_feature)
        query = F.normalize(query, p=2, dim=-1)
        key = F.normalize(key, p=2, dim=-1)
        value = F.normalize(value, p=2, dim=-1)
        query_flat = query.reshape(b * n, feature_dim)
        key_flat = key.reshape(n * example_num, feature_dim)
        sim_local = torch.matmul(query_flat, key_flat.t()) / (feature_dim**0.5)
        sim_local = sim_local.view(b, n, n, example_num)
        attn_weights_local = F.softmax(sim_local, dim=-1)
        F_j_local = torch.einsum("bijn,jnf->bijf", attn_weights_local, value)
        feature_expand = feature.unsqueeze(2)
        score_local = F.cosine_similarity(feature_expand, F_j_local, dim=-1)

        # GCL first builds a memory node for each class. The first n nodes
        # represent the current image and the last n represent the memory.
        sim_gnn = torch.matmul(key, key.transpose(-1, -2)) / (feature_dim**0.5)
        attn_weights_gnn = F.softmax(sim_gnn, dim=-1)
        F_aggregated = torch.einsum("nij,njf->nf", attn_weights_gnn, value)
        F_aggregated_expand = F_aggregated.unsqueeze(0).expand(b, -1, -1)
        gnn_nodes = torch.cat([feature, F_aggregated_expand], dim=1)

        # Fixed GCL graph, separate from SSGRL's recognition graph.
        adj_matrix = feature.new_zeros((2 * n, 2 * n))
        w_same = 0.5
        w_cross = 1.0
        adj_matrix[:n, :n] = w_same
        adj_matrix[n:, n:] = w_same
        adj_matrix[:n, n:] = w_cross
        adj_matrix[n:, :n] = w_cross
        adj_matrix.fill_diagonal_(0)
        adj_matrix_in = adj_matrix
        adj_matrix_out = adj_matrix.t()
        row_sum_in = adj_matrix_in.sum(dim=1, keepdim=True)
        adj_matrix_in = adj_matrix_in / (row_sum_in + 1e-6)
        row_sum_out = adj_matrix_out.sum(dim=1, keepdim=True)
        adj_matrix_out = adj_matrix_out / (row_sum_out + 1e-6)
        adj_matrix_in_batch = adj_matrix_in.unsqueeze(0).expand(b, -1, -1)
        adj_matrix_out_batch = adj_matrix_out.unsqueeze(0).expand(b, -1, -1)
        all_nodes = gnn_nodes

        # Gated message propagation on the two groups of nodes.
        for _ in range(self.gnn_time_step):
            neighbor_info_in = torch.bmm(adj_matrix_in_batch, all_nodes)
            neighbor_info_out = torch.bmm(adj_matrix_out_batch, all_nodes)
            combined = torch.cat([neighbor_info_in, neighbor_info_out], dim=-1)
            combined_flat = combined.view(b * 2 * n, -1)
            all_nodes_flat = all_nodes.view(b * 2 * n, -1)
            z = torch.sigmoid(
                self.gnn_fc_1_w(combined_flat) + self.gnn_fc_1_u(all_nodes_flat)
            )
            r = torch.sigmoid(
                self.gnn_fc_2_w(combined_flat) + self.gnn_fc_2_u(all_nodes_flat)
            )
            h = torch.tanh(
                self.gnn_fc_3_w(combined_flat) + self.gnn_fc_3_u(r * all_nodes_flat)
            )
            all_nodes_flat = (1 - z) * all_nodes_flat + z * h
            all_nodes = all_nodes_flat.view(b, 2 * n, -1)

        # Compare the original image features with the updated memory nodes.
        fused_features = all_nodes[:, n:, :]
        score_global = F.cosine_similarity(
            feature.unsqueeze(2), fused_features.unsqueeze(1), dim=-1
        )
        for i in range(b):
            score_local[i].fill_diagonal_(float("-inf"))
            score_global[i].fill_diagonal_(float("-inf"))

        # Each positive source redistributes epsilon over other classes.
        # Multiple incoming contributions can exceed one, so clip after summation.
        target_local = target_.clone()
        attn_probs_local = F.softmax(score_local * temperature, dim=2)
        smooth_weights_local = attn_probs_local * epsilon
        smooth_weights_local[target_ == 0] = 0
        target_local[target_ == 1] = 1 - epsilon
        target_local += smooth_weights_local.sum(dim=1)
        target_local = target_local.clamp(0, 1)
        target_global = target_.clone()
        attn_probs_global = F.softmax(score_global * temperature, dim=2)
        smooth_weights_global = attn_probs_global * epsilon
        smooth_weights_global[target_ == 0] = 0
        target_global[target_ == 1] = 1 - epsilon
        target_global += smooth_weights_global.sum(dim=1)
        target_global = target_global.clamp(0, 1)
        return target_local, target_global
