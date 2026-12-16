import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class CTranModel(nn.Module):
    def __init__(
        self,
        num_labels,
        use_lmt=False,
        layers=3,
        heads=4,
        dropout=0.1,
        pretrained_backbone=True,
    ):
        super(CTranModel, self).__init__()
        self.use_lmt = use_lmt
        self.backbone = Backbone(pretrained=pretrained_backbone)
        hidden = 2048

        self.register_buffer(
            "label_input", torch.Tensor(np.arange(num_labels)).view(1, -1).long()
        )
        self.label_lt = torch.nn.Embedding(num_labels, hidden, padding_idx=None)

        self.known_label_lt = torch.nn.Embedding(3, hidden, padding_idx=0)

        self.self_attn_layers = nn.ModuleList(
            [SelfAttnLayer(hidden, heads, dropout) for _ in range(layers)]
        )

        self.output_linear = torch.nn.Linear(hidden, num_labels)

        self.LayerNorm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

        self.label_lt.apply(weights_init)
        self.known_label_lt.apply(weights_init)
        self.LayerNorm.apply(weights_init)
        self.self_attn_layers.apply(weights_init)
        self.output_linear.apply(weights_init)

    def forward(self, images, mask):
        const_label_input = self.label_input.repeat(images.size(0), 1).to(images.device)
        init_label_embeddings = self.label_lt(const_label_input)

        features = self.backbone(images)

        features = features.view(features.size(0), features.size(1), -1).permute(
            0, 2, 1
        )

        if self.use_lmt:
            # Map unknown, negative and positive states to embedding indices.
            states = custom_replace(mask, 0, 1, 2).long()
            init_label_embeddings += self.known_label_lt(states)

        embeddings = torch.cat((features, init_label_embeddings), 1)
        embeddings = self.LayerNorm(embeddings)
        attns = []
        for layer in self.self_attn_layers:
            embeddings, attn = layer(embeddings)
            attns.append(attn.detach())
        label_embeddings = embeddings[:, -init_label_embeddings.size(1) :, :]
        output = self.output_linear(label_embeddings)
        diag_mask = (
            torch.eye(output.size(1))
            .unsqueeze(0)
            .repeat(output.size(0), 1, 1)
            .to(images.device)
        )
        output = (output * diag_mask).sum(-1)

        return output, None, attns


def custom_replace(tensor, unknown_mask, neg_mask, pos_mask):
    result = tensor.clone()
    result[tensor == -1] = unknown_mask
    result[tensor == 0] = neg_mask
    result[tensor == 1] = pos_mask
    return result


def weights_init(module):
    """Initialize the weights"""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        stdv = 1.0 / math.sqrt(module.weight.size(1))
        module.weight.data.uniform_(-stdv, stdv)
    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.uniform_(-stdv, stdv)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self, d_model, nhead, dim_feedforward=2048, dropout=0.1, activation="relu"
    ):
        super(TransformerEncoderLayer, self).__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = F.relu

    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        src2, attn = self.self_attn(
            src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask
        )
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src, attn


class SelfAttnLayer(nn.Module):
    def __init__(self, d_model, nhead=4, dropout=0.1):
        super().__init__()
        self.transformer_layer = TransformerEncoderLayer(
            d_model, nhead, d_model * 1, dropout=dropout, activation="relu"
        )

    def forward(self, k, mask=None):
        attn = None
        k = k.transpose(0, 1)
        x, attn = self.transformer_layer(k, src_mask=mask)
        x = x.transpose(0, 1)
        return x, attn


class Backbone(nn.Module):
    def __init__(self, pretrained=True):
        super(Backbone, self).__init__()
        self.base_network = models.resnet101(pretrained=pretrained)

    def forward(self, images):
        x = self.base_network.conv1(images)
        x = self.base_network.bn1(x)
        x = self.base_network.relu(x)
        x = self.base_network.maxpool(x)
        x = self.base_network.layer1(x)
        x = self.base_network.layer2(x)
        x = self.base_network.layer3(x)
        x = self.base_network.layer4(x)

        return x
