import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from sklearn.cluster import KMeans

from glcl.utils.label_smoothing_glcl import LearnableLabelSmoothing

from .element_wise_layer import ElementWiseLayer
from .graph_neural_network import GatedGNN
from .semantic_decoupling import SemanticDecoupling


class SSGRL(nn.Module):
    def __init__(
        self,
        adjacency_matrix,
        word_features,
        image_feature_dim=2048,
        inter_media_dim=1024,
        output_dim=2048,
        class_nums=80,
        word_feature_dim=300,
        time_step=3,
        prototype_nums=10,
        memory_size=100,
        pretrained_backbone=True,
    ):
        super(SSGRL, self).__init__()

        resnet = models.resnet101(pretrained=pretrained_backbone)
        self.backbone = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
            nn.AvgPool2d(2, stride=2),
        )

        self.class_nums = class_nums

        self.prototype_nums = int(prototype_nums)
        self.time_step = time_step

        self.output_dim = output_dim
        self.inter_media_dim = inter_media_dim
        self.word_feature_dim = word_feature_dim
        self.image_feature_dim = image_feature_dim

        self.word_features = self.load_features(word_features)
        self.in_matrix, self.out_matrix = self.load_matrix(adjacency_matrix)

        self.semantic_decoupling = SemanticDecoupling(
            num_classes=self.class_nums,
            image_dim=self.image_feature_dim,
            word_dim=self.word_feature_dim,
            semantic_dim=self.inter_media_dim,
        )
        self.graph_neural_network = GatedGNN(
            self.image_feature_dim, self.time_step, self.in_matrix, self.out_matrix
        )

        self.fc = nn.Linear(2 * self.image_feature_dim, self.output_dim)
        self.classifiers = ElementWiseLayer(self.class_nums, self.output_dim)

        self.relu = nn.ReLU(inplace=True)

        self.inter_fc_1 = nn.Linear(self.image_feature_dim, self.inter_media_dim)
        self.inter_fc_2 = nn.Linear(self.inter_media_dim, self.image_feature_dim)

        self.register_buffer(
            "pos_feature",
            torch.zeros((self.class_nums, memory_size, self.image_feature_dim)),
        )

        self.register_buffer(
            "prototype",
            torch.zeros((self.class_nums, self.prototype_nums, self.image_feature_dim)),
        )
        self.label_smoothing = LearnableLabelSmoothing(
            feature_dim=self.image_feature_dim,
            class_nums=self.class_nums,
        )

    def forward(self, input, only_feature=False):
        batch_size = input.size(0)

        feature_map = self.backbone(input)

        semantic_feat = self.semantic_decoupling(feature_map, self.word_features)

        cos_semantic_feat = self.inter_fc_1(semantic_feat)
        cos_semantic_feat = self.inter_fc_2(self.relu(cos_semantic_feat))

        if only_feature:
            return cos_semantic_feat

        feature = self.graph_neural_network(semantic_feat)

        output = torch.tanh(
            self.fc(
                torch.cat(
                    (
                        feature.reshape(batch_size * self.class_nums, -1),
                        semantic_feat.reshape(-1, self.image_feature_dim),
                    ),
                    1,
                )
            )
        )

        output = output.reshape(batch_size, self.class_nums, self.output_dim)
        result = self.classifiers(output)

        return result, cos_semantic_feat

    def load_features(self, word_features):
        return nn.Parameter(
            torch.from_numpy(word_features.astype(np.float32)), requires_grad=False
        )

    def load_matrix(self, mat):
        _in_matrix, _out_matrix = mat.astype(np.float32), mat.T.astype(np.float32)
        _in_matrix, _out_matrix = (
            nn.Parameter(torch.from_numpy(_in_matrix), requires_grad=False),
            nn.Parameter(torch.from_numpy(_out_matrix), requires_grad=False),
        )
        return _in_matrix, _out_matrix


def update_feature(model, feature, target, example_num):
    feature = feature.detach().clone()
    for c in range(model.class_nums):
        pos_feature = feature[:, c][target[:, c] == 1]
        model.pos_feature[c] = torch.cat((pos_feature, model.pos_feature[c]), dim=0)[
            :example_num
        ]


def compute_prototype(model, train_loader, cfg):
    model.eval()

    features = [[] for _ in range(cfg.dataset.class_nums)]

    for batch in train_loader:
        input, target = (
            batch["input"].to(model.prototype.device),
            batch["partial_labels"].float(),
        )
        with torch.no_grad():
            feature = model(input, only_feature=True).cpu()
            for i in range(cfg.dataset.class_nums):
                features[i].append(feature[target[:, i] == 1, i])

    k = model.prototype.shape[1]

    for i in range(cfg.dataset.class_nums):
        feats = torch.cat(features[i], dim=0)
        features[i].clear()
        if feats.shape[0] < k:
            raise ValueError(f"class {i}: samples={feats.shape[0]} < k={k}")

        kmeans = KMeans(n_clusters=k, random_state=0).fit(feats.numpy())

        centers = torch.tensor(
            kmeans.cluster_centers_,
            dtype=model.prototype.dtype,
        )
        model.prototype[i].copy_(centers)


def build_ssgrl(cfg, train_loader, pretrained=True):
    """Build the recognition model or the auxiliary model from training labels."""
    from glcl.utils.dataloader import get_graph_and_word_file

    graph, words = get_graph_and_word_file(cfg, train_loader.dataset.changed_labels)
    return SSGRL(
        graph,
        words,
        class_nums=cfg.dataset.class_nums,
        prototype_nums=cfg.model.prototype_nums,
        memory_size=cfg.model.inter_example_nums,
        pretrained_backbone=pretrained,
    )
