import json
import os

import numpy as np
import torch.utils.data as data
from PIL import Image

from glcl.utils.data_utils import label_mask


class VG(data.Dataset):
    def __init__(
        self,
        mode,
        image_dir,
        anno_path,
        labels_path,
        input_transform=None,
        label_proportion=1.0,
    ):
        assert mode in ("train", "val")

        self.mode = mode
        self.testing = mode == "val"
        self.known_label = 0 if self.testing else 300
        self.input_transform = input_transform
        self.label_proportion = label_proportion

        self.img_dir = image_dir
        self.imgName_path = anno_path
        self.img_names = open(self.imgName_path, "r").read().splitlines()

        self.labels_path = labels_path
        labels = json.load(open(self.labels_path, "r"))
        self.labels = np.zeros((len(self.img_names), 200)).astype(np.int64)
        for i in range(len(self.img_names)):
            self.labels[i][labels[self.img_names[i]]] = 1

        self.labels[self.labels == 0] = -1

        self.changedLabels = self.labels
        if label_proportion != 1:
            print("Changing label proportion...")
            self.labels[self.labels == 0] = -1
            self.changedLabels = changeLabelProportion(
                self.labels, self.label_proportion
            )

        self.changed_labels = self.changedLabels

    def __getitem__(self, index):
        name = self.img_names[index]
        input = Image.open(os.path.join(self.img_dir, name)).convert("RGB")
        if self.input_transform:
            input = self.input_transform(input)
        partial_labels = self.changedLabels[index]
        full_labels = self.labels[index]

        return {
            "index": index,
            "input": input,
            "partial_labels": partial_labels,
            "full_labels": full_labels,
            "mask": label_mask(input, partial_labels, self.testing, self.known_label),
        }

    def __len__(self):
        return len(self.img_names)


def changeLabelProportion(labels, label_proportion):
    np.random.seed(0)

    mask = np.random.random(labels.shape)
    mask[mask < label_proportion] = 1
    mask[mask < 1] = 0
    label = mask * labels

    assert label.shape == labels.shape

    return label
