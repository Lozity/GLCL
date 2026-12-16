import json
import os

import numpy as np
import torch.utils.data as data
from PIL import Image
from pycocotools.coco import COCO

from glcl.utils.data_utils import label_mask


def getCategoryList(item):
    categories = set()
    for t in item:
        categories.add(t["category_id"])
    return list(categories)


def getLabelVector(categories, category_map):
    label = np.zeros(80)
    for c in categories:
        label[category_map[str(c)] - 1] = 1.0
    return label


def change_label_proportion(labels, label_proportion):
    np.random.seed(0)

    mask = np.random.random(labels.shape)
    mask[mask < label_proportion] = 1
    mask[mask < 1] = 0
    label = mask * labels

    assert label.shape == labels.shape

    return label


class COCO2014(data.Dataset):
    def __init__(self, cfg, mode, image_dir, anno_path, input_transform=None):
        assert mode in ("train", "val")

        self.mode = mode
        self.testing = mode == "val"
        self.known_label = 0 if self.testing else 100
        self.input_transform = input_transform
        if isinstance(cfg, dict):
            dataset_cfg = cfg.get("dataset", {})
            self.label_proportion = dataset_cfg.get("prob", 1.0)
            category_map_path = dataset_cfg.get("data_category_map")
        else:
            dataset_cfg = getattr(cfg, "dataset", None)
            self.label_proportion = (
                getattr(dataset_cfg, "prob", 1.0) if dataset_cfg else 1.0
            )
            category_map_path = (
                getattr(dataset_cfg, "data_category_map", None) if dataset_cfg else None
            )

        self.root = image_dir
        anno_path = os.path.abspath(anno_path)
        self.coco = COCO(anno_path)
        self.ids = list(self.coco.imgs.keys())

        if not category_map_path:
            default_category = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "datasets",
                "annotations",
                "category.json",
            )
            category_map_path = (
                default_category if os.path.exists(default_category) else None
            )
        if not category_map_path:
            raise ValueError(
                "cfg.dataset.data_category_map is required for COCO2014 dataset."
            )
        with open(category_map_path, "r") as load_category:
            self.category_map = json.load(load_category)

        self.labels = []
        for i in range(len(self.ids)):
            img_id = self.ids[i]
            ann_ids = self.coco.getAnnIds(imgIds=img_id)

            target = self.coco.loadAnns(ann_ids)
            self.labels.append(
                getLabelVector(getCategoryList(target), self.category_map)
            )
        self.labels = np.array(self.labels)
        self.labels[self.labels == 0] = -1

        self.changed_labels = self.labels
        if self.label_proportion != 1:
            print("Changing label proportion...")
            self.labels[self.labels == 0] = -1
            self.changed_labels = change_label_proportion(
                self.labels, self.label_proportion
            )

    def __getitem__(self, index):
        img_id = self.ids[index]
        path = self.coco.loadImgs(img_id)[0]["file_name"]
        input = Image.open(os.path.join(self.root, path)).convert("RGB")
        if self.input_transform:
            input = self.input_transform(input)

        partial_labels = self.changed_labels[index]
        full_labels = self.labels[index]

        batch = {}
        batch["index"] = index
        batch["input"] = input
        batch["partial_labels"] = partial_labels
        batch["full_labels"] = full_labels

        batch["mask"] = label_mask(
            input, partial_labels, self.testing, self.known_label
        )
        return batch

    def __len__(self):
        return len(self.ids)
