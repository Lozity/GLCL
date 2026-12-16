import hashlib
import random

import numpy as np
import torch


def get_unk_mask_indices(image, testing, num_labels, known_labels, epoch=1):
    if testing and known_labels == 0:
        return list(range(num_labels))
    if testing:
        # for consistency across epochs and experiments, seed using hashed image array
        rng = random.Random(hashlib.sha1(np.asarray(image).tobytes()).hexdigest())
        unk_mask_indices = rng.sample(
            range(num_labels), (num_labels - int(known_labels))
        )
    else:
        rng = random
        # sample random number of known labels during training
        if known_labels > 0:
            num_known = random.randint(0, int(num_labels * 0.75))
        else:
            num_known = 0

        unk_mask_indices = rng.sample(range(num_labels), (num_labels - num_known))

    return unk_mask_indices


def label_mask(image, labels, testing, known_labels):
    indices = get_unk_mask_indices(image, testing, len(labels), known_labels)
    mask = torch.from_numpy(labels).clone()
    mask.scatter_(0, torch.as_tensor(indices, dtype=torch.long), -1)
    return mask
