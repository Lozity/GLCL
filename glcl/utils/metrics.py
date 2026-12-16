"""Recognition and calibration metrics for both datasets."""

import numpy as np
import torch
from torchmetrics.classification import BinaryCalibrationError


def evaluate_logits(logits, targets):
    """Compute the four reported metrics on CPU in their original units."""
    logits = logits.detach().cpu().float()
    targets = (targets.cpu() > 0).long()
    pred = torch.cat((logits, targets.float()), dim=1).numpy()
    probs = torch.sigmoid(logits) if logits.max() >= 1 or logits.min() <= 0 else logits
    return {
        "mAP": float(Compute_mAP_VOC2012(pred, targets.size(1))),
        "ACE": compute_ace_multi(probs, targets),
        "ECE": BinaryCalibrationError(n_bins=15, norm="l1")(probs, targets).item(),
        "MCE": BinaryCalibrationError(n_bins=15, norm="max")(probs, targets).item(),
    }


def ComputeAP_VOC(recall, precision):
    """Compute AP with VOC standard"""

    rec, prec = (
        np.concatenate(([0.0], recall, [1.0])),
        np.concatenate(([0.0], precision, [0.0])),
    )
    for index in range(prec.size - 1, 0, -1):
        prec[index - 1] = np.maximum(prec[index - 1], prec[index])
    index = np.where(rec[1:] != rec[:-1])[0]
    return np.sum((rec[index + 1] - rec[index]) * prec[index + 1])


def Compute_mAP_VOC2012(prediction, classNum):
    """Compute mAP with VOC2012 standard"""

    Confidence, GroundTruth = (
        prediction[:, :classNum],
        prediction[:, classNum:].astype(np.int32),
    )
    APs, TP, FP = [], np.zeros(GroundTruth.shape[0]), np.zeros(GroundTruth.shape[0])

    for classId in range(classNum):
        sortedLabel = [
            GroundTruth[index][classId] for index in np.argsort(-Confidence[:, classId])
        ]
        for index in range(GroundTruth.shape[0]):
            TP[index], FP[index] = (sortedLabel[index] > 0), (sortedLabel[index] <= 0)

        objectNum, TP, FP = sum(TP), np.cumsum(TP), np.cumsum(FP)
        recall, precision = (
            TP / max(1, float(objectNum)),
            TP / np.maximum(TP + FP, np.finfo(np.float64).eps),
        )
        APs += [ComputeAP_VOC(recall, precision)]

    return np.mean(APs)


def compute_ace_multi(logits, labels, bins=15):
    """Adaptive calibration error over flattened label probabilities."""
    sorted_logits = logits.flatten().sort()

    logits_ = sorted_logits.values
    labels_ = labels.flatten()[sorted_logits.indices]

    count = logits_.size()[0]
    bin_size = max(1, count // bins)

    logits_ = logits_.split(bin_size)
    labels_ = labels_.split(bin_size)

    ace = torch.zeros(1)

    for labels_in_bin, confidence_in_bin in zip(labels_, logits_):
        accuracy_in_bin = (
            (torch.abs(confidence_in_bin - labels_in_bin) <= 0.5).float().mean()
        )
        confidence_in_bin[confidence_in_bin < 0.5] = (
            1 - confidence_in_bin[confidence_in_bin < 0.5]
        )
        avg_confidence_in_bin = confidence_in_bin.mean()

        ace += (
            torch.abs(avg_confidence_in_bin - accuracy_in_bin)
            * labels_in_bin.size()[0]
            / count
        )

    return ace.item()


class AverageMeter(object):
    """Compute current value, sum and average"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val, self.avg, self.sum, self.count = 0, 0, 0, 0

    def update(self, val, num=1):
        self.val = val
        self.sum += val * num
        self.count += num
        self.avg = float(self.sum) / self.count if self.count != 0 else 0


def compute_classwise_ace_multi(logits, labels, bins=15):
    classwise_ace = []
    for i in range(logits.shape[1]):
        classwise_logits = logits[:, i]
        classwise_labels = labels[:, i]
        sorted_logits = classwise_logits.flatten().sort()
        logits_ = sorted_logits.values
        labels_ = classwise_labels.flatten()[sorted_logits.indices]
        count = logits_.size()[0]
        bin_size = max(1, count // bins)
        logits_ = logits_.split(bin_size)
        labels_ = labels_.split(bin_size)
        ace = torch.zeros(1)
        for labels_in_bin, confidence_in_bin in zip(labels_, logits_):
            accuracy_in_bin = (
                (torch.abs(confidence_in_bin - labels_in_bin) <= 0.5).float().mean()
            )
            confidence_in_bin[confidence_in_bin < 0.5] = (
                1 - confidence_in_bin[confidence_in_bin < 0.5]
            )
            avg_confidence_in_bin = confidence_in_bin.mean()
            ace += (
                torch.abs(avg_confidence_in_bin - accuracy_in_bin)
                * labels_in_bin.size()[0]
                / count
            )
        classwise_ace.append(ace.item())
    return torch.mean(torch.tensor(classwise_ace))


def compute_classwise_ece_multi(logits, labels, bins=15):
    bin_boundaries = torch.linspace(0, 1, bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    classwise_ece = []
    for i in range(logits.shape[1]):
        classwise_logits = logits[:, i]
        classwise_labels = labels[:, i]
        ece = torch.zeros(1)
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = classwise_logits.gt(bin_lower.item()) * classwise_logits.le(
                bin_upper.item()
            )
            prop_in_bin = in_bin.float().mean()
            if prop_in_bin.item() > 0.0:
                labels_in_bin = classwise_labels[in_bin]
                confidence_in_bin = classwise_logits[in_bin]
                accuracy_in_bin = (
                    (torch.abs(confidence_in_bin - labels_in_bin) <= 0.5).float().mean()
                )
                confidence_in_bin[confidence_in_bin < 0.5] = (
                    1 - confidence_in_bin[confidence_in_bin < 0.5]
                )
                avg_confidence_in_bin = confidence_in_bin.mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        classwise_ece.append(ece.item())
    return torch.mean(torch.tensor(classwise_ece)).item()


def compute_classwise_mce_multi(logits, labels, bins=15):
    bin_boundaries = torch.linspace(0, 1, bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    classwise_mce = []
    for i in range(logits.shape[1]):
        classwise_logits = logits[:, i]
        classwise_labels = labels[:, i]
        mce = torch.zeros(1)
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = classwise_logits.gt(bin_lower.item()) * classwise_logits.le(
                bin_upper.item()
            )
            prop_in_bin = in_bin.float().mean()
            if prop_in_bin.item() > 0.0:
                labels_in_bin = classwise_labels[in_bin]
                confidence_in_bin = classwise_logits[in_bin]
                accuracy_in_bin = (
                    (torch.abs(confidence_in_bin - labels_in_bin) <= 0.5).float().mean()
                )
                confidence_in_bin[confidence_in_bin < 0.5] = (
                    1 - confidence_in_bin[confidence_in_bin < 0.5]
                )
                avg_confidence_in_bin = confidence_in_bin.mean()
                mce = torch.max(avg_confidence_in_bin - accuracy_in_bin, mce)
        classwise_mce.append(mce.item())
    return torch.mean(torch.tensor(classwise_mce)).item()


class AveragePrecisionMeter:
    """Accumulate a complete split on CPU for ranking and calibration."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.scores = []
        self.targets = []

    def add(self, output, target):
        self.scores.append(output.detach().float().cpu())
        self.targets.append((target.detach().cpu() > 0).long())

    def tensors(self):
        return torch.cat(self.scores), torch.cat(self.targets)

    @staticmethod
    def recognition(scores, targets, topk=None):
        predicted = scores >= 0
        if topk is not None:
            indices = scores.topk(min(topk, scores.size(1)), dim=1).indices
            predicted &= torch.zeros_like(predicted).scatter_(1, indices, True)
        hits = (predicted & targets.bool()).sum(0).float()
        num_pred = predicted.sum(0).clamp_min(1)
        num_true = targets.sum(0)
        op = hits.sum() / num_pred.sum()
        ore = hits.sum() / num_true.sum().clamp_min(1)
        cp = (hits / num_pred).mean()
        cr = (hits / num_true.clamp_min(1)).mean()

        def f1(p, r):
            return 2 * p * r / (p + r).clamp_min(1e-12)

        return dict(
            OP=op.item(),
            OR=ore.item(),
            OF1=f1(op, ore).item(),
            CP=cp.item(),
            CR=cr.item(),
            CF1=f1(cp, cr).item(),
        )

    def summary(self):
        scores, targets = self.tensors()
        metrics = evaluate_logits(scores, targets)
        metrics.update(self.recognition(scores, targets))
        metrics.update(
            {f"{k}@3": v for k, v in self.recognition(scores, targets, 3).items()}
        )
        probs = scores.sigmoid() if scores.max() >= 1 or scores.min() <= 0 else scores
        metrics.update(
            mACE=compute_classwise_ace_multi(probs, targets).item(),
            mECE=compute_classwise_ece_multi(probs, targets),
            mMCE=compute_classwise_mce_multi(probs, targets),
        )
        return metrics
