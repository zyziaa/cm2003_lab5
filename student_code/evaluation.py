from collections import defaultdict
import torch
import warnings
import torch.nn.functional as F

from monai.metrics import HausdorffDistanceMetric
from monai.metrics import MeanIoU

def evaluate_all_metrics(model, data_loader, device, threshold=0.5, verbose=True):
    """
    Evaluate a binary (tumour / no tumour) segmentation model with the Dice score per volume.

    The model segments the 2D slices, but what matters clinically is the segmentation of the whole
    tumour of each patient. We therefore add up the true positives, false positives and false
    negatives over all slices of each volume and compute one Dice score per volume (patient). The
    result is the mean over the volumes. Use a validation loader that contains all slices of each
    volume (the default for get_brats_dataloader(..., "validation", ...)).

    Args:
        model (nn.Module): Model that outputs one logit per pixel, shape (B, 1, H, W).
        data_loader (DataLoader): Loader whose batches contain "image", "label" and "volume".
        device (torch.device): Device to run the model on.
        threshold (float): Probability threshold for a pixel to count as tumour.
        verbose (bool): Print the result.

    Returns:
        dict with "dice" (mean over volumes) and "dice_per_volume" (list).
    """
    model.eval()
    model.to(device)
    counts = defaultdict(lambda: torch.zeros(3, dtype=torch.float64))  # TP, FP, FN per volume
    hausdorff_distance = HausdorffDistanceMetric()
    meanIoU = MeanIoU()
    with torch.no_grad():
        for batch in data_loader:
            inputs, labels = batch["image"].to(device), batch["label"].to(device)
            preds = torch.sigmoid(model(inputs)) > threshold
            labels = labels > 0.5
            tp = (preds & labels).flatten(1).sum(1)
            fp = (preds & ~labels).flatten(1).sum(1)
            fn = (~preds & labels).flatten(1).sum(1)
            for v, t, p, n in zip(batch["volume"].tolist(), tp.cpu(), fp.cpu(), fn.cpu()):
                counts[v] += torch.stack([t, p, n]).double()

            outputs = F.one_hot(model(inputs).argmax(dim=1), num_classes=3).permute(0, 3, 1, 2)
            labels = F.one_hot(labels.long().squeeze(1), num_classes=3).permute(0, 3, 1, 2)
            hausdorff_distance(outputs, labels)
            meanIoU(outputs, labels)

    hd_val = hausdorff_distance.aggregate().item()
    mean_IoU_val = meanIoU.aggregate().item()


    dice_per_volume = []
    for tp, fp, fn in counts.values():
        if tp + fp + fn > 0:  # volumes without tumour and without predicted tumour are skipped
            dice_per_volume.append((2 * tp / (2 * tp + fp + fn)).item())
    dice = sum(dice_per_volume) / len(dice_per_volume) if dice_per_volume else float("nan")
    if verbose:
        print(f"Mean Dice per volume: {dice:.4f} ({len(dice_per_volume)} volumes), Haussdorf Distance: {hd_val}, Mean IoU: {mean_IoU_val}")

    
    


    return {"dice": dice, "dice_per_volume": dice_per_volume, "hausdorff_distance": hd_val, "mean_IoU": mean_IoU_val}

