"""Verbatim copy of the test-time 3D NMS from UWB-TWHP_baseline/test.py (commit 68eff3c).

test.py itself cannot be imported on Python < 3.12 (it uses a backslash inside an f-string), so the two
functions it uses for decoding are copied here unchanged.
"""
import torch


def box_iou_3d(boxes1, boxes2, eps=1e-7):
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

    lo1, hi1 = boxes1[:, :3], boxes1[:, 3:6]
    lo2, hi2 = boxes2[:, :3], boxes2[:, 3:6]

    vol1 = (hi1 - lo1).clamp(min=0).prod(dim=1)
    vol2 = (hi2 - lo2).clamp(min=0).prod(dim=1)

    inter_lo = torch.max(lo1[:, None, :], lo2[None, :, :])
    inter_hi = torch.min(hi1[:, None, :], hi2[None, :, :])
    inter = (inter_hi - inter_lo).clamp(min=0).prod(dim=2)

    union = vol1[:, None] + vol2[None, :] - inter
    return inter / union.clamp(min=eps)


def nms_3d_boxes(boxes, scores, iou_threshold):
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)

    order = scores.argsort(descending=True)
    keep = []

    while order.numel() > 0:
        current = order[0]
        keep.append(current)
        if order.numel() == 1:
            break

        rest = order[1:]
        ious = box_iou_3d(boxes[current].unsqueeze(0), boxes[rest]).squeeze(0)
        order = rest[ious <= iou_threshold]

    return torch.stack(keep)
