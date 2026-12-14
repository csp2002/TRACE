"""Prompt encoding that tolerates an ABSENT box, for SAM2.

When the reference slice has no foreground mask, there is no bounding box to give the prompt
encoder.  This module provides encode_prompts2, which handles that case by passing a single
point labelled -1 (the encoder's internal padding token) instead of a box.  When every sample
in the batch has a valid box, it reduces to a plain prompt_encoder(points=None, boxes=...) call.
"""
import torch

NO_BOX = -1.0          # a real box never has a negative coordinate


def has_box(box_torch):
    """(B,1,4), (B,2,2) or (B,4) -> (B,) bool."""
    b = box_torch.reshape(box_torch.shape[0], -1)
    return (b >= 0).all(dim=-1)


def encode_prompts2(prompt_encoder, box, device):
    """box: (B,4) / (B,1,4) / (B,2,2), rows of NO_BOX meaning 'absent'.

    Returns (sparse, dense) exactly as prompt_encoder would, so the caller substitutes this for a
    direct call and changes nothing else.  SAM2's encoder wants boxes shaped (B, 2, 2).
    """
    bt = torch.as_tensor(box, dtype=torch.float32, device=device)
    ok = has_box(bt)
    B = bt.shape[0]
    bt = bt.reshape(B, 2, 2)

    if bool(ok.all()):
        return prompt_encoder(points=None, boxes=bt, masks=None)

    dense = None
    s_b = None
    if bool(ok.any()):
        s_b, dense = prompt_encoder(points=None, boxes=bt[ok], masks=None)

    n_null = int((~ok).sum())
    pts = torch.zeros(n_null, 1, 2, device=device)
    lbl = -torch.ones(n_null, 1, device=device)
    s_n, d_n = prompt_encoder(points=(pts, lbl), boxes=None, masks=None)
    if dense is None:
        dense = d_n

    sparse = torch.empty(B, s_n.shape[1], s_n.shape[2], device=device, dtype=s_n.dtype)
    if s_b is not None:
        sparse[ok] = s_b.to(sparse.dtype)
    sparse[~ok] = s_n.to(sparse.dtype)
    # dense is the same no_mask_embed for every sample (masks=None throughout), so one row expands
    dense = dense[:1].expand(B, -1, -1, -1) if dense.shape[0] != B else dense
    return sparse, dense
