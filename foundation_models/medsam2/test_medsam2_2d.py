# -*- coding: utf-8 -*-
"""
MedSAM2 2D test script.
Evaluate the performance of the trained model.
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sam2.build_sam import build_sam2
from training.dataset.medsam2_2d_dataset import MedSAM2_2D_Dataset
from training.model.medsam2_with_trace import MedSAM2_with_TRACE
from training.model.trace import TRACE
from torch.utils.data import DataLoader


def compute_metrics(pred, target, smooth=1e-6):
    """
    Compute IoU and Dice scores.
    
    Args:
        pred: predicted binary mask, shape (H, W) or (1, H, W)
        target: ground-truth binary mask, shape (H, W) or (1, H, W)
        smooth: smoothing constant
    
    Returns:
        iou: IoU score
        dice: Dice score
    """
    # Ensure input is a 1-D array
    if len(pred.shape) > 2:
        pred = pred.flatten()
    else:
        pred = pred.flatten()
    
    if len(target.shape) > 2:
        target = target.flatten()
    else:
        target = target.flatten()
    
    # Ensure mask is binary
    pred = (pred > 0.5).astype(np.float32)
    target = (target > 0.5).astype(np.float32)
    
    # Compute intersection
    intersection = np.sum(pred * target)
    
    # Compute total
    total = np.sum(pred) + np.sum(target)
    
    # Compute union
    union = total - intersection
    
    # Compute IoU
    iou = (intersection + smooth) / (union + smooth)
    
    # Compute Dice coefficient
    dice = (2. * intersection + smooth) / (total + smooth)
    
    return iou, dice



class VanillaMedSAM2(torch.nn.Module):
    """Baseline (no-refinement) wrapper for SAM2Base.

    Single-mask decoder output prompted by a bounding box.  Image encoder,
    sam_prompt_encoder(boxes=...), mask decoder, bilinear upsample to
    image_size.  The reference image and GT are accepted in the signature
    (so eval_model_trace can call both arms uniformly) but ignored -- the
    reference reaches the model only as the box prompt.

    Returns a dict with "final" so the caller reads out["final"] for either arm.
    """

    def __init__(self, sam2_model):
        super().__init__()
        self.sam2_model = sam2_model

    def forward(self, images, boxes, ref_images=None, ref_gts=None, image_size=512):
        from _prompt_util2 import encode_prompts2
        B = images.shape[0]
        backbone_out = self.sam2_model.forward_image(images)
        _, vision_feats, _, feat_sizes = self.sam2_model._prepare_backbone_features(backbone_out)
        fH, fW = feat_sizes[-1]
        image_embed = vision_feats[-1].permute(1, 2, 0).view(B, self.sam2_model.hidden_dim, fH, fW)
        if self.sam2_model.use_high_res_features_in_sam and len(vision_feats) > 1:
            high_res_feats = [
                vision_feats[i].permute(1, 2, 0).view(
                    vision_feats[i].size(1), vision_feats[i].size(2), *feat_sizes[i])
                for i in range(len(vision_feats) - 1)
            ]
        else:
            high_res_feats = None

        bt = torch.as_tensor(boxes, dtype=torch.float32, device=images.device)
        if bt.dim() == 2 and bt.shape[1] == 4:
            bt = bt.reshape(B, 2, 2)
        sparse, dense = encode_prompts2(self.sam2_model.sam_prompt_encoder, bt, images.device)

        low_res_masks, _, _, _ = self.sam2_model.sam_mask_decoder(
            image_embeddings=image_embed,
            image_pe=self.sam2_model.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
            repeat_image=False,
            high_res_features=high_res_feats,
        )
        logits = F.interpolate(low_res_masks, size=(image_size, image_size),
                               mode="bilinear", align_corners=False)
        return {"final": logits}


def eval_model_trace(model, dataloader, device, image_size=512):
    """Evaluate the MedSAM2 + TRACE wrapper model via the standard
    MedSAM2_2D_Dataset DataLoader. Returns (avg_iou, avg_dice)."""
    model.eval()
    total_iou = 0.0
    total_dice = 0.0
    num_samples = 0
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            bboxes = batch['bbox'].cpu().numpy()
            if 'ref_image' not in batch or 'ref_gt' not in batch:
                raise ValueError("Dataset must return 'ref_image' and 'ref_gt' for the TRACE variant")
            ref_images = batch['ref_image'].to(device)
            ref_gts = batch['ref_gt'].to(device)
            outputs = model(images, bboxes, ref_images, ref_gts, image_size=image_size)
            pred_masks = torch.sigmoid(outputs['final'])
            pred_np = pred_masks.cpu().numpy()
            target_np = masks.cpu().numpy()
            for i in range(pred_np.shape[0]):
                iou, dice = compute_metrics(pred_np[i, 0], target_np[i, 0])
                total_iou += iou
                total_dice += dice
                num_samples += 1
    avg_iou = total_iou / num_samples if num_samples > 0 else 0.0
    avg_dice = total_dice / num_samples if num_samples > 0 else 0.0
    return avg_iou, avg_dice


def main():
    parser = argparse.ArgumentParser(description="Test MedSAM2 on 2D medical images")
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        choices=["kits", "pancreas", "lits", "colon"],
        help="Dataset name"
    )
    parser.add_argument(
        "--ref_type",
        type=str,
        default="middle",
        choices=["middle", "neighbor"],
        help="Reference slice type: middle or neighbor"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Checkpoint path (relative to MedSAM2 root or absolute path)"
    )
    parser.add_argument(
        "--cfg",
        type=str,
        default="configs/sam2.1_hiera_t512.yaml",
        help="Model config file (relative to MedSAM2 root)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device to use"
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=512,
        help="Image size for testing"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for the eval DataLoader"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="Data-loading workers for the eval DataLoader"
    )
    parser.add_argument(
        "--bbox_shift",
        type=int,
        default=10,
        help="Random widening of the box prompt in pixels per side (0 = exact box)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for the box widening (the draws also depend on --batch_size and --num_workers)"
    )
    parser.add_argument(
        "--use_trace",
        action="store_true",
        help="Evaluate MedSAM2 + TRACE; default is baseline MedSAM2."
    )
    parser.add_argument(
        "--model_ckpt",
        type=str,
        default="",
        help="Path to the trained MedSAM2 + TRACE checkpoint (only used with --use_trace)."
    )
    parser.add_argument(
        "--refine_iters",
        type=int,
        default=3,
        help="Refinement iterations for TRACE (default: 3, only used with --use_trace)."
    )

    args = parser.parse_args()

    device = torch.device(args.device)

    # Seed the RNGs (the box widening draws from Python's random).
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Build the model
    medsam2_root = os.path.dirname(os.path.abspath(__file__))
    _data_root = os.path.join(medsam2_root, '..', '..', '2D_data')

    # Resolve the checkpoint path
    if os.path.isabs(args.checkpoint):
        checkpoint_path = args.checkpoint
    else:
        checkpoint_path = os.path.join(medsam2_root, args.checkpoint)

    print(f"Loading model from {checkpoint_path}")
    print(f"Using config: {args.cfg}")

    sam2_model = build_sam2(
        config_file=args.cfg,
        ckpt_path=checkpoint_path,
        device=device,
        mode="eval"
    )

    if args.use_trace:
        if not args.model_ckpt:
            raise ValueError("--use_trace requires --model_ckpt to point at a trained MedSAM2 + TRACE checkpoint.")
        class _RefinementConfig:
            classifier = None
        refinement_module = TRACE(_RefinementConfig(), img_size=args.image_size, pretrained=True)
        model = MedSAM2_with_TRACE(
            sam2_model=sam2_model,
            refinement=refinement_module,
            refine_iters=args.refine_iters,
            detach_between_iters=True,
        )
        print(f"Loading trained MedSAM2 + TRACE checkpoint from {args.model_ckpt}")
        trace_ckpt = torch.load(args.model_ckpt, map_location=device)
        model.load_state_dict(trace_ckpt.get("model", trace_ckpt), strict=False)
        model = model.to(device)
        model.eval()
        dataset_dir = os.path.join(_data_root, args.data)
        test_dataset = MedSAM2_2D_Dataset(
            base_dir=dataset_dir,
            mode="test",
            ref_type=args.ref_type,
            image_size=args.image_size,
            bbox_shift=args.bbox_shift,
            use_augmentation=False,
        )
        print(f"Test samples: {len(test_dataset)}")
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        print(f"\n{'='*50}\nEvaluating MedSAM2 + TRACE on {args.data} ({args.ref_type})\n{'='*50}")
        avg_iou, avg_dice = eval_model_trace(model, test_dataloader, device, image_size=args.image_size)
        num_samples_for_log = len(test_dataset)
    else:
        # Baseline path: VanillaMedSAM2 wrapper scored via MedSAM2_2D_Dataset,
        # which looks up the reference slice for either protocol.
        model = VanillaMedSAM2(sam2_model)
        model = model.to(device)
        model.eval()
        dataset_dir = os.path.join(_data_root, args.data)
        test_dataset = MedSAM2_2D_Dataset(
            base_dir=dataset_dir,
            mode="test",
            ref_type=args.ref_type,
            image_size=args.image_size,
            bbox_shift=args.bbox_shift,
            use_augmentation=False,
        )
        print(f"Test samples: {len(test_dataset)}")
        test_dataloader = DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        print(f"\n{'='*50}\nEvaluating baseline MedSAM2 on {args.data} ({args.ref_type})\n{'='*50}")
        avg_iou, avg_dice = eval_model_trace(model, test_dataloader, device, image_size=args.image_size)
        num_samples_for_log = len(test_dataset)
    
    print(f"\n{'='*50}")
    print(f"Evaluation Results:")
    print(f"{'='*50}")
    print(f"Average IoU: {avg_iou:.4f}")
    print(f"Average Dice: {avg_dice:.4f}")
    print(f"{'='*50}\n")
    
    # Save the results
    results = {
        "dataset": args.data,
        "ref_type": args.ref_type,
        "use_trace": bool(args.use_trace),
        "checkpoint": checkpoint_path,
        "model_ckpt": args.model_ckpt if args.use_trace else None,
        "avg_iou": float(avg_iou),
        "avg_dice": float(avg_dice),
        "num_samples": int(num_samples_for_log),
    }

    results_dir = os.path.join(medsam2_root, "results")
    os.makedirs(results_dir, exist_ok=True)
    suffix = "with_TRACE" if args.use_trace else "baseline"
    results_file = os.path.join(results_dir, f"results_{args.data}_{args.ref_type}_{suffix}.json")
    
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to {results_file}")


if __name__ == "__main__":
    main()
