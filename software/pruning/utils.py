"""
Pruning utilities for KAHP.

Provides helper functions for sparsity analysis, mask management,
and reporting.
"""

import torch
import torch.nn as nn
import numpy as np
from collections import OrderedDict


def analyze_model_sparsity(model, detailed=True):
    """
    Analyze and print sparsity statistics for all layers in the model.
    
    Args:
        model: PyTorch model
        detailed: If True, print per-layer stats
    
    Returns:
        dict with overall and per-layer sparsity info
    """
    stats = {}
    total_params = 0
    total_zeros = 0
    total_conv_params = 0
    total_conv_zeros = 0

    for name, param in model.named_parameters():
        n_params = param.numel()
        n_zeros = (param.data == 0).sum().item()
        sparsity = n_zeros / n_params if n_params > 0 else 0
        
        total_params += n_params
        total_zeros += n_zeros
        
        is_conv = 'conv' in name and 'weight' in name
        if is_conv:
            total_conv_params += n_params
            total_conv_zeros += n_zeros
        
        stats[name] = {
            'params': n_params,
            'zeros': n_zeros,
            'sparsity': sparsity,
            'shape': list(param.shape),
            'is_conv': is_conv,
        }

    overall_sparsity = total_zeros / total_params if total_params > 0 else 0
    conv_sparsity = total_conv_zeros / total_conv_params if total_conv_params > 0 else 0

    if detailed:
        print("\n" + "=" * 80)
        print("Model Sparsity Analysis")
        print("=" * 80)
        print(f"{'Layer':<45} {'Shape':<20} {'Params':>8} {'Zeros':>8} {'Sparsity':>8}")
        print("-" * 80)
        for name, s in stats.items():
            if s['is_conv']:
                shape_str = str(s['shape'])
                print(f"{name:<45} {shape_str:<20} {s['params']:>8} "
                      f"{s['zeros']:>8} {s['sparsity']:>7.1%}")
        print("-" * 80)
        print(f"{'Conv layers total':<45} {'':<20} {total_conv_params:>8} "
              f"{total_conv_zeros:>8} {conv_sparsity:>7.1%}")
        print(f"{'All parameters total':<45} {'':<20} {total_params:>8} "
              f"{total_zeros:>8} {overall_sparsity:>7.1%}")
        print("=" * 80)

    return {
        'per_layer': stats,
        'total_params': total_params,
        'total_zeros': total_zeros,
        'overall_sparsity': overall_sparsity,
        'conv_params': total_conv_params,
        'conv_zeros': total_conv_zeros,
        'conv_sparsity': conv_sparsity,
    }


def apply_masks_to_model(model, column_masks, kernel_masks, nm_masks=None):
    """
    Re-apply pruning masks to the model after gradient updates during
    fine-tuning, ensuring pruned weights stay zero.

    Handles multiple mask formats:
    - column_masks: P0/P1 pattern masks [Cout, Cin, 3, 3] for 3×3 layers
    - kernel_masks: Kernel validity masks [Cout] for 3×3 layers
    - nm_masks: N:M pruning masks [Cout, Cin] for 1×1 layers
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            weight = module.weight.data

            # Apply P0/P1 diagonal pattern mask (3×3 layers)
            if name in column_masks:
                col_mask = column_masks[name].to(weight.device)
                if col_mask.dim() == 4 and col_mask.shape == weight.shape:
                    # New format: full [Cout, Cin, 3, 3] mask
                    weight *= col_mask
                elif col_mask.dim() == 3:
                    # Legacy format: [Cout, Kh, Kw] broadcast across Cin
                    weight *= col_mask.unsqueeze(1).expand_as(weight)

            # Apply kernel mask (3×3 layers)
            if name in kernel_masks:
                kern_mask = kernel_masks[name].to(weight.device)
                weight *= kern_mask.view(-1, 1, 1, 1).expand_as(weight)

            # Apply N:M mask (1×1 layers)
            if nm_masks and name in nm_masks:
                nm_mask = nm_masks[name].to(weight.device)
                weight *= nm_mask.view(weight.shape[0], weight.shape[1], 1, 1)


def count_nonzero_params(model):
    """Count total and non-zero parameters in the model."""
    total = 0
    nonzero = 0
    for param in model.parameters():
        total += param.numel()
        nonzero += (param.data != 0).sum().item()
    return total, nonzero


def compute_compression_ratio(model):
    """Compute compression ratio (total params / non-zero params)."""
    total, nonzero = count_nonzero_params(model)
    return total / nonzero if nonzero > 0 else float('inf')


def compare_pruning_methods(column_masks, kernel_masks, conv_layers):
    """
    Compare index overhead of KAHP vs N:M pruning vs pattern-based pruning.
    
    Prints a comparison table matching the paper's evaluation format.
    """
    print("\n" + "=" * 70)
    print("Index Overhead Comparison: KAHP vs N:M vs Pattern-based")
    print("=" * 70)
    print(f"{'Layer':<30} {'KAHP bits':>10} {'N:M bits':>10} {'Reduction':>10}")
    print("-" * 70)
    
    total_kahp = 0
    total_nm = 0
    
    for name in conv_layers:
        conv = conv_layers[name]
        C_out, C_in, K_h, K_w = conv.weight.data.shape
        
        # KAHP: column bitmap + kernel bitmap
        kahp = 0
        if name in column_masks:
            kahp += column_masks[name].numel()
        if name in kernel_masks:
            kahp += kernel_masks[name].numel()
        
        # N:M (2:4): 4 index bits per group of 4 elements
        total_elements = C_out * C_in * K_h * K_w
        nm = (total_elements // 4) * 4
        
        reduction = (1.0 - kahp / nm) * 100 if nm > 0 else 0
        total_kahp += kahp
        total_nm += nm
        
        print(f"{name:<30} {kahp:>10} {nm:>10} {reduction:>9.1f}%")
    
    total_reduction = (1.0 - total_kahp / total_nm) * 100 if total_nm > 0 else 0
    print("-" * 70)
    print(f"{'TOTAL':<30} {total_kahp:>10} {total_nm:>10} {total_reduction:>9.1f}%")
    print("=" * 70)
    print(f"\nTarget from paper: 88.7% reduction on ResNet-20")
