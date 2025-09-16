import torch
import torch.nn as nn
import torch.nn.functional as F
import habana_frameworks.torch.core as htcore


def mask_index(inputs: torch.Tensor, targets: torch.Tensor):
    return torch.where(inputs != 0, -100, targets)

def total_parameters(model: nn.Module):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)