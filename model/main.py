import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from .layers import rms_norm, Attention, SwiGLU
from dataclasses import dataclass
from typing import List
from loguru import logger
import habana_frameworks.torch.core as htcore


@dataclass
class HRMConfig():
    vocab_size: int = 10
    hidden_size: int = 1024        # Dimension 
    dimension: int = 1024           # Same as hidden_size
    steps: int = 1000
    num_heads: int = 8
    num_kv_heads: int = 4
    pos_encodings: str = "rope"
    seq_len: int = 81    

    # Num of cycles and steps
    H_cycles: int = 2
    L_cycles: int = 2
    n_supervision: int = 16
    expansion: int = 5000       # Check what it do

    # Number of layers in encoder
    H_layers: int = 6
    L_layers: int = 6

    batch: int = 256
    epochs: int = 15

    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0


class EncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.self_attn = Attention(
            hidden_size = config.hidden_size,
            head_dim = config.hidden_size // config.num_heads,
            num_heads = config.num_heads,
            num_kv_heads = config.num_kv_heads,
            causal=False
        )

        # MLP Layer with activation
        self.mlp = SwiGLU(
            hidden_size = config.hidden_size,
            ffn_dim = config.hidden_size * 4,
            expansion=config.expansion
        )

        # normalization layer (RMS Norm)
        self.norm_eps = config.rms_norm_eps
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Post Norm
        hidden_states = rms_norm(hidden_states + self.self_attn(hidden_states), variance_epsilon=self.norm_eps)
        # FCC
        hidden_states = rms_norm(hidden_states + self.mlp(hidden_states), variance_epsilon=self.norm_eps)
        return hidden_states
    

class EncoderBlock(nn.Module):
    def __init__(self, layers: List):
        super().__init__()

        self.layers = torch.nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor, input_injection: torch.Tensor, **kwargs) -> torch.Tensor:
        # Input injection (add - elementwise)
        hidden_states = hidden_states + input_injection

        for layer in self.layers:
            hidden_states = layer(hidden_states=hidden_states, **kwargs)
        
        return hidden_states

# Main Class
class HRM(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        # Converts the input token to vector embeddings
        self.embed_scale = math.sqrt(self.config.hidden_size)

        # Initialize vector embedding
        self.embedding = nn.Embedding(self.config.vocab_size, self.config.dimension)
        
        # Initialize the input layer


        # Initialize L and H stack
        self.H_level = EncoderBlock(layers=[EncoderLayer(self.config) for _ in range(self.config.H_layers)])
        self.L_level = EncoderBlock(layers=[EncoderLayer(self.config) for _ in range(self.config.L_layers)])

        # Final linear layer
        self.logit_layer = nn.Linear(self.config.hidden_size, self.config.vocab_size)
        self.softmax = nn.Softmax(dim=-1)

    def stable_softmax(self, inputs: torch.Tensor):
        max_logits, _ = torch.max(inputs, dim=-1, keepdim=True)
        exp_num = torch.exp(inputs - max_logits)
        return exp_num / exp_num.sum(dim=-1, keepdim=True)

    def initialize_hidden_vectors(self):

        B, S, D = self.config.batch, self.config.seq_len, self.config.hidden_size

        # TODO: Try different initialization. torch.empty threw NaN issues
        z_L, z_H = torch.randn((B, S, D), dtype=torch.float32), torch.randn((B, S, D), dtype=torch.float32)

        return z_L, z_H

    def forward(self, z_L: torch.Tensor, z_H: torch.Tensor,  batch: int):
        inputs = self.embedding(batch)            # [B, S, D]

        # z_L, z_H = self.initialize_hidden_vectors(inputs)     # [B, S, D]

        with torch.no_grad():
            for i in range(self.config.H_cycles - 1):
                for j in range(self.config.L_cycles):
                    
                    z_L = self.L_level(z_L, z_H + inputs)
                
                z_H = self.H_level(z_L, z_H)

        assert not z_L.requires_grad and not z_H.requires_grad
            
        z_L = self.L_level(z_L, z_H + inputs)
        z_H = self.H_level(z_L, z_H)

        output = self.logit_layer(z_H)  # B, S, C   ; C is the number of digits

        # original softmax
        # logits = self.softmax(output)   # B, S, C   ; positive values 

        # stable softmax
        logits = self.stable_softmax(output)
        
        # Softmax is giving NaN
        # are we unnecessarily calculating all the numbers for loss or the ones with 0 value only
        # No ther are masking where the model everyother value except of 0
        return (z_L, z_H), logits
