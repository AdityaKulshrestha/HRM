import torch 
from torch import nn
import torch.nn.functional as F
import habana_frameworks.torch.core as htcore



############### ORIGINAL IMPLEMENTATION ##########
def rotate_half(x: torch.Tensor):
    """Rotates half the hidden dims of the input"""
    x1 = x[..., x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    # q, k: [bs, seq_len, num_heads, head_dim]
    # cos, sin: [seq_len, seq_len]
    # Here as the video explained: https://www.youtube.com/watch?v=SMBkImDWOyQ&t=322s
    # Split the dimension of each token -> pass them separately, multiply element wise from the rotation matrix components

    orig_dtype = q.dtype
    q = q.to(cos.dtype)
    k = k.to(cos.dtype)

    q_embed = (q * cos.unsqueeze(-2)) + (rotate_half(q) * sin.unsqueeze(-2))
    k_embed = (k * cos.unsqueeze(-2)) + (rotate_half(k) * sin.unsqueeze(-2))

    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)

#################################################################################


def rms_norm(hidden_states: torch.Tensor, variance_epsilon: float) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)

    variance = hidden_states.square().mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + variance_epsilon)
    return hidden_states.to(input_dtype)


######################### LEARNING REPRESENTATION #####################################
def rotary_position_embedding(max_seq_len, dim):
    # Calculate the angle rates based on indices ->
    # Q - What are angle rates?
    angle_rates = 1 / torch.pow(10000, torch.arange(0, dim, 2).float() / dim)
    
    #  each index in the sequence have a special angle
    #  Q: Why do we multiple it by angle rates?
    angles = (torch.arange(max_seq_len).unsqueeze(1) * angle_rates.unsqueeze(0))

    # Stack the cosines and sines to be used for final multiplications
    position_encodings = torch.stack((angles.cos(), angles.sin()), dim=2).flatten(1)
    return position_encodings


def apply_rope_embeddings(embeddings, position_encodings):
    """Actually applies the position encodings (not embeddings)"""
    # Get the cos and sin separate from the stacked positional encoding
    cos_enc, sin_enc = position_encodings[..., 0::2].to(torch.device('hpu')), position_encodings[..., 1::2].to(torch.device('hpu'))

    # Apply the rotations, based on the rotation matrix
    # [cos0 -sin0]
    # [sin0  cos0]
    embeddings[..., 0::2] = embeddings[..., 0::2] * cos_enc - embeddings[..., 1::2] * sin_enc
    embeddings[..., 1::2] = embeddings[..., 1::2] * cos_enc + embeddings[..., 0::2] * sin_enc
    return embeddings


# B = Batch, D = dimension, S = Sequence Length, d = per head dim


class Attention(nn.Module):
    def __init__(self, hidden_size, head_dim, num_heads, num_kv_heads, seq_len=81, causal=False):
        super().__init__()

        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.output_size = head_dim * num_heads
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.kv_heads_dim = self.hidden_size // self.num_kv_heads
        self.causal = causal
        self.seq_len = seq_len          # TODO: Find better way for seq_len
        # Add Rotary Embedding
        self.rotary_emb_q = rotary_position_embedding(self.seq_len, self.hidden_size)
        self.rotary_emb_k = rotary_position_embedding(self.seq_len, self.head_dim * self.num_kv_heads)

        self.q = nn.Linear(self.hidden_size, self.head_dim * self.num_heads)                # [D, D]
        self.k = nn.Linear(self.hidden_size, self.head_dim * self.num_kv_heads)             # [D, D_kv] (D_kv = (D//n_h) * n_kv)
        self.v = nn.Linear(self.hidden_size, self.head_dim * self.num_kv_heads)             # [D, D_kv] (D_kv = (D//n_h) * n_kv)

        self.out = nn.Linear(self.hidden_size, self.hidden_size)

    
    def forward(self, x: torch.Tensor, pos: torch.Tensor = None):
        B, N, D = x.shape
        q = self.q(x)           # [D, D] x [B, S, D] = [B, S, D]
        k = self.k(x)           # [D, D] x [B, S, D] = [B, S, D]
        v = self.v(x)

        # TODO: Add positional embedding using the pos positional argument
        q = apply_rope_embeddings(q, self.rotary_emb_q)
        k = apply_rope_embeddings(k, self.rotary_emb_k)

        # This is where we should split it into [B, S, n_h, d]
        # Why at this stage - Each head should tend to it counter (Q -> K) in an independent format.
        q = q.view(B, N, self.num_heads, self.head_dim)     # [B, S, n_h, d]
        k = k.view(B, N, self.num_kv_heads, self.head_dim)     # [B, S, n_h, d]
        v = v.view(B, N, self.num_kv_heads, self.head_dim)     # [B, S, n_h, d]

        # At this point you also want to introduce the positional embedding
        
        # Using GQA -> Every Q is shared between multiple KV.
        q = q.transpose(1, 2).contiguous()    # [B, N,  n_q, d] -> [B,  n_q, N, d]
        k = k.transpose(1, 2).contiguous()    # [B, N, n_kv, d] -> [B, n_kv, N, d]   
        v = v.transpose(1, 2).contiguous()    # [B, N, n_kv, d] -> [B, n_kv, N, d]

        # Expanding K and V to match Q; st each Q is shared by multiple K and V
        k = k.repeat_interleave(self.num_heads // self.num_kv_heads, 1)    # Arg1 - Number of heads, Arg2 - Along which dimension
        v = v.repeat_interleave(self.num_heads // self.num_kv_heads, 1)    # Example [[2, 1], [1, 2]]; increase along dim1 = 2, 2 = 2, 4
        
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.view(B, N, D)
        out = self.out(out)
        return out


# Not the true correct code
class MSwiGLU(nn.Module):
    def __init__(self, hidden_size: int , ffn_dim: int, expansion: int = None):
        super().__init__()
        # SwiGLU(x) = (x.W1).sigmoid(x.W2)
        self.mlp1 = nn.Linear(hidden_size, ffn_dim)
        self.mlp2 = nn.Linear(hidden_size, ffn_dim)

    def forward(self, x: torch.Tensor):
        return self.mlp1(x) * torch.sigmoid(self.mlp2(x))
        

## Original paper code      
class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, ffn_dim: int, expansion: float = None):
        super().__init__()
        
        # Why 4x = Most LLM uses a upscaling of 4-10x, mostly preferring due to scaling laws
        self.gate_up_proj = nn.Linear(hidden_size, ffn_dim * 2, bias=False)     # Multiple by two because we chunk the output into two component
        self.down_proj = nn.Linear(ffn_dim, hidden_size, bias=False)            # One passes through SiLU and another does element wise multiplication with residual
    
    def forward(self, x: torch.Tensor):
        # But why chunking and now directly use the same up_sample
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up) 
