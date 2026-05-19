import torch.nn as nn
import torch.nn.functional as F
import torch
import numpy as np
import math

class ATT_item(nn.Module):
    """
    A deep neural network for the reverse diffusion preocess.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.time_emb_dim = config['embedding_size']
        self.embedding_dim = config['embedding_size']
        self.emb_layer = nn.Linear(self.time_emb_dim, self.time_emb_dim)
        self.w_q = nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
        self.w_k = nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
        self.w_v = nn.Linear(self.embedding_dim, self.embedding_dim, bias=False)
        self.ln_kv = nn.LayerNorm(self.embedding_dim, elementwise_affine=False)
        
    def forward(self, noise_emb, t_emb, v_emb,timesteps):
        time_emb = self.timestep_embedding(timesteps, self.time_emb_dim).to(noise_emb.device)
        emb = self.emb_layer(time_emb)
        
        kv_seq = torch.stack([emb, t_emb, v_emb], dim=1)  # [bs, 3, d]
        kv_seq = self.ln_kv(kv_seq)

        q = self.w_q(noise_emb).unsqueeze(1)                          # [bs, 1, d]
        k = self.w_k(kv_seq)                                    # [bs, 3, d]
        v = self.w_v(kv_seq)                                    # [bs, 3, d]

        scale = self.embedding_dim ** -0.5
        attn = torch.softmax(q @ k.transpose(-1, -2) * scale, dim=-1)  # [bs, 1, 3]
        all_emb = (attn @ v).squeeze(1)   
        
        return all_emb
    
    def timestep_embedding(self, timesteps, dim):
        """
        This matches the implementation in Denoising Diffusion Probabilistic Models:
        From Fairseq.
        Build sinusoidal embeddings.
        This matches the implementation in tensor2tensor, but differs slightly
        from the description in Section 3.5 of "Attention Is All You Need".
        """
        assert len(timesteps.shape) == 1
#         ipdb.set_trace()
        
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
        emb = emb.to(device=timesteps.device)
        emb = timesteps.float()[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if dim % 2 == 1:  # zero pad
            emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
        return emb