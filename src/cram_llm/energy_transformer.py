"""Phase 2 (Design C): Causal Energy Transformer Language Model.

Implements an autoregressive LLM built on Krotov & Hoover's Dense Associative
Memory / Energy Transformer formulation:
- Every layer performs explicit gradient descent on a joint scalar energy:
      E(g) = E_attn(g) + E_hopfield(g)
  where:
      E_attn(g)     = -(1 / beta) * sum_{h,t} logsumexp_{s <= t}(beta * q_{h,t}^T k_{h,s})
      E_hopfield(g) = -0.5 * sum_{t,m} ReLU(g_t @ xi_m^T)^2
- Uses the exact analytical negative energy gradient (via PyTorch SDPA + linear
  Hopfield projections) instead of double-backprop autograd, making multi-layer
  training fast and VRAM-friendly on a 6 GB Quadro P3000 (Pascal sm_61).
- Uses Rotary Position Embeddings (RoPE) so context length is decoupled from
  training sequence length and can extrapolate beyond training windows.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (fast, zero-mean-shift Lagrangian map)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Position Embeddings (RoPE) with on-the-fly sequence length extension."""

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"RoPE head dim must be even, got {dim}")
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device))  # (L, dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)  # (L, dim)
        self._cos = emb.cos().to(dtype=dtype)
        self._sin = emb.sin().to(dtype=dtype)
        self._cached_len = seq_len

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        offset: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = offset + seq_len
        if (
            self._cos is None
            or self._sin is None
            or needed > self._cached_len
            or self._cos.device != device
            or self._cos.dtype != dtype
        ):
            self._build_cache(needed, device, dtype)
        assert self._cos is not None and self._sin is not None
        return self._cos[offset:needed], self._sin[offset:needed]


def apply_repetition_penalty(
    logits: torch.Tensor, seen_ids: torch.Tensor, penalty: float = 1.0, window: int = 64
) -> torch.Tensor:
    """Apply Keskar et al. repetition penalty over the last `window` tokens."""
    if penalty == 1.0 or seen_ids.numel() == 0:
        return logits
    recent = seen_ids[:, -window:]
    logits = logits.clone()
    for b in range(logits.size(0)):
        uniq = recent[b].unique()
        vals = logits[b, uniq]
        logits[b, uniq] = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings to x of shape (B, H, L, d_head)."""
    cos_b = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, L, d_head)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    return (x * cos_b) + (_rotate_half(x) * sin_b)


class EnergyTransformerBlock(nn.Module):
    """Causal Energy Transformer block minimizing E_attn(g) + E_hopfield(g).

    Uses symmetric energy-attention projections (W_q = W_k = W_attn) with RoPE
    and a Dense Associative Memory Hopfield FFN (xi). Each step descends the
    analytical negative energy gradient:
        x <- x + step_size * (-grad_E_attn(g) - grad_E_hopfield(g))
    """

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 4,
        n_memories: int = 1024,
        beta: float | None = None,
        dropout: float = 0.0,
        asymmetric_attn: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.beta = (1.0 / math.sqrt(self.d_head)) if beta is None else beta
        self.asymmetric_attn = asymmetric_attn

        self.norm = RMSNorm(d_model)

        if asymmetric_attn:
            # v2: Separate Q/K/V/O projections eliminate symmetric q^T q self-echoing
            self.W_q = nn.Linear(d_model, d_model, bias=False)
            self.W_k = nn.Linear(d_model, d_model, bias=False)
            self.W_v = nn.Linear(d_model, d_model, bias=False)
            self.W_o = nn.Linear(d_model, d_model, bias=False)
        else:
            # v1: Shared symmetric projection W for pure Energy Transformer attention
            self.W_attn = nn.Linear(d_model, d_model, bias=False)

        self.rope = RotaryEmbedding(self.d_head)
        self.dropout = dropout

        # Hopfield memory bank (xi): n_memories stored patterns in R^{d_model}
        self.hopfield_xi = nn.Parameter(
            torch.randn(n_memories, d_model) / math.sqrt(d_model)
        )
        # Learnable per-block step scale (initialized to 1.0)
        self.alpha_attn = nn.Parameter(torch.tensor(1.0))
        self.alpha_hop = nn.Parameter(torch.tensor(1.0))

    def _project_heads(
        self, g: torch.Tensor, use_rope: bool = True, pos_offset: int = 0
    ) -> torch.Tensor:
        B, L, _ = g.shape
        q = self.W_attn(g).view(B, L, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, L, d_h)
        if use_rope:
            cos, sin = self.rope(L, g.device, g.dtype, offset=pos_offset)
            q = apply_rope(q, cos, sin)
        return q

    def energy(self, g: torch.Tensor, causal: bool = True, use_rope: bool = True) -> torch.Tensor:
        """Compute exact scalar energy E(g) = E_attn(g) + E_hopfield(g) per batch item."""
        B, L, _ = g.shape
        if self.asymmetric_attn:
            q = self.W_q(g).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
            k = self.W_k(g).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
            if use_rope:
                cos, sin = self.rope(L, g.device, g.dtype)
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.beta
        else:
            q = self._project_heads(g, use_rope=use_rope)  # (B, H, L, d_h)
            scores = torch.matmul(q, q.transpose(-2, -1)) * self.beta  # (B, H, L, L)
        if causal:
            mask = torch.triu(torch.ones(L, L, device=g.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))

        # Dense Associative Memory attention energy: -(1/beta) * sum log-sum-exp(beta * q^T k)
        e_attn = -(1.0 / self.beta) * torch.logsumexp(scores, dim=-1).sum(dim=(-1, -2))

        # Hopfield FFN energy: -0.5 * sum ReLU(g @ xi^T)^2
        mem_act = F.relu(F.linear(g, self.hopfield_xi))
        e_hop = -0.5 * mem_act.pow(2).sum(dim=(-1, -2))

        return e_attn + e_hop

    def _negative_energy_grad(
        self,
        g: torch.Tensor,
        causal: bool = True,
        use_rope: bool = True,
        past_kv: Any = None,
    ) -> tuple[torch.Tensor, Any]:
        """Compute analytical negative energy gradient -dE/dg with optional KV cache."""
        B, L, D = g.shape

        if self.asymmetric_attn:
            pos_offset = 0 if past_kv is None else past_kv[0].size(2)
            q = self.W_q(g).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
            k = self.W_k(g).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
            v = self.W_v(g).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
            if use_rope:
                cos, sin = self.rope(L, g.device, g.dtype, offset=pos_offset)
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
            if past_kv is not None:
                k_all = torch.cat([past_kv[0], k], dim=2)
                v_all = torch.cat([past_kv[1], v], dim=2)
            else:
                k_all, v_all = k, v
            use_causal_mask = causal and (past_kv is None or L > 1)
            attn_out = F.scaled_dot_product_attention(
                q,
                k_all,
                v_all,
                is_causal=use_causal_mask,
                scale=self.beta,
                dropout_p=self.dropout if self.training else 0.0,
            )
            attn_flat = attn_out.transpose(1, 2).contiguous().view(B, L, D)
            neg_grad_attn = self.W_o(attn_flat)
            new_kv: Any = (k_all, v_all)
        else:
            pos_offset = 0 if past_kv is None else past_kv.size(2)
            # 1. -dE_attn/dg via causal scaled dot-product attention + transpose projection
            q = self._project_heads(g, use_rope=use_rope, pos_offset=pos_offset)  # (B, H, L, d_h)
            k_all = q if past_kv is None else torch.cat([past_kv, q], dim=2)

            # When L == 1 with past_kv, the single new query attends to all cached keys (no mask needed)
            use_causal_mask = causal and (past_kv is None or L > 1)
            attn_out = F.scaled_dot_product_attention(
                q,
                k_all,
                k_all,
                is_causal=use_causal_mask,
                scale=self.beta,
                dropout_p=self.dropout if self.training else 0.0,
            )  # (B, H, L, d_h)
            if use_rope:
                # Apply inverse rotation (-sin) before projecting back via W_attn^T
                cos, sin = self.rope(L, g.device, g.dtype, offset=pos_offset)
                attn_out = apply_rope(attn_out, cos, -sin)
            attn_flat = attn_out.transpose(1, 2).contiguous().view(B, L, D)
            neg_grad_attn = F.linear(attn_flat, self.W_attn.weight.t())
            new_kv = k_all

        # 2. -dE_hopfield/dg = ReLU(g @ xi^T) @ xi
        mem_act = F.relu(F.linear(g, self.hopfield_xi))
        neg_grad_hop = F.linear(mem_act, self.hopfield_xi.t())

        return self.alpha_attn * neg_grad_attn + self.alpha_hop * neg_grad_hop, new_kv

    def forward(
        self,
        x: torch.Tensor,
        step_size: float = 0.1,
        n_steps: int = 1,
        causal: bool = True,
        use_rope: bool = True,
        past_kvs: list[torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Run `n_steps` of analytical gradient descent on the joint block energy."""
        new_kvs: list[torch.Tensor] = []
        for s in range(n_steps):
            g = self.norm(x)
            step_past = None if past_kvs is None else past_kvs[s]
            neg_grad, k_all = self._negative_energy_grad(
                g, causal=causal, use_rope=use_rope, past_kv=step_past
            )
            x = x + step_size * neg_grad
            if return_kv:
                new_kvs.append(k_all)
        if return_kv:
            return x, new_kvs
        return x


@dataclass
class EnergyLMConfig:
    """Configuration for the from-scratch Causal Energy Transformer LLM."""

    vocab_size: int = 512
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    n_memories: int = 1024
    max_seq_len: int = 256
    n_energy_steps: int = 1
    step_size: float = 0.25
    dropout: float = 0.0
    asymmetric_attn: bool = False
    tie_weights: bool = True
    grad_checkpoint: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EnergyLMConfig:
        return cls(**data)


class EnergyTransformerLM(nn.Module):
    """Autoregressive Language Model built from stacked EnergyTransformerBlocks."""

    def __init__(self, config: EnergyLMConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [
                EnergyTransformerBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    n_memories=config.n_memories,
                    dropout=config.dropout,
                    asymmetric_attn=config.asymmetric_attn,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for block in self.blocks:
            assert isinstance(block, EnergyTransformerBlock)
            if block.asymmetric_attn:
                for proj in (block.W_q, block.W_k, block.W_v, block.W_o):
                    nn.init.normal_(proj.weight, mean=0.0, std=0.02)
            else:
                nn.init.normal_(block.W_attn.weight, mean=0.0, std=0.02)
            nn.init.normal_(block.hopfield_xi, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass returning (logits, optional cross-entropy loss)."""
        x = self.tok_emb(input_ids)

        for block in self.blocks:
            if self.config.grad_checkpoint and self.training:
                x = checkpoint(
                    block,
                    x,
                    self.config.step_size,
                    self.config.n_energy_steps,
                    True,
                    True,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x,
                    step_size=self.config.step_size,
                    n_steps=self.config.n_energy_steps,
                    causal=True,
                    use_rope=True,
                )

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def energy_profile(self, input_ids: torch.Tensor) -> list[float]:
        """Measure per-step mean scalar energy across all layers for diagnostic plotting."""
        x = self.tok_emb(input_ids)
        energies: list[float] = []
        for block in self.blocks:
            assert isinstance(block, EnergyTransformerBlock)
            for _ in range(self.config.n_energy_steps):
                g = block.norm(x)
                energies.append(float(block.energy(g, causal=True, use_rope=True).mean().item()))
                x = block(x, step_size=self.config.step_size, n_steps=1, causal=True, use_rope=True)
            # Also record post-block energy
            energies.append(
                float(block.energy(block.norm(x), causal=True, use_rope=True).mean().item())
            )
        return energies

    @torch.no_grad()
    def forward_cached(
        self,
        input_ids: torch.Tensor,
        past_kvs: list[list[torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[list[torch.Tensor]]]:
        """Single-step or prefill forward pass returning (logits, updated_kv_cache)."""
        x = self.tok_emb(input_ids)
        new_kvs: list[list[torch.Tensor]] = []
        for idx, block in enumerate(self.blocks):
            assert isinstance(block, EnergyTransformerBlock)
            block_past = None if past_kvs is None else past_kvs[idx]
            x, block_kv = block(
                x,
                step_size=self.config.step_size,
                n_steps=self.config.n_energy_steps,
                causal=True,
                use_rope=True,
                past_kvs=block_past,
                return_kv=True,
            )
            new_kvs.append(block_kv)
        logits = self.lm_head(self.final_norm(x))
        return logits, new_kvs

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 40,
        repetition_penalty: float = 1.0,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressively sample tokens (O(L) per token when use_cache=True)."""
        self.eval()
        idx = prompt_ids
        past_kvs: list[list[torch.Tensor]] | None = None

        for step in range(max_new_tokens):
            if use_cache:
                step_in = idx if step == 0 else idx[:, -1:]
                logits, past_kvs = self.forward_cached(step_in, past_kvs=past_kvs)
            else:
                idx_cond = idx[:, -(self.config.max_seq_len * 2) :]
                logits, _ = self(idx_cond)
            next_logits = apply_repetition_penalty(logits[:, -1, :], idx, penalty=repetition_penalty)

            if temperature <= 0.0:
                next_id = next_logits.argmax(dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None and top_k < next_logits.size(-1):
                    v, _ = torch.topk(next_logits, top_k)
                    next_logits = next_logits.masked_fill(next_logits < v[:, [-1]], float("-inf"))
                probs = F.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_id], dim=1)
        return idx
