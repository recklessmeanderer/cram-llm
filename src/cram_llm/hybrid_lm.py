"""Phase 3 (Design C Unification): Hybrid Energy Transformer + Latent CRAM LLM.

Unifies:
- Phase 2 Causal Energy Transformer blocks (Dense Associative Memory attention
  with RoPE + Hopfield FFN energy descent for arbitrary sequence lengths L)
- Phase 1 CRAM (Compact Reasoning Associative Memory) operating in a strictly
  causal per-token latent slot workspace (M slots x C discrete latent states),
  decoupled from sequence length L so context length is never capped.

At inference time, the Latent CRAM layer supports adaptive test-time compute:
you can increase `cram_steps` beyond training depth and halt early when the
slot mean-field free energy converges.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from cram_llm.energy_transformer import (
    EnergyTransformerBlock,
    RMSNorm,
    apply_repetition_penalty,
)


class LatentCRAMReasoningLayer(nn.Module):
    """Strictly causal Latent CRAM energy-descent block for sequence hidden states.

    Projects each token's causal hidden representation g_t into M latent slots
    (each over C states), runs K damped mean-field free-energy descent steps
    using a symmetric zero-diagonal pairwise kernel K_{ij}, and gates the
    converged slot distribution back into the residual stream.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_slots: int = 16,
        num_states: int = 8,
        cram_steps: int = 4,
        cram_lr: float = 0.4,
        beta_start: float = 0.5,
        beta_end: float = 1.5,
        init_gate: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots
        self.num_states = num_states
        self.cram_steps = cram_steps
        self.cram_lr = cram_lr
        self.beta_start = beta_start
        self.beta_end = beta_end

        slot_dim = num_slots * num_states
        self.norm = RMSNorm(d_model)
        # External task field projection: g_t -> b_t in R^{M x C}
        self.to_field = nn.Linear(d_model, slot_dim, bias=False)
        # Learned pairwise CRAM constraint kernel K[i, a, j, c]
        self.K_raw = nn.Parameter(
            torch.randn(num_slots, num_states, num_slots, num_states) * 0.02
        )
        self.slot_bias = nn.Parameter(torch.zeros(num_slots, num_states))

        eye = torch.eye(num_slots, dtype=torch.bool)
        self.register_buffer("off_diag_mask", (~eye).view(num_slots, 1, num_slots, 1))

        # Project converged slot probabilities back to d_model with learnable residual gate
        self.from_slots = nn.Linear(slot_dim, d_model, bias=False)
        self.gate = nn.Parameter(torch.tensor(init_gate))

    def effective_kernel(self) -> torch.Tensor:
        """Return symmetric pairwise kernel K with zero self-slot blocks."""
        K_sym = 0.5 * (self.K_raw + self.K_raw.permute(2, 3, 0, 1))
        return K_sym * self.off_diag_mask

    def slot_free_energy(
        self,
        p: torch.Tensor,
        ext_field: torch.Tensor,
        kernel: torch.Tensor,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Compute mean-field free energy F(p) per token position, shape (N,)."""
        N, M, C = p.shape
        K_mat = kernel.reshape(M * C, M * C)
        interaction = F.linear(p.reshape(N, M * C), K_mat).view(N, M, C)
        e_pair = 0.5 * (p * interaction).sum(dim=(-1, -2))
        e_field = (p * (ext_field + self.slot_bias.unsqueeze(0))).sum(dim=(-1, -2))
        if temperature > 0.0:
            e_ent = temperature * (p * torch.log(p.clamp_min(1e-12))).sum(dim=(-1, -2))
        else:
            e_ent = torch.zeros_like(e_pair)
        return e_pair + e_field + e_ent

    def forward(
        self,
        x: torch.Tensor,
        cram_steps: int | None = None,
        energy_tol: float | None = None,
        return_energy_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[float]]:
        """Run causal per-token CRAM energy descent and inject back into x.

        Args:
            x: Hidden states of shape (B, L, d_model).
            cram_steps: Optional override for number of energy-descent steps (enables
                adaptive test-time compute scaling beyond training steps).
            energy_tol: Optional early-stopping tolerance (used during eval/inference).
            return_energy_trace: If True, also return mean free energy per descent step.
        """
        B, L, D = x.shape
        N = B * L
        M, C = self.num_slots, self.num_states
        steps = self.cram_steps if cram_steps is None else cram_steps

        g = self.norm(x)
        # External field b_t conditioned purely on token t's causal state g_t
        ext_field = self.to_field(g).view(N, M, C)
        K = self.effective_kernel()
        # Fused cuBLAS GEMM weight (M*C, M*C) — exact equivalent of einsum("iajc,njc->nia")
        K_mat = K.reshape(M * C, M * C)
        total_bias = ext_field + self.slot_bias.unsqueeze(0)

        # Initialize logits from external field (step 0 = direct projection)
        logits = -self.beta_start * total_bias
        energy_trace: list[float] = []
        prev_e: float | None = None

        for s in range(steps):
            frac = s / max(steps - 1, 1)
            beta = self.beta_start + (self.beta_end - self.beta_start) * frac
            p = F.softmax(logits, dim=-1)

            if return_energy_trace or (energy_tol is not None and not self.training):
                e_val = float(
                    self.slot_free_energy(p, ext_field, K, temperature=0.0).mean().item()
                )
                if return_energy_trace:
                    energy_trace.append(e_val)
                if (
                    energy_tol is not None
                    and not self.training
                    and prev_e is not None
                    and abs(e_val - prev_e) < energy_tol
                ):
                    break
                prev_e = e_val

            # Local field h_i = sum_{j != i} K_{ij} p_j + ext_field_i + slot_bias_i
            h = F.linear(p.reshape(N, M * C), K_mat).view(N, M, C) + total_bias
            target_logits = -beta * h
            logits = logits + self.cram_lr * (target_logits - logits)

        p_final = F.softmax(logits, dim=-1)
        if return_energy_trace:
            e_final = float(
                self.slot_free_energy(p_final, ext_field, K, temperature=0.0).mean().item()
            )
            energy_trace.append(e_final)

        delta = self.from_slots(p_final.reshape(B, L, M * C))
        out = x + self.gate * delta
        if return_energy_trace:
            return out, energy_trace
        return out


@dataclass
class HybridCRAMConfig:
    """Configuration for the Unified Energy Transformer + Latent CRAM LLM."""

    vocab_size: int = 512
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 4
    n_memories: int = 768
    max_seq_len: int = 128
    n_energy_steps: int = 1
    step_size: float = 0.25
    # Latent CRAM reasoning hyperparameters
    cram_layers: tuple[int, ...] = (1, 2)  # Which block indices include a Latent CRAM layer
    num_slots: int = 16
    num_states: int = 8
    cram_steps: int = 4
    cram_lr: float = 0.4
    dropout: float = 0.0
    asymmetric_attn: bool = False
    tie_weights: bool = True
    grad_checkpoint: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cram_layers"] = list(self.cram_layers)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HybridCRAMConfig:
        data = dict(data)
        if "cram_layers" in data:
            data["cram_layers"] = tuple(data["cram_layers"])
        return cls(**data)


class HybridCRAMEnergyLM(nn.Module):
    """Unified Design C LLM: Causal Energy Transformer + Latent CRAM Reasoning Layers."""

    def __init__(self, config: HybridCRAMConfig) -> None:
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
        cram_set = set(config.cram_layers)
        self.cram_modules = nn.ModuleDict(
            {
                str(i): LatentCRAMReasoningLayer(
                    d_model=config.d_model,
                    num_slots=config.num_slots,
                    num_states=config.num_states,
                    cram_steps=config.cram_steps,
                    cram_lr=config.cram_lr,
                )
                for i in range(config.n_layers)
                if i in cram_set
            }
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
        cram_steps: int | None = None,
        energy_tol: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass returning (logits, optional cross-entropy loss)."""
        x = self.tok_emb(input_ids)

        for idx, block in enumerate(self.blocks):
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

            key = str(idx)
            if key in self.cram_modules:
                cram_layer = self.cram_modules[key]
                if self.config.grad_checkpoint and self.training:
                    x = checkpoint(
                        cram_layer,
                        x,
                        cram_steps,
                        energy_tol,
                        False,
                        use_reentrant=False,
                    )
                else:
                    x = cram_layer(x, cram_steps=cram_steps, energy_tol=energy_tol)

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
    def energy_diagnostics(
        self,
        input_ids: torch.Tensor,
        cram_steps: int | None = None,
    ) -> dict[str, Any]:
        """Return both Energy Transformer energies and per-layer Latent CRAM descent traces."""
        x = self.tok_emb(input_ids)
        et_energies: list[float] = []
        cram_traces: dict[int, list[float]] = {}

        for idx, block in enumerate(self.blocks):
            assert isinstance(block, EnergyTransformerBlock)
            et_energies.append(
                float(block.energy(block.norm(x), causal=True, use_rope=True).mean().item())
            )
            x = block(
                x,
                step_size=self.config.step_size,
                n_steps=self.config.n_energy_steps,
                causal=True,
                use_rope=True,
            )
            et_energies.append(
                float(block.energy(block.norm(x), causal=True, use_rope=True).mean().item())
            )
            key = str(idx)
            if key in self.cram_modules:
                cram_layer = self.cram_modules[key]
                assert isinstance(cram_layer, LatentCRAMReasoningLayer)
                x, trace = cram_layer(
                    x, cram_steps=cram_steps, return_energy_trace=True
                )
                cram_traces[idx] = trace

        return {"et_energies": et_energies, "cram_traces": cram_traces}

    @torch.no_grad()
    def forward_cached(
        self,
        input_ids: torch.Tensor,
        past_kvs: list[list[torch.Tensor]] | None = None,
        cram_steps: int | None = None,
        energy_tol: float | None = None,
    ) -> tuple[torch.Tensor, list[list[torch.Tensor]]]:
        """KV-cached forward pass: Energy Transformer caches rotated KVs; Latent CRAM runs per-token."""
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
            key = str(idx)
            if key in self.cram_modules:
                x = self.cram_modules[key](x, cram_steps=cram_steps, energy_tol=energy_tol)

        logits = self.lm_head(self.final_norm(x))
        return logits, new_kvs

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int | None = 40,
        repetition_penalty: float = 1.0,
        cram_steps: int | None = None,
        energy_tol: float | None = 1e-4,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Autoregressively generate tokens with KV caching and optional test-time CRAM scaling."""
        self.eval()
        idx = prompt_ids
        past_kvs: list[list[torch.Tensor]] | None = None

        for step in range(max_new_tokens):
            if use_cache:
                step_in = idx if step == 0 else idx[:, -1:]
                logits, past_kvs = self.forward_cached(
                    step_in, past_kvs=past_kvs, cram_steps=cram_steps, energy_tol=energy_tol
                )
            else:
                idx_cond = idx[:, -(self.config.max_seq_len * 2) :]
                logits, _ = self(idx_cond, cram_steps=cram_steps, energy_tol=energy_tol)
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
