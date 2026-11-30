"""Compact Reasoning Associative Memory (CRAM).

PyTorch implementation of the continuous Hopfield–Tank mean-field energy model
from Hoover, Blayney, & Whittington, "Classical Energies Learn to Reason 1,000x
Faster than Looped Models" (arXiv:2611.17309).

Key properties:
- Represents a structured reasoning problem as M cells, each holding a soft
  probability distribution p_i in Delta^{C-1} over C discrete candidate values.
- Learns a symmetric, zero-diagonal pairwise interaction tensor K_{ij} and
  per-cell bias b_i directly via local Pseudolikelihood (zero BPTT unrolling).
- Solves unseen puzzles via damped continuous-time mean-field energy descent
  with temperature annealing and native energy-based early stopping.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class CRAM(nn.Module):
    """Compact Reasoning Associative Memory for M cells with C candidate states."""

    def __init__(self, num_cells: int = 81, num_states: int = 9, init_std: float = 0.01) -> None:
        super().__init__()
        self.num_cells = num_cells
        self.num_states = num_states

        # Pairwise interaction tensor K[i, a, j, b]: energy cost when cell i has state a
        # and cell j has state b. High positive values penalize incompatible pairs.
        self.K_raw = nn.Parameter(
            torch.randn(num_cells, num_states, num_cells, num_states) * init_std
        )
        self.bias = nn.Parameter(torch.zeros(num_cells, num_states))

        # Precompute mask that zeros self-cell interactions (i == j)
        eye = torch.eye(num_cells, dtype=torch.bool)
        self.register_buffer("off_diag_mask", (~eye).view(num_cells, 1, num_cells, 1))
        # Learned energy floor of valid ground-truth solutions (for native early stopping)
        self.register_buffer("valid_energy_max", torch.tensor(float("-inf")))

    def effective_kernel(self) -> torch.Tensor:
        """Return symmetric pairwise interaction kernel K with zero self-cell blocks."""
        K_sym = 0.5 * (self.K_raw + self.K_raw.permute(2, 3, 0, 1))
        return K_sym * self.off_diag_mask

    def local_fields(self, p: torch.Tensor, kernel: torch.Tensor | None = None) -> torch.Tensor:
        """Compute local energy fields h_i = sum_{j != i} K_{ij} p_j + bias_i.

        Args:
            p: Soft state probabilities of shape (B, M, C).
            kernel: Optional precomputed effective kernel of shape (M, C, M, C).

        Returns:
            Local fields h of shape (B, M, C).
        """
        K = self.effective_kernel() if kernel is None else kernel
        return torch.einsum("iajc,bjc->bia", K, p) + self.bias.unsqueeze(0)

    def free_energy(
        self,
        p: torch.Tensor,
        clue_bias: torch.Tensor | None = None,
        temperature: float = 1.0,
        kernel: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute mean-field free energy per batch element.

        F(p) = 0.5 * sum_{i,j} p_i^T K_{ij} p_j + sum_i (b_i + clue_bias_i)^T p_i
               + T * sum_{i,c} p_{i,c} log(p_{i,c} + eps)

        Args:
            p: Soft state probabilities of shape (B, M, C).
            clue_bias: Optional external clue bias of shape (B, M, C).
            temperature: Entropy temperature T >= 0.
            kernel: Optional precomputed effective kernel.

        Returns:
            Free energy tensor of shape (B,).
        """
        K = self.effective_kernel() if kernel is None else kernel
        interaction = torch.einsum("iajc,bjc->bia", K, p)
        e_pair = 0.5 * (p * interaction).sum(dim=(-1, -2))

        total_bias = self.bias.unsqueeze(0)
        if clue_bias is not None:
            total_bias = total_bias + clue_bias
        e_bias = (p * total_bias).sum(dim=(-1, -2))

        if temperature > 0.0:
            e_ent = temperature * (p * torch.log(p.clamp_min(1e-12))).sum(dim=(-1, -2))
        else:
            e_ent = torch.zeros_like(e_pair)

        return e_pair + e_bias + e_ent

    def pseudolikelihood_loss(
        self, targets: torch.Tensor, l2_reg: float = 0.0, l1_reg: float = 0.2
    ) -> torch.Tensor:
        """Compute local pseudolikelihood loss directly from solved ground-truth boards.

        Because K_{ii} = 0, local_fields(one_hot(targets)) computes the exact conditional
        energy of every cell i given all other ground-truth cells y_{-i} in one matmul.

        Args:
            targets: Ground-truth integer states of shape (B, M) in [0, C-1].
            l2_reg: Optional L2 weight decay on effective kernel.
            l1_reg: L1 sparsity regularization on effective kernel (drives spurious
                non-peer interactions to zero for crisp constraint recovery).

        Returns:
            Scalar loss tensor.
        """
        K = self.effective_kernel()
        y = F.one_hot(targets, num_classes=self.num_states).to(dtype=K.dtype)
        # Negative local field = logits (lower energy -> higher probability)
        h = self.local_fields(y, kernel=K)
        logits = -h
        ce = F.cross_entropy(logits.reshape(-1, self.num_states), targets.reshape(-1))
        if l2_reg > 0.0:
            ce = ce + l2_reg * K.pow(2).mean()
        if l1_reg > 0.0:
            ce = ce + l1_reg * K.abs().mean()

        # Track the energy ceiling of valid ground-truth solutions for native early stopping
        with torch.no_grad():
            bias_exp = self.bias.unsqueeze(0)
            valid_e = 0.5 * (h + bias_exp).gather(-1, targets.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
            batch_max_e = valid_e.max()
            if torch.isinf(self.valid_energy_max):
                self.valid_energy_max.copy_(batch_max_e)
            else:
                self.valid_energy_max.mul_(0.9).add_(batch_max_e * 0.1)

        return ce

    @torch.no_grad()
    def focused_gibbs_polish(
        self,
        state: torch.Tensor,
        known_mask: torch.Tensor,
        kernel: torch.Tensor,
        num_puzzles: int,
        gibbs_steps: int = 800,
        gibbs_beta_start: float = 0.4,
        gibbs_beta_end: float = 3.0,
        focus_beta: float = 1.5,
        energy_margin: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Run vectorized Focused Gibbs Search over parallel restarts.

        Targets high-energy (conflicted) unknown cells by absolute local energy
        with O(M*C) incremental local field updates and native early stopping
        once every puzzle drops below the learned valid-solution energy threshold.
        """
        device = state.device
        N, M = state.shape
        C = self.num_states
        R = N // num_puzzles

        state = state.clone()
        y = F.one_hot(state, C).to(dtype=kernel.dtype)
        h = self.local_fields(y, kernel=kernel)  # (N, M, C)
        bias_exp = self.bias.unsqueeze(0)

        curr_board_e = (
            0.5 * (h + bias_exp).gather(-1, state.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
        )
        best_state = state.clone()
        best_energy = curr_board_e.clone()

        has_threshold = bool(torch.isfinite(self.valid_energy_max).item())
        e_thresh = float(self.valid_energy_max.item()) + energy_margin if has_threshold else float("-inf")

        # K_t[i, c] has shape (M, C) = delta to all local fields when cell i takes value c
        K_t = kernel.permute(2, 3, 0, 1).contiguous()
        batch_arange = torch.arange(N, device=device)

        steps_run = 0
        for s in range(gibbs_steps):
            # Native early stopping: halt as soon as every puzzle hits the learned energy floor
            if has_threshold:
                puzzle_solved = (best_energy <= e_thresh).view(num_puzzles, R).any(dim=1)
                if bool(puzzle_solved.all().item()):
                    break
                active_puzzles = ~puzzle_solved  # (B,)
                active = active_puzzles.unsqueeze(1).expand(num_puzzles, R).reshape(N)
            else:
                active = torch.ones(N, dtype=torch.bool, device=device)

            active_idx = batch_arange[active]

            # Focus on unknown cells with highest ABSOLUTE local energy (catches deadlocks too!)
            curr_e = h[active_idx].gather(-1, state[active_idx].unsqueeze(-1)).squeeze(-1)  # (n_act, M)
            cell_scores = curr_e.masked_fill(known_mask[active_idx], -1e9)

            focus_probs = F.softmax(focus_beta * cell_scores, dim=-1)
            cell_idx = torch.multinomial(focus_probs, 1).squeeze(-1)  # (n_act,)

            # Anneal inverse temperature: warm enough early to escape deadlocks, sharp late to lock in
            frac = s / max(gibbs_steps - 1, 1)
            beta = gibbs_beta_start + (gibbs_beta_end - gibbs_beta_start) * frac

            h_cell = h[active_idx, cell_idx]  # (n_act, C)
            new_val = torch.multinomial(F.softmax(-beta * h_cell, dim=-1), 1).squeeze(-1)
            old_val = state[active_idx, cell_idx]

            changed = new_val != old_val
            if bool(changed.any().item()):
                c_batch = active_idx[changed]
                c_cell = cell_idx[changed]
                c_old = old_val[changed]
                c_new = new_val[changed]

                # Exact O(1) board energy delta: ΔE = h_i(new) - h_i(old) (since K_ii = 0)
                delta_e = h[c_batch, c_cell, c_new] - h[c_batch, c_cell, c_old]
                curr_board_e[c_batch] += delta_e

                state[c_batch, c_cell] = c_new
                h[c_batch] += K_t[c_cell, c_new] - K_t[c_cell, c_old]

                improved = curr_board_e[c_batch] < best_energy[c_batch]
                if bool(improved.any().item()):
                    imp_b = c_batch[improved]
                    best_state[imp_b] = state[imp_b]
                    best_energy[imp_b] = curr_board_e[imp_b]

            steps_run = s + 1

        return best_state, best_energy, steps_run

    @torch.no_grad()
    def solve(
        self,
        clues: torch.Tensor,
        steps: int = 150,
        lr: float = 0.25,
        beta_start: float = 0.25,
        beta_end: float = 2.0,
        momentum: float = 0.5,
        noise_std: float = 0.15,
        num_restarts: int = 32,
        gibbs_steps: int = 1200,
        gibbs_beta_start: float = 0.25,
        gibbs_beta_end: float = 2.5,
        focus_beta: float = 0.6,
        energy_tol: float = 1e-4,
        return_trajectory: bool = False,
    ) -> dict[str, Any]:
        """Solve puzzles via parallel mean-field energy descent + Focused Gibbs Search.

        Known clue cells are clamped to exact one-hot distributions; unknown cells
        evolve in logit space along the negative free-energy gradient with inverse-
        temperature annealing, followed by an optional Focused Gibbs Search pass
        targeting any remaining high-energy cells.

        Args:
            clues: Integer tensor of shape (B, M) with digits in 0..C-1 and -1 for blanks.
            steps: Maximum number of mean-field descent steps.
            lr: Step size for mean-field logit updates.
            beta_start: Initial inverse temperature (soft exploration).
            beta_end: Final inverse temperature (sharp constraint enforcement).
            momentum: Damping / momentum coefficient in [0, 1).
            noise_std: Symmetry-breaking noise annealed to 0 over the first 60% of steps.
            num_restarts: Parallel random initializations per puzzle; lowest-energy wins.
            gibbs_steps: Max Focused Gibbs Search steps after mean-field (0 disables).
            gibbs_beta_start: Initial Gibbs inverse temperature.
            gibbs_beta_end: Final Gibbs inverse temperature.
            focus_beta: Focus sharpness on high-violation cells during Gibbs search.
            energy_tol: Early stopping threshold on mean energy delta.
            return_trajectory: If True, include per-step mean best free energy history.

        Returns:
            Dictionary containing predictions (B, M), probs (B, M, C), steps_taken (int),
            gibbs_steps_taken (int), final_energy (B,), and optionally energies (list[float]).
        """
        device = self.K_raw.device
        dtype = self.K_raw.dtype
        clues = clues.to(device=device)
        B, M = clues.shape
        C = self.num_states
        R = max(1, num_restarts)

        K = self.effective_kernel()
        # Expand batch for parallel restarts: (B*R, M)
        clues_rep = clues.unsqueeze(1).expand(B, R, M).reshape(B * R, M)
        known_mask = clues_rep >= 0
        known_mask_exp = known_mask.unsqueeze(-1)
        clamped_probs = F.one_hot(clues_rep.clamp_min(0), num_classes=C).to(dtype=dtype)

        # Initialize unknown cell logits with small symmetry-breaking noise
        logits = torch.randn(B * R, M, C, device=device, dtype=dtype) * noise_std
        velocity = torch.zeros_like(logits)

        energies: list[float] = []
        prev_energy: float | None = None
        prev_preds: torch.Tensor | None = None
        steps_taken = 0

        for step in range(steps):
            steps_taken = step + 1
            frac = step / max(steps - 1, 1)
            beta = beta_start + (beta_end - beta_start) * frac

            probs = torch.where(known_mask_exp, clamped_probs, F.softmax(logits, dim=-1))

            # Mean-field fixed-point target: logits* = -beta * h(probs)
            h = self.local_fields(probs, kernel=K)
            target_logits = -beta * h

            grad = target_logits - logits
            if noise_std > 0.0 and frac < 0.6:
                grad = grad + torch.randn_like(grad) * (noise_std * (1.0 - frac / 0.6))

            velocity = momentum * velocity + (1.0 - momentum) * grad
            logits = torch.where(known_mask_exp, logits, logits + lr * velocity)

            curr_probs = torch.where(known_mask_exp, clamped_probs, F.softmax(logits, dim=-1))
            curr_energy_all = self.free_energy(curr_probs, temperature=0.0, kernel=K).view(B, R)
            best_e_per_puzzle, best_idx = curr_energy_all.min(dim=1)
            mean_e = float(best_e_per_puzzle.mean().item())
            if return_trajectory:
                energies.append(mean_e)

            # Extract best restart's discrete predictions for early-stopping check
            preds_all = curr_probs.argmax(dim=-1).view(B, R, M)
            best_preds = preds_all[torch.arange(B, device=device), best_idx]
            if (
                step >= 25
                and frac > 0.5
                and prev_energy is not None
                and prev_preds is not None
                and abs(mean_e - prev_energy) < energy_tol
                and torch.equal(best_preds, prev_preds)
            ):
                break

            prev_energy = mean_e
            prev_preds = best_preds

        final_probs_all = torch.where(
            known_mask_exp, clamped_probs, F.softmax(logits, dim=-1)
        )
        init_state = final_probs_all.argmax(dim=-1)  # (B*R, M)

        gibbs_steps_taken = 0
        if gibbs_steps > 0:
            polished_state, polished_energy, gibbs_steps_taken = self.focused_gibbs_polish(
                state=init_state,
                known_mask=known_mask,
                kernel=K,
                num_puzzles=B,
                gibbs_steps=gibbs_steps,
                gibbs_beta_start=gibbs_beta_start,
                gibbs_beta_end=gibbs_beta_end,
                focus_beta=focus_beta,
            )
            final_energy_all = polished_energy.view(B, R)
            best_energy, best_idx = final_energy_all.min(dim=1)
            batch_idx = torch.arange(B, device=device)
            best_preds = polished_state.view(B, R, M)[batch_idx, best_idx]
            best_probs = F.one_hot(best_preds, num_classes=C).to(dtype=dtype)
        else:
            final_energy_all = self.free_energy(
                final_probs_all, temperature=0.0, kernel=K
            ).view(B, R)
            best_energy, best_idx = final_energy_all.min(dim=1)
            batch_idx = torch.arange(B, device=device)
            best_probs = final_probs_all.view(B, R, M, C)[batch_idx, best_idx]
            best_preds = best_probs.argmax(dim=-1)

        result: dict[str, Any] = {
            "predictions": best_preds,
            "probs": best_probs,
            "steps_taken": steps_taken,
            "gibbs_steps_taken": gibbs_steps_taken,
            "final_energy": best_energy,
        }
        if return_trajectory:
            result["energies"] = energies
        return result

    def cell_interaction_strength(self) -> torch.Tensor:
        """Return (M, M) Frobenius norm of K_{ij} for visualizing learned constraints."""
        K = self.effective_kernel().detach()
        return torch.linalg.norm(K.permute(0, 2, 1, 3).reshape(self.num_cells, self.num_cells, -1), dim=-1)
