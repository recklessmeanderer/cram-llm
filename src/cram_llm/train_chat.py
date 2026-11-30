"""2-Stage Conversational Trainer for HybridCRAMEnergyLM (Pretrain -> Chat SFT).

Works identically on:
- Local Quadro P3000 (`--preset local_p3000`, ~6.3M params)
- Free Kaggle T4x2   (`--preset kaggle_t4`,   ~26M params)
- Colab L4 / A100    (`--preset colab_a100`,  ~85M params)

Usage:
    # 1. Build shards (once):
    uv run python -m cram_llm.corpus --preset local_p3000

    # 2. Train Stage 1 (English Pretraining) + Stage 2 (Chat SFT):
    uv run python -m cram_llm.train_chat --preset local_p3000

    # 3. Chat locally:
    uv run python -m cram_llm.chat \
        --checkpoint checkpoints/chat_local_p3000_sft_latest.pt \
        --tokenizer checkpoints/tokenizer_chat.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from cram_llm.distill import harvest_teacher_traces
from cram_llm.hybrid_lm import HybridCRAMConfig, HybridCRAMEnergyLM
from cram_llm.tokenizer import load_tokenizer
from cram_llm.trainer import AssistantSFTDataset, MemmapTokenDataset, TrainConfig, Trainer

STARTER_TEACHER_PROMPTS = [
    "Hi! Who are you and how do you work?",
    "Explain how Dense Associative Memory connects to Transformer attention in simple terms.",
    "What is the difference between a classical Hopfield network and a modern Hopfield network?",
    "Why does Rotary Position Embedding (RoPE) help language models handle long contexts?",
    "Give me a 3-step plan to learn PyTorch from scratch.",
    "Explain what gradient accumulation does when training on a 6 GB GPU.",
    "Write a short, friendly bedtime story about a curious robot learning to solve puzzles.",
    "If a train travels 60 miles per hour for 2.5 hours, how far does it go? Show your work.",
    "What is the difference between pretraining and supervised fine-tuning (SFT) for an LLM?",
    "Summarize why energy-based reasoning models can stop early on easy problems.",
]


def get_chat_preset(preset: str, vocab_size: int, checkpoint_dir: str) -> dict[str, Any]:
    """Return model, pretrain, and SFT configs for the chosen hardware tier."""
    if preset == "local_p3000":
        return {
            "model": HybridCRAMConfig(
                vocab_size=vocab_size,
                d_model=256,
                n_layers=6,
                n_heads=4,
                n_memories=1024,
                max_seq_len=256,
                cram_layers=(2, 4),
                num_slots=16,
                num_states=8,
                cram_steps=3,
                grad_checkpoint=True,
            ),
            "pretrain": TrainConfig(
                max_steps=1500,
                batch_size=8,
                grad_accum_steps=4,
                lr=1.5e-3,
                min_lr=1.5e-4,
                warmup_steps=100,
                eval_every=150,
                save_every=300,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_local_p3000_pretrain",
            ),
            "sft": TrainConfig(
                max_steps=500,
                batch_size=8,
                grad_accum_steps=4,
                lr=4e-4,
                min_lr=4e-5,
                warmup_steps=40,
                eval_every=100,
                save_every=250,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_local_p3000_sft",
            ),
        }
    if preset == "kaggle_t4":
        return {
            "model": HybridCRAMConfig(
                vocab_size=vocab_size,
                d_model=512,
                n_layers=8,
                n_heads=8,
                n_memories=2048,
                max_seq_len=512,
                cram_layers=(2, 5),
                num_slots=24,
                num_states=8,
                cram_steps=4,
                grad_checkpoint=True,
            ),
            "pretrain": TrainConfig(
                max_steps=5000,
                batch_size=8,
                grad_accum_steps=4,
                lr=8e-4,
                min_lr=8e-5,
                warmup_steps=250,
                eval_every=250,
                save_every=500,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_kaggle_t4_pretrain",
            ),
            "sft": TrainConfig(
                max_steps=1500,
                batch_size=8,
                grad_accum_steps=4,
                lr=2e-4,
                min_lr=2e-5,
                warmup_steps=100,
                eval_every=150,
                save_every=500,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_kaggle_t4_sft",
            ),
        }
    if preset == "colab_a100":
        return {
            "model": HybridCRAMConfig(
                vocab_size=vocab_size,
                d_model=768,
                n_layers=12,
                n_heads=12,
                n_memories=3072,
                max_seq_len=1024,
                cram_layers=(3, 7, 10),
                num_slots=32,
                num_states=8,
                cram_steps=4,
                grad_checkpoint=False,
            ),
            "pretrain": TrainConfig(
                max_steps=3000,
                batch_size=16,
                grad_accum_steps=4,
                lr=6e-4,
                min_lr=6e-5,
                warmup_steps=200,
                eval_every=250,
                save_every=500,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_colab_a100_pretrain",
            ),
            "sft": TrainConfig(
                max_steps=800,
                batch_size=16,
                grad_accum_steps=4,
                lr=1.5e-4,
                min_lr=1.5e-5,
                warmup_steps=80,
                eval_every=200,
                save_every=400,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_colab_a100_sft",
            ),
        }
    if preset == "colab_a100_v2":
        return {
            "model": HybridCRAMConfig(
                vocab_size=vocab_size,
                d_model=768,
                n_layers=12,
                n_heads=12,
                n_memories=3072,
                max_seq_len=1024,
                cram_layers=(3, 7, 10),
                num_slots=32,
                num_states=8,
                cram_steps=4,
                asymmetric_attn=True,
                grad_checkpoint=False,
            ),
            "pretrain": TrainConfig(
                max_steps=3500,
                batch_size=16,
                grad_accum_steps=4,
                lr=6e-4,
                min_lr=6e-5,
                warmup_steps=200,
                eval_every=250,
                save_every=500,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_v2_a100_pretrain",
            ),
            "sft": TrainConfig(
                max_steps=200,
                batch_size=16,
                grad_accum_steps=4,
                lr=8e-5,
                min_lr=1e-5,
                warmup_steps=25,
                eval_every=50,
                save_every=100,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_v2_a100_sft",
            ),
        }
    if preset == "local_p3000_v2":
        return {
            "model": HybridCRAMConfig(
                vocab_size=vocab_size,
                d_model=256,
                n_layers=6,
                n_heads=4,
                n_memories=1024,
                max_seq_len=256,
                cram_layers=(2, 4),
                num_slots=16,
                num_states=8,
                cram_steps=3,
                asymmetric_attn=True,
                grad_checkpoint=True,
            ),
            "pretrain": TrainConfig(
                max_steps=1500,
                batch_size=8,
                grad_accum_steps=4,
                lr=1.5e-3,
                min_lr=1.5e-4,
                warmup_steps=100,
                eval_every=150,
                save_every=300,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_v2_p3000_pretrain",
            ),
            "sft": TrainConfig(
                max_steps=150,
                batch_size=8,
                grad_accum_steps=4,
                lr=1.5e-4,
                min_lr=2e-5,
                warmup_steps=20,
                eval_every=50,
                save_every=150,
                checkpoint_dir=checkpoint_dir,
                run_name="chat_v2_p3000_sft",
            ),
        }
    raise ValueError(f"Unknown preset '{preset}'")


def run_two_stage_training(
    preset: str = "local_p3000",
    shard_dir: str | Path = "data/chat_shards",
    tokenizer_path: str | Path = "checkpoints/tokenizer_chat.json",
    checkpoint_dir: str | Path = "checkpoints",
    pretrain_steps: int | None = None,
    sft_steps: int | None = None,
    harvest_local: bool = False,
) -> Path:
    """Run Stage 1 (English Pretraining) followed by Stage 2 (Conversational SFT)."""
    if harvest_local:
        print("Harvesting starter conversational traces from local llama-server (port 8082)...")
        added = harvest_teacher_traces(STARTER_TEACHER_PROMPTS, "data/teacher_traces.jsonl")
        print(f"Harvested {added} new local teacher traces.")

    tokenizer = load_tokenizer(tokenizer_path)
    spec = get_chat_preset(preset, tokenizer.vocab_size, str(checkpoint_dir))
    m_cfg: HybridCRAMConfig = spec["model"]
    pre_cfg: TrainConfig = spec["pretrain"]
    sft_cfg: TrainConfig = spec["sft"]

    if pretrain_steps is not None:
        pre_cfg.max_steps = pretrain_steps
    if sft_steps is not None:
        sft_cfg.max_steps = sft_steps

    s_dir = Path(shard_dir)
    ckpt_dir = Path(checkpoint_dir)

    torch.manual_seed(42)
    model = HybridCRAMEnergyLM(m_cfg)
    print(f"=== HybridCRAMEnergyLM ({preset}) | {model.num_parameters()/1e6:.2f}M parameters ===")

    # Stage 1: English Pretraining
    pre_train_ds = MemmapTokenDataset(s_dir / "pretrain_train.bin", seq_len=m_cfg.max_seq_len)
    pre_val_ds = MemmapTokenDataset(s_dir / "pretrain_val.bin", seq_len=m_cfg.max_seq_len)
    pre_trainer = Trainer(model, pre_train_ds, val_ds=pre_val_ds, config=pre_cfg)
    pre_ckpt = ckpt_dir / f"{pre_cfg.run_name}_latest.pt"
    if pre_trainer.resume_if_exists(pre_ckpt):
        print(f"[Stage 1] Resumed pretraining from {pre_ckpt} at step {pre_trainer.step}")
    print(f"[Stage 1] Pretraining English up to {pre_cfg.max_steps} steps...")
    pre_trainer.train(verbose=True)

    # Stage 2: Conversational SFT (with Assistant-Only loss masking when special tokens exist)
    asst_ids = tokenizer.encode("<|assistant|>")
    end_ids = tokenizer.encode("<|end|>")
    user_ids = tokenizer.encode("<|user|>")
    if len(asst_ids) == 1 and len(end_ids) == 1:
        u_id = user_ids[0] if len(user_ids) == 1 else None
        sft_train_ds: MemmapTokenDataset = AssistantSFTDataset(
            s_dir / "sft_train.bin",
            assistant_token_id=asst_ids[0],
            end_token_id=end_ids[0],
            user_token_id=u_id,
            seq_len=m_cfg.max_seq_len,
            stride=m_cfg.max_seq_len // 2,
        )
        sft_val_ds: MemmapTokenDataset = AssistantSFTDataset(
            s_dir / "sft_val.bin",
            assistant_token_id=asst_ids[0],
            end_token_id=end_ids[0],
            user_token_id=u_id,
            seq_len=m_cfg.max_seq_len,
        )
        print("[Stage 2] Assistant-only SFT loss masking enabled (user prompt tokens ignored).")
    else:
        sft_train_ds = MemmapTokenDataset(
            s_dir / "sft_train.bin", seq_len=m_cfg.max_seq_len, stride=m_cfg.max_seq_len // 2
        )
        sft_val_ds = MemmapTokenDataset(s_dir / "sft_val.bin", seq_len=m_cfg.max_seq_len)
    sft_trainer = Trainer(pre_trainer.model, sft_train_ds, val_ds=sft_val_ds, config=sft_cfg)
    sft_ckpt = ckpt_dir / f"{sft_cfg.run_name}_latest.pt"
    if sft_trainer.resume_if_exists(sft_ckpt):
        print(f"[Stage 2] Resumed Chat SFT from {sft_ckpt} at step {sft_trainer.step}")
    print(f"[Stage 2] Fine-tuning Conversational SFT up to {sft_cfg.max_steps} steps...")
    sft_trainer.train(verbose=True)

    print(f"\nDone! Chat with your model:\n  uv run python -m cram_llm.chat --checkpoint {sft_ckpt} --tokenizer {tokenizer_path}")
    return sft_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="2-Stage English Pretrain + Chat SFT for HybridCRAMEnergyLM")
    parser.add_argument(
        "--preset",
        default="local_p3000_v2",
        choices=["local_p3000", "local_p3000_v2", "kaggle_t4", "colab_a100", "colab_a100_v2"],
    )
    parser.add_argument("--shard-dir", default="data/chat_shards")
    parser.add_argument("--tokenizer-path", default="checkpoints/tokenizer_chat.json")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--pretrain-steps", type=int, default=None)
    parser.add_argument("--sft-steps", type=int, default=None)
    parser.add_argument("--harvest-local", action="store_true")
    args = parser.parse_args()
    run_two_stage_training(
        preset=args.preset,
        shard_dir=args.shard_dir,
        tokenizer_path=args.tokenizer_path,
        checkpoint_dir=args.checkpoint_dir,
        pretrain_steps=args.pretrain_steps,
        sft_steps=args.sft_steps,
        harvest_local=args.harvest_local,
    )


if __name__ == "__main__":
    main()
