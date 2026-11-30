"""CRAM-LLM: Compact Reasoning Associative Memory & Energy Transformer in PyTorch."""

from cram_llm.books import BookChunk, BookLibrary
from cram_llm.cram import CRAM
from cram_llm.data import TextTokenDataset, load_checkpoint, save_checkpoint
from cram_llm.delegation_sft import format_delegation_pair, stream_delegation_coding_sft
from cram_llm.distill import (
    distillation_loss,
    format_chat_trace,
    harvest_teacher_traces,
    load_traces_as_text,
)
from cram_llm.energy_transformer import (
    EnergyLMConfig,
    EnergyTransformerBlock,
    EnergyTransformerLM,
    RMSNorm,
    RotaryEmbedding,
)
from cram_llm.graft import CRAMGraftConfig, CRAMGraftedModel
from cram_llm.hybrid_lm import HybridCRAMConfig, HybridCRAMEnergyLM, LatentCRAMReasoningLayer
from cram_llm.reasoning_bench import (
    build_reasoning_corpus,
    generate_mini_sudoku_text_sample,
    generate_var_chain_sample,
)
from cram_llm.server import generate_chat_completion, make_handler
from cram_llm.streaming import (
    StreamingResearchCodeDataset,
    build_coding_research_sft_shards,
    train_v3_tokenizer,
)
from cram_llm.sudoku import (
    SudokuDataset,
    count_violations,
    format_board,
    generate_solved_board,
    is_valid_sudoku,
    mask_board,
)
from cram_llm.tokenizer import ByteBPETokenizer, FastBPETokenizer, load_tokenizer
from cram_llm.trainer import (
    AssistantSFTDataset,
    MemmapTokenDataset,
    TrainConfig,
    Trainer,
    select_amp_dtype,
)

__all__ = [
    "AssistantSFTDataset",
    "BookChunk",
    "BookLibrary",
    "ByteBPETokenizer",
    "CRAM",
    "EnergyLMConfig",
    "EnergyTransformerBlock",
    "EnergyTransformerLM",
    "FastBPETokenizer",
    "HybridCRAMConfig",
    "HybridCRAMEnergyLM",
    "LatentCRAMReasoningLayer",
    "MemmapTokenDataset",
    "RMSNorm",
    "RotaryEmbedding",
    "StreamingResearchCodeDataset",
    "SudokuDataset",
    "TextTokenDataset",
    "TrainConfig",
    "Trainer",
    "build_coding_research_sft_shards",
    "build_reasoning_corpus",
    "count_violations",
    "distillation_loss",
    "format_board",
    "format_chat_trace",
    "generate_mini_sudoku_text_sample",
    "generate_solved_board",
    "generate_var_chain_sample",
    "harvest_teacher_traces",
    "is_valid_sudoku",
    "load_checkpoint",
    "load_tokenizer",
    "load_traces_as_text",
    "mask_board",
    "save_checkpoint",
    "select_amp_dtype",
    "train_v3_tokenizer",
]
