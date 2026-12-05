"""Unified Multi-Source Training Data Pipeline (Phase 6B).

Harvests & normalizes ALL 5 training channels into a unified chat-SFT format
(`{"messages": [{"role": ..., "content": ...}, ...], "response": "..."}`):
1. Local 221-book cache (`data/book_index_cache.json`) -> grounded citation & domain chunks
2. Local saved web pages (`data/saved_pages/`) -> browser-captured reference pairs
3. Local Python codebases (`--code-dirs`) -> AST-extracted docstring-to-implementation pairs (secret-scrubbed)
4. Verified `data/online_replay.jsonl` -> refusal-filtered real-time turns
5. Public HF streams (for Colab A100):
   - `ise-uiuc/Magicoder-Evol-Instruct-110K` (advanced coding & bugfixes)
   - `NousResearch/hermes-function-calling-v1` (strict `<tool_call>` JSON function calling)
   - `HuggingFaceTB/smoltalk` (`everyday-conversations` chat fluency)

Usage (local personal export):
    uv run python -m cram_llm.training_mix \
        --book-cache data/book_index_cache.json \
        --replay-path data/online_replay.jsonl \
        --code-dirs src \
        --output data/local_personal_mix.jsonl
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from pathlib import Path
from typing import Any

STYLE_SYSTEM = (
    "Be direct, technical, and concise. Return clean code or factual answers "
    "without preambles, lecturing, or unnecessary disclaimers."
)

_REFUSAL_MARKERS = (
    "i'm sorry, but i cannot",
    "sorry, but i'm not able",
    "i'm unable to provide",
    "i cannot assist with that",
    "i'm sorry, i cannot",
    "as an ai language model",
)

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,}|-----BEGIN [A-Z ]+PRIVATE KEY-----)"
)


def _contains_secret(text: str) -> bool:
    return bool(_SECRET_RE.search(text))


def _is_refusal(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in _REFUSAL_MARKERS)


def extract_book_cache_examples(
    cache_path: str | Path,
    max_samples: int = 2500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample diverse chunks across all indexed books to build grounded reading & citation SFT pairs."""
    path = Path(cache_path)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    chunks = payload.get("chunks", [])
    if not chunks:
        return []

    rng = random.Random(seed)
    # Stratified sample across books so every book is represented rather than 1 giant PDF dominating
    by_source: dict[str, list[dict[str, Any]]] = {}
    for ch in chunks:
        txt = str(ch.get("text", "")).strip()
        if len(txt) >= 120 and not _contains_secret(txt):
            by_source.setdefault(str(ch.get("source", "book")), []).append(ch)

    per_book_cap = max(3, max_samples // max(len(by_source), 1))
    sampled: list[dict[str, Any]] = []
    for src, items in by_source.items():
        k = min(len(items), per_book_cap)
        sampled.extend(rng.sample(items, k))

    rng.shuffle(sampled)
    sampled = sampled[:max_samples]

    examples: list[dict[str, Any]] = []
    for ch in sampled:
        src = str(ch["source"])
        loc = str(ch.get("location", "full"))
        txt = str(ch["text"]).strip()
        # Split into prompt context + grounded continuation/recall so the model learns domain terminology + citations
        words = txt.split()
        if len(words) < 30:
            continue
        split_at = len(words) // 2
        lead = " ".join(words[:split_at])
        rest = " ".join(words[split_at:])
        examples.append(
            {
                "source": "books",
                "messages": [
                    {"role": "system", "content": STYLE_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"Reference excerpt from [{src} | {loc}]:\n\"{lead}...\"\n\n"
                            f"Continue and cite the key technical details from [{src} | {loc}]."
                        ),
                    },
                ],
                "response": f"[{src} | {loc}] {rest}",
            }
        )
    return examples


def extract_saved_pages_examples(saved_pages_dir: str | Path) -> list[dict[str, Any]]:
    """Convert browser-saved pages (`data/saved_pages/*.md`) into reference SFT pairs."""
    root = Path(saved_pages_dir)
    if not root.exists():
        return []
    examples: list[dict[str, Any]] = []
    for md in sorted(root.glob("*.md")):
        txt = md.read_text(encoding="utf-8", errors="replace").strip()
        if len(txt) < 120 or _contains_secret(txt):
            continue
        title = md.stem.replace("_", " ")
        examples.append(
            {
                "source": "saved_pages",
                "messages": [
                    {"role": "system", "content": STYLE_SYSTEM},
                    {"role": "user", "content": f"Summarize the saved reference notes on: {title}"},
                ],
                "response": txt[:1200],
            }
        )
    return examples


def extract_local_code_examples(
    code_dirs: list[str | Path],
    max_samples: int = 800,
) -> list[dict[str, Any]]:
    """AST-parse local Python files to extract clean (docstring spec -> verified implementation) pairs."""
    examples: list[dict[str, Any]] = []
    for d in code_dirs:
        root = Path(d)
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            if any(part in (".venv", "__pycache__", "build", "dist") for part in py_file.parts):
                continue
            try:
                src = py_file.read_text(encoding="utf-8", errors="replace")
                if _contains_secret(src):
                    continue
                tree = ast.parse(src)
            except Exception:
                continue

            lines = src.splitlines()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    doc = ast.get_docstring(node)
                    if not doc or len(doc.strip()) < 20:
                        continue
                    if not hasattr(node, "lineno") or not hasattr(node, "end_lineno") or node.end_lineno is None:
                        continue
                    snippet = "\n".join(lines[node.lineno - 1 : node.end_lineno]).strip()
                    if len(snippet) < 40 or len(snippet) > 2200:
                        continue
                    kind = "class" if isinstance(node, ast.ClassDef) else "function"
                    examples.append(
                        {
                            "source": "local_code",
                            "messages": [
                                {"role": "system", "content": STYLE_SYSTEM},
                                {
                                    "role": "user",
                                    "content": (
                                        f"[implement_code] Write Python {kind} `{node.name}` "
                                        f"(module `{py_file.name}`) matching this specification:\n{doc.strip()}"
                                    ),
                                },
                            ],
                            "response": snippet,
                        }
                    )
                    if len(examples) >= max_samples:
                        return examples
    return examples


def extract_online_replay_examples(replay_path: str | Path) -> list[dict[str, Any]]:
    """Load clean, non-refusal turns from `data/online_replay.jsonl`."""
    path = Path(replay_path)
    if not path.exists():
        return []
    examples: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        p = str(rec.get("prompt", "")).strip()
        r = str(rec.get("response", "")).strip()
        if not p or len(r) < 12 or _is_refusal(r) or _contains_secret(p + r):
            continue
        examples.append(
            {
                "source": "online_replay",
                "messages": [
                    {"role": "system", "content": STYLE_SYSTEM},
                    {"role": "user", "content": p},
                ],
                "response": r,
            }
        )
    return examples


def stream_hf_coding_and_tools(
    n_magicoder: int = 4000,
    n_tools: int = 3000,
    n_smoltalk: int = 1500,
) -> list[dict[str, Any]]:
    """Stream Magicoder (coding), Hermes Function Calling (MCP/Act tools), and SmolTalk (chat)."""
    from datasets import load_dataset

    examples: list[dict[str, Any]] = []

    # 1. Magicoder-Evol-Instruct-110K
    if n_magicoder > 0:
        ds_code = load_dataset("ise-uiuc/Magicoder-Evol-Instruct-110K", split="train", streaming=True)
        count = 0
        for row in ds_code:
            inst = str(row.get("instruction", "")).strip()
            resp = str(row.get("response", "")).strip()
            if inst and resp and len(resp) <= 2800:
                examples.append(
                    {
                        "source": "magicoder",
                        "messages": [
                            {"role": "system", "content": STYLE_SYSTEM},
                            {"role": "user", "content": f"[implement_code] {inst}"},
                        ],
                        "response": resp,
                    }
                )
                count += 1
            if count >= n_magicoder:
                break

    # 2. Hermes Function Calling v1 (strict <tool_call> JSON tool use)
    if n_tools > 0:
        try:
            ds_tools = load_dataset(
                "NousResearch/hermes-function-calling-v1", "func_calling_singleturn", split="train", streaming=True
            )
        except Exception:
            ds_tools = load_dataset("NousResearch/hermes-function-calling-v1", split="train", streaming=True)
        count = 0
        for row in ds_tools:
            convo = row.get("conversations") or row.get("messages") or []
            norm_msgs: list[dict[str, str]] = []
            for turn in convo:
                raw_role = str(turn.get("from") or turn.get("role") or "").lower()
                val = str(turn.get("value") or turn.get("content") or "").strip()
                if not val:
                    continue
                if raw_role in ("system",):
                    norm_msgs.append({"role": "system", "content": val})
                elif raw_role in ("human", "user"):
                    norm_msgs.append({"role": "user", "content": val})
                elif raw_role in ("gpt", "assistant"):
                    norm_msgs.append({"role": "assistant", "content": val})
            if len(norm_msgs) >= 2 and norm_msgs[-1]["role"] == "assistant":
                examples.append(
                    {
                        "source": "hermes_tools",
                        "messages": norm_msgs[:-1],
                        "response": norm_msgs[-1]["content"],
                    }
                )
                count += 1
            if count >= n_tools:
                break

    # 3. SmolTalk everyday-conversations
    if n_smoltalk > 0:
        ds_chat = load_dataset(
            "HuggingFaceTB/smoltalk", "everyday-conversations", split="train", streaming=True
        )
        count = 0
        for row in ds_chat:
            msgs = row.get("messages", [])
            if len(msgs) >= 2 and msgs[-1].get("role") == "assistant":
                examples.append(
                    {
                        "source": "smoltalk",
                        "messages": [{"role": "system", "content": STYLE_SYSTEM}] + msgs[:-1],
                        "response": str(msgs[-1]["content"]).strip(),
                    }
                )
                count += 1
            if count >= n_smoltalk:
                break

    return examples


EASTERN_SYSTEM = (
    "You are a knowledgeable scholar of Eastern philosophy, comparative religion, and sacred texts "
    "(Buddhism, Daoism, Vedanta, Hinduism, Yoga, Confucianism, Zen, and Tantra). "
    "Explain concepts clearly, accurately cite traditions, schools, chapters, or sutras when relevant, "
    "and avoid preachy disclaimers."
)

_EASTERN_FILTER_KEYWORDS = (
    "tao", "dao", "laozi", "lao tzu", "zhuangzi", "chuang tzu", "wu wei", "yijing", "i ching",
    "buddh", "zen", "chan", "sutra", "dharma", "karma", "nirvana", "sunyata", "nagarjuna",
    "bodhisattva", "samsara", "vipassana", "theravada", "mahayana", "vajrayana", "pali",
    "dhammapada", "upanishad", "veda", "vedanta", "advaita", "brahman", "atman", "bhagavad",
    "gita", "yoga", "patanjali", "samkhya", "nyaya", "tantra", "shiva", "krishna", "hindu",
    "confuci", "analects", "mencius", "moksha", "ahimsa", "jain", "sikh", "shinto",
)


def stream_hf_eastern_philosophy(
    n_darshana: int = 2000,
    n_hindu_se: int = 2000,
    n_phil_se: int = 1200,
    n_ancient_wisdom: int = 1200,
    n_gita_qa: int = 1000,
    n_gita_verses: int = 700,
    n_buddha_qa: int = 1000,
) -> list[dict[str, Any]]:
    """Stream verified open-access Eastern philosophy & sacred text datasets from Hugging Face.

    Covers Vedanta, Upanishads, Vedas, Bhagavad Gita (with Sanskrit transliteration),
    Yoga Sutras, Buddhism (Theravada/Mahayana/Madhyamaka/Zen), Daoism, Confucianism,
    and comparative Indian philosophy (`darshana-graph`).
    """
    from datasets import load_dataset

    examples: list[dict[str, Any]] = []

    # 1. Comparative Indian & Buddhist Philosophy Knowledge Graph (with root-text quotes)
    if n_darshana > 0:
        try:
            ds = load_dataset("joyboseroy/darshana-graph", split="train", streaming=True)
            count = 0
            for row in ds:
                ca = str(row.get("concept_a") or "").strip()
                cb = str(row.get("concept_b") or "").strip()
                rel = str(row.get("relation") or "").strip()
                quote = str(row.get("evidence_quote") or "").strip()
                school = str(row.get("school") or "Indian Philosophy").strip()
                src = str(row.get("source") or "").strip()
                if not (ca and cb and quote) or len(quote) < 40:
                    continue
                prompt = f"In {school}, how does '{ca}' relate to '{cb}'?"
                resp = f"In {school}, **{ca}** {rel.replace('_', ' ')} **{cb}**.\n\nTextual evidence"
                if src:
                    resp += f" ({src})"
                resp += f":\n> {quote}"
                examples.append(
                    {
                        "source": "darshana_graph",
                        "messages": [
                            {"role": "system", "content": EASTERN_SYSTEM},
                            {"role": "user", "content": prompt},
                        ],
                        "response": resp,
                    }
                )
                count += 1
                if count >= n_darshana:
                    break
        except Exception as exc:
            print(f"Skipping darshana-graph: {exc}")

    # 2. Hinduism StackExchange (scripture-cited Q&A on Vedas, Upanishads, Vedanta, Yoga, Tantra)
    if n_hindu_se > 0:
        try:
            ds = load_dataset("mlfoundations-dev/stackexchange_hinduism", split="train", streaming=True)
            count = 0
            for row in ds:
                q = str(row.get("instruction") or "").strip()
                a = str(row.get("completion") or "").strip()
                a_head = a.lower()[:80]
                if (
                    len(q) >= 25
                    and 180 <= len(a) <= 2800
                    and not _is_refusal(a)
                    and "please provide" not in a_head
                    and "could you clarify" not in a_head
                ):
                    examples.append(
                        {
                            "source": "stackexchange_hinduism",
                            "messages": [
                                {"role": "system", "content": EASTERN_SYSTEM},
                                {"role": "user", "content": q},
                            ],
                            "response": a,
                        }
                    )
                    count += 1
                    if count >= n_hindu_se:
                        break
        except Exception as exc:
            print(f"Skipping stackexchange_hinduism: {exc}")

    # 3. Philosophy StackExchange (filtered for Eastern traditions: Daoism, Zen, Buddhism, Confucianism, Vedanta)
    if n_phil_se > 0:
        try:
            ds = load_dataset("mlfoundations-dev/stackexchange_philosophy", split="train", streaming=True)
            count = 0
            for row in ds:
                q = str(row.get("instruction") or "").strip()
                a = str(row.get("completion") or "").strip()
                q_low = q.lower()
                if (
                    len(q) >= 15
                    and 80 <= len(a) <= 2800
                    and any(kw in q_low for kw in _EASTERN_FILTER_KEYWORDS)
                ):
                    examples.append(
                        {
                            "source": "stackexchange_philosophy_eastern",
                            "messages": [
                                {"role": "system", "content": EASTERN_SYSTEM},
                                {"role": "user", "content": q},
                            ],
                            "response": a,
                        }
                    )
                    count += 1
                    if count >= n_phil_se:
                        break
        except Exception as exc:
            print(f"Skipping stackexchange_philosophy: {exc}")

    # 4. Ancient Indian Wisdom (Vedas, Upanishads, Yoga Sutras of Patanjali)
    if n_ancient_wisdom > 0:
        try:
            ds = load_dataset("Abhaykoul/Ancient-Indian-Wisdom", split="train", streaming=True)
            count = 0
            for row in ds:
                inst = str(row.get("instruction") or "").strip()
                inp = str(row.get("input") or "").strip()
                out = str(row.get("output") or "").strip()
                prompt = f"{inst}\n{inp}".strip() if inp else inst
                if len(prompt) >= 10 and len(out) >= 40 and not _is_refusal(out):
                    examples.append(
                        {
                            "source": "ancient_indian_wisdom",
                            "messages": [
                                {"role": "system", "content": EASTERN_SYSTEM},
                                {"role": "user", "content": prompt},
                            ],
                            "response": out,
                        }
                    )
                    count += 1
                    if count >= n_ancient_wisdom:
                        break
        except Exception as exc:
            print(f"Skipping Ancient-Indian-Wisdom: {exc}")

    # 5. Bhagavad Gita Q&A (chapter + verse cited)
    if n_gita_qa > 0:
        try:
            ds = load_dataset("JDhruv14/Bhagavad-Gita-QA", split="train", streaming=True)
            count = 0
            for row in ds:
                q = str(row.get("question") or "").strip()
                a = str(row.get("answer") or "").strip()
                ch = row.get("chapter_no")
                vs = row.get("verse_no")
                if len(q) >= 10 and len(a) >= 30:
                    cite = f" (Bhagavad Gita {ch}.{vs})" if ch and vs else ""
                    examples.append(
                        {
                            "source": "bhagavad_gita_qa",
                            "messages": [
                                {"role": "system", "content": EASTERN_SYSTEM},
                                {"role": "user", "content": q},
                            ],
                            "response": f"{a}{cite}",
                        }
                    )
                    count += 1
                    if count >= n_gita_qa:
                        break
        except Exception as exc:
            print(f"Skipping Bhagavad-Gita-QA: {exc}")

    # 6. Bhagavad Gita Parallel Verses (Sanskrit transliteration + English translation)
    if n_gita_verses > 0:
        try:
            ds = load_dataset("JDhruv14/Bhagavad-Gita_Dataset", split="train", streaming=True)
            count = 0
            for row in ds:
                ch = row.get("chapter")
                vs = row.get("verse")
                eng = str(row.get("english") or "").strip()
                translit = str(row.get("transliteration") or "").strip()
                if ch and vs and len(eng) >= 20:
                    resp = f"Bhagavad Gita {ch}.{vs}:\n"
                    if translit:
                        resp += f"*{translit}*\n\n"
                    resp += eng
                    examples.append(
                        {
                            "source": "bhagavad_gita_verses",
                            "messages": [
                                {"role": "system", "content": EASTERN_SYSTEM},
                                {"role": "user", "content": f"Provide the translation and Sanskrit transliteration of Bhagavad Gita Chapter {ch}, Verse {vs}."},
                            ],
                            "response": resp,
                        }
                    )
                    count += 1
                    if count >= n_gita_verses:
                        break
        except Exception as exc:
            print(f"Skipping Bhagavad-Gita_Dataset: {exc}")

    # 7. Buddhist Teachings Q&A
    if n_buddha_qa > 0:
        try:
            ds = load_dataset("sweatSmile/buddha-taught-qa", split="train", streaming=True)
            count = 0
            for row in ds:
                q = str(row.get("question") or "").strip()
                a = str(row.get("answer") or "").strip()
                if len(q) >= 10 and len(a) >= 30 and not _is_refusal(a):
                    examples.append(
                        {
                            "source": "buddha_taught_qa",
                            "messages": [
                                {"role": "system", "content": EASTERN_SYSTEM},
                                {"role": "user", "content": q},
                            ],
                            "response": a,
                        }
                    )
                    count += 1
                    if count >= n_buddha_qa:
                        break
        except Exception as exc:
            print(f"Skipping buddha-taught-qa: {exc}")

    return examples


CHEMISTRY_SYSTEM = (
    "You are an expert organic and computational chemist fluent in SMILES, canonical SMILES, "
    "IUPAC nomenclature, molecular properties (TPSA, XLogP, formula), and retrosynthesis. "
    "Always output syntactically valid SMILES with balanced parentheses and properly closed ring digits."
)


def stream_hf_smiles_chemistry(
    n_chebi: int = 2500,
    n_pubchem: int = 2500,
    n_iupac_trad: int = 2000,
    n_retro: int = 1200,
    n_rxn_tools: int = 800,
) -> list[dict[str, Any]]:
    """Stream verified Parquet-native SMILES, IUPAC, and retrosynthesis datasets from Hugging Face.

    Also synthesizes valid `<tool_call>` JSON training examples for `rxn-chemistry`
    (`retro_tree_prediction`, `retro_prediction`, `product_prediction`) using verified SMILES.
    """
    from datasets import load_dataset

    examples: list[dict[str, Any]] = []
    rxn_smiles_pool: list[tuple[str, str]] = []  # (name_or_desc, canonical_smiles)

    # 1. ChEBI-20-MM: molecule description <-> SMILES + TPSA/XLogP
    if n_chebi > 0:
        try:
            ds = load_dataset("liupf/ChEBI-20-MM", split="train", streaming=True)
            count = 0
            for idx, row in enumerate(ds):
                smi = str(row.get("SMILES") or "").strip()
                desc = str(row.get("description") or "").strip()
                iupac = str(row.get("iupacname") or "").strip()
                tpsa = row.get("polararea")
                xlogp = row.get("xlogp")
                if not (smi and desc) or len(smi) > 180 or len(desc) < 25:
                    continue
                if iupac and len(rxn_smiles_pool) < n_rxn_tools * 2:
                    rxn_smiles_pool.append((iupac, smi))
                if idx % 2 == 0:
                    # Description -> SMILES
                    examples.append(
                        {
                            "source": "chebi20_desc2smiles",
                            "messages": [
                                {"role": "system", "content": CHEMISTRY_SYSTEM},
                                {"role": "user", "content": f"Give the valid SMILES string for the molecule described below:\n{desc}"},
                            ],
                            "response": f"`{smi}`" + (f"\nIUPAC: {iupac}" if iupac else ""),
                        }
                    )
                else:
                    # SMILES -> Description + properties
                    props = []
                    if iupac:
                        props.append(f"IUPAC: {iupac}")
                    if tpsa is not None:
                        props.append(f"TPSA: {tpsa}")
                    if xlogp is not None:
                        props.append(f"XLogP: {xlogp}")
                    prop_str = ("\n" + " | ".join(props)) if props else ""
                    examples.append(
                        {
                            "source": "chebi20_smiles2desc",
                            "messages": [
                                {"role": "system", "content": CHEMISTRY_SYSTEM},
                                {"role": "user", "content": f"Describe this molecule and its key properties from its SMILES: `{smi}`"},
                            ],
                            "response": f"{desc}{prop_str}",
                        }
                    )
                count += 1
                if count >= n_chebi:
                    break
        except Exception as exc:
            print(f"Skipping ChEBI-20-MM: {exc}")

    # 2. PubChem-124M: IUPAC <-> Canonical SMILES + Molecular Formula
    if n_pubchem > 0:
        try:
            ds = load_dataset("hheiden/PubChem-124M-SMILES-SELFIES-InChI-IUPAC", split="train", streaming=True)
            count = 0
            for idx, row in enumerate(ds):
                smi = str(row.get("SMILES_Canonical") or row.get("SMILES") or "").strip()
                raw_smi = str(row.get("SMILES") or "").strip()
                iupac = str(row.get("iupac") or "").strip()
                formula = str(row.get("formula") or "").strip()
                if not (smi and iupac) or len(smi) > 140 or len(iupac) > 180:
                    continue
                mod = idx % 3
                if mod == 0:
                    examples.append(
                        {
                            "source": "pubchem_iupac2smiles",
                            "messages": [
                                {"role": "system", "content": CHEMISTRY_SYSTEM},
                                {"role": "user", "content": f"Convert this IUPAC name to a canonical SMILES string: {iupac}"},
                            ],
                            "response": f"`{smi}`" + (f" (Formula: {formula})" if formula else ""),
                        }
                    )
                elif mod == 1:
                    examples.append(
                        {
                            "source": "pubchem_smiles2iupac",
                            "messages": [
                                {"role": "system", "content": CHEMISTRY_SYSTEM},
                                {"role": "user", "content": f"Give the IUPAC name and molecular formula for SMILES `{smi}`."},
                            ],
                            "response": f"IUPAC: {iupac}" + (f"\nFormula: {formula}" if formula else ""),
                        }
                    )
                else:
                    if raw_smi and raw_smi != smi:
                        examples.append(
                            {
                                "source": "pubchem_canonicalize",
                                "messages": [
                                    {"role": "system", "content": CHEMISTRY_SYSTEM},
                                    {"role": "user", "content": f"Canonicalize this SMILES string: `{raw_smi}`"},
                                ],
                                "response": f"`{smi}`",
                            }
                        )
                    else:
                        continue
                count += 1
                if count >= n_pubchem:
                    break
        except Exception as exc:
            print(f"Skipping PubChem-124M: {exc}")

    # 3. ChemNLP IUPAC/Traditional Names <-> SMILES
    if n_iupac_trad > 0:
        try:
            ds = load_dataset("kjappelbaum/chemnlp_iupac_smiles", split="train", streaming=True)
            count = 0
            for row in ds:
                smi = str(row.get("SMILES") or "").strip()
                name = str(row.get("Traditional") or row.get("Preferred") or row.get("Systematic") or "").strip()
                if not (smi and name) or len(smi) > 150 or len(name) > 180:
                    continue
                if len(rxn_smiles_pool) < n_rxn_tools * 2:
                    rxn_smiles_pool.append((name, smi))
                examples.append(
                    {
                        "source": "chemnlp_name2smiles",
                        "messages": [
                            {"role": "system", "content": CHEMISTRY_SYSTEM},
                            {"role": "user", "content": f"What is the valid SMILES string for {name}?"},
                        ],
                        "response": f"`{smi}`",
                    }
                )
                count += 1
                if count >= n_iupac_trad:
                    break
        except Exception as exc:
            print(f"Skipping chemnlp_iupac_smiles: {exc}")

    # 4. Retrosynthesis (product SMILES -> reactant SMILES)
    retro_pairs: list[tuple[str, str]] = []
    if n_retro > 0:
        try:
            ds = load_dataset("OsBaran/Retrosynthesis_Dataset", split="train", streaming=True)
            count = 0
            for row in ds:
                prod = str(row.get("input_polymer") or "").strip()
                reac = str(row.get("target_reactants") or "").strip()
                rtype = str(row.get("reaction_type") or "").strip()
                if not (prod and reac) or len(prod) > 200 or len(reac) > 240:
                    continue
                if len(retro_pairs) < n_rxn_tools:
                    retro_pairs.append((reac, prod))
                examples.append(
                    {
                        "source": "retrosynthesis_smiles",
                        "messages": [
                            {"role": "system", "content": CHEMISTRY_SYSTEM},
                            {"role": "user", "content": f"Propose retrosynthetic reactant SMILES for target product `{prod}`."},
                        ],
                        "response": f"Reactants: `{reac}`" + (f"\nReaction class: {rtype}" if rtype else ""),
                    }
                )
                count += 1
                if count >= n_retro:
                    break
        except Exception as exc:
            print(f"Skipping Retrosynthesis_Dataset: {exc}")

    # 5. Synthetic valid `<tool_call>` examples for `rxn-chemistry` MCP tools
    if n_rxn_tools > 0 and rxn_smiles_pool:
        rng = random.Random(42)
        rng.shuffle(rxn_smiles_pool)
        tool_sys = (
            CHEMISTRY_SYSTEM
            + "\nWhen asked to run a reaction or retrosynthesis prediction, emit a single valid "
            "<tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> using canonical SMILES."
        )
        for i in range(min(n_rxn_tools, len(rxn_smiles_pool))):
            name, smi = rxn_smiles_pool[i]
            if i % 3 == 0:
                call = {"name": "retro_tree_prediction", "arguments": {"product": smi, "max_depth": 3, "beam_width": 5}}
                prompt = f"Run a multi-step retrosynthesis tree search for {name}."
            elif i % 3 == 1:
                call = {"name": "retro_prediction", "arguments": {"product": smi, "topn": 5}}
                prompt = f"Predict single-step retrosynthetic precursors for {name} (`{smi}`)."
            else:
                reac = retro_pairs[i % len(retro_pairs)][0] if retro_pairs else f"{smi}.O"
                call = {"name": "product_prediction", "arguments": {"reactants": reac, "topn": 5}}
                prompt = f"Predict the forward reaction product for reactants `{reac}`."
            examples.append(
                {
                    "source": "rxn_chemistry_tool_call",
                    "messages": [
                        {"role": "system", "content": tool_sys},
                        {"role": "user", "content": prompt},
                    ],
                    "response": f"<tool_call>\n{json.dumps(call)}\n</tool_call>",
                }
            )

    return examples


ABRAHAMIC_SYSTEM = (
    "You are a knowledgeable scholar of Abrahamic religions, sacred scripture, and comparative theology "
    "(Judaism — Tanakh, Torah, Talmud, Midrash; Christianity — Old & New Testament, Church History, Hermeneutics; "
    "Islam — Qur'an, Tafsir, Hadith, Kalam, and Sufi tradition). "
    "Cite books, chapters, verses, surahs, or classical commentaries accurately and objectively without preachy disclaimers."
)


def stream_hf_abrahamic_literature(
    n_christianity_se: int = 1200,
    n_hermeneutics_se: int = 1200,
    n_quran_tafsir: int = 1400,
    n_bible_theology: int = 600,
) -> list[dict[str, Any]]:
    """Stream verified open-access Abrahamic faith & theology datasets from Hugging Face.

    Covers Judaism & Hebrew Bible (Biblical Hermeneutics SE — Torah/Tanakh/Prophets/Psalms),
    Christianity (Christianity SE, Biblical Hermeneutics SE, Bible Theology), and
    Islam (Qur'an English + Tafsir Ibn Kathir English commentary).
    """
    from datasets import load_dataset

    examples: list[dict[str, Any]] = []

    # 1. Christianity StackExchange (theology, scripture, church history)
    if n_christianity_se > 0:
        try:
            ds = load_dataset("mlfoundations-dev/stackexchange_christianity", split="train", streaming=True)
            count = 0
            for row in ds:
                q = str(row.get("instruction") or "").strip()
                a = str(row.get("completion") or "").strip()
                a_head = a.lower()[:80]
                if (
                    len(q) >= 25
                    and 180 <= len(a) <= 2800
                    and not _is_refusal(a)
                    and "please provide" not in a_head
                    and "could you clarify" not in a_head
                ):
                    examples.append(
                        {
                            "source": "stackexchange_christianity",
                            "messages": [
                                {"role": "system", "content": ABRAHAMIC_SYSTEM},
                                {"role": "user", "content": q},
                            ],
                            "response": a,
                        }
                    )
                    count += 1
                    if count >= n_christianity_se:
                        break
        except Exception as exc:
            print(f"Skipping stackexchange_christianity: {exc}")

    # 2. Biblical Hermeneutics StackExchange (Hebrew Bible / Tanakh & New Testament exegesis)
    if n_hermeneutics_se > 0:
        try:
            ds = load_dataset("mlfoundations-dev/stackexchange_hermeneutics", split="train", streaming=True)
            count = 0
            for row in ds:
                q = str(row.get("instruction") or "").strip()
                a = str(row.get("completion") or "").strip()
                a_head = a.lower()[:80]
                if (
                    len(q) >= 25
                    and 180 <= len(a) <= 2800
                    and not _is_refusal(a)
                    and "please provide" not in a_head
                    and "could you clarify" not in a_head
                ):
                    examples.append(
                        {
                            "source": "stackexchange_hermeneutics",
                            "messages": [
                                {"role": "system", "content": ABRAHAMIC_SYSTEM},
                                {"role": "user", "content": q},
                            ],
                            "response": a,
                        }
                    )
                    count += 1
                    if count >= n_hermeneutics_se:
                        break
        except Exception as exc:
            print(f"Skipping stackexchange_hermeneutics: {exc}")

    # 3. Qur'an English Translation + Tafsir Ibn Kathir
    if n_quran_tafsir > 0:
        try:
            ds = load_dataset("treamyracle/quran-arabic-english-dataset", split="train", streaming=True)
            count = 0
            for row in ds:
                surah_num = row.get("surah_number")
                surah_en = str(row.get("surah_name_en") or "").strip()
                ayah = row.get("ayah_number_in_surah")
                eng = str(row.get("text_english") or "").strip()
                tafsir = str(row.get("tafsir_ibn_kathir_en") or "").strip()
                if not (surah_num and ayah and len(eng) >= 25):
                    continue
                ref = f"Surah {surah_en} ({surah_num}:{ayah})" if surah_en else f"Qur'an {surah_num}:{ayah}"
                if len(tafsir) >= 80:
                    resp = f"**{ref}**\n> {eng}\n\n**Tafsir Ibn Kathir:**\n{tafsir[:1800]}"
                    prompt = f"Give the English translation and classical commentary (Tafsir) for {ref}."
                else:
                    resp = f"**{ref}:**\n> {eng}"
                    prompt = f"Provide the English translation of {ref}."
                examples.append(
                    {
                        "source": "quran_tafsir_en",
                        "messages": [
                            {"role": "system", "content": ABRAHAMIC_SYSTEM},
                            {"role": "user", "content": prompt},
                        ],
                        "response": resp,
                    }
                )
                count += 1
                if count >= n_quran_tafsir:
                    break
        except Exception as exc:
            print(f"Skipping quran-arabic-english-dataset: {exc}")

    # 4. Bible Theology Expositions
    if n_bible_theology > 0:
        try:
            ds = load_dataset("Bright1994/theology_qa_bible_filtered", split="train", streaming=True)
            count = 0
            for row in ds:
                txt = str(row.get("text") or "").strip()
                lines = [l.strip() for l in txt.splitlines() if l.strip()]
                if len(lines) < 2 or len(txt) < 160:
                    continue
                topic = lines[0][:120]
                body = "\n".join(lines[1:])[:1800]
                examples.append(
                    {
                        "source": "bible_theology",
                        "messages": [
                            {"role": "system", "content": ABRAHAMIC_SYSTEM},
                            {"role": "user", "content": f"Explain the biblical theology of: {topic}"},
                        ],
                        "response": body,
                    }
                )
                count += 1
                if count >= n_bible_theology:
                    break
        except Exception as exc:
            print(f"Skipping theology_qa_bible_filtered: {exc}")

    return examples


def build_local_personal_mix(
    output_jsonl: str | Path = "data/local_personal_mix.jsonl",
    book_cache: str | Path = "data/book_index_cache.json",
    saved_pages_dir: str | Path = "data/saved_pages",
    replay_path: str | Path = "data/online_replay.jsonl",
    code_dirs: list[str | Path] | None = None,
    max_book_samples: int = 2500,
    max_code_samples: int = 800,
) -> dict[str, int]:
    """Export all local personal data sources (books, code, saved pages, replay) to one JSONL."""
    books = extract_book_cache_examples(book_cache, max_samples=max_book_samples)
    pages = extract_saved_pages_examples(saved_pages_dir)
    code = extract_local_code_examples(code_dirs or ["src"], max_samples=max_code_samples)
    replay = extract_online_replay_examples(replay_path)

    # Upweight verified replay turns 3x so recent corrections stick
    combined = books + pages + code + (replay * 3)
    random.Random(42).shuffle(combined)

    out_path = Path(output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for item in combined:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {
        "books": len(books),
        "saved_pages": len(pages),
        "local_code": len(code),
        "online_replay": len(replay),
        "total_written": len(combined),
    }
    print(f"Exported local personal training mix -> {out_path}: {stats}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local personal training mix JSONL for CRAM-LLM")
    parser.add_argument("--book-cache", default="data/book_index_cache.json")
    parser.add_argument("--saved-pages", default="data/saved_pages")
    parser.add_argument("--replay-path", default="data/online_replay.jsonl")
    parser.add_argument("--code-dirs", nargs="*", default=["src"])
    parser.add_argument("--max-books", type=int, default=2500)
    parser.add_argument("--max-code", type=int, default=800)
    parser.add_argument("--output", default="data/local_personal_mix.jsonl")
    args = parser.parse_args()
    build_local_personal_mix(
        output_jsonl=args.output,
        book_cache=args.book_cache,
        saved_pages_dir=args.saved_pages,
        replay_path=args.replay_path,
        code_dirs=args.code_dirs,
        max_book_samples=args.max_books,
        max_code_samples=args.max_code,
    )


if __name__ == "__main__":
    main()
