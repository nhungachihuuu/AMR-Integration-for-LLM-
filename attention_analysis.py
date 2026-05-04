"""
Attention Analysis: AMR vs. Text Token Attribution
====================================================
Analyzes how much attention a fine-tuned LLaMA 8B model pays to
AMR spans vs. plain text spans across all layers and heads.

Changes vs. original:
  1. Chat template applied — raw user text is wrapped with
     tokenizer.apply_chat_template() before any tokenization so the
     model sees the exact format it was fine-tuned on.
  2. add_special_tokens=False — prevents a duplicate BOS token that
     the template already inserts.
  3. Chat template tokens classified as "special" — structural tokens
     like <|start_header_id|>, <|eot_id|>, "assistant", etc. are no
     longer counted as "text", fixing the inflated text fraction.
  4. BOS / attention-sink masking — column 0 is zeroed out and rows
     are renormalized before every attention computation.
  5. Per-token normalized ratio — amr_per_token / text_per_token
     controls for AMR linearizations being verbose.
  6. Generation-time attention — model.generate() captures, for every
     generated token, the top-k input tokens attended to, decoded and
     classified as AMR / text / special.

Usage:
    python attention_analysis_amr.py \
        --input_file inputs.jsonl \
        --output_file results.json \
        --job_id JOB --time TIME
"""

import re
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.utils.ckpt import _save_checkpoint, _reload_best_model, _reload_best_model_search
from src.model import load_model, llama_model_path
import traceback

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SpanAttentionStats:
    label: str
    token_indices: list
    token_count: int
    total_attention_received: float
    mean_attention_per_token: float
    attention_fraction: float


@dataclass
class GeneratedTokenAttention:
    generated_token_id: int
    generated_token_str: str
    top10_positions: list
    top10_tokens: list
    top10_weights: list
    top10_labels: list
    top10_amr_mass: float
    top10_text_mass: float
    top10_special_mass: float


@dataclass
class SampleResult:
    input_text: str
    token_count: int
    spans: list
    amr_fraction: float
    text_fraction: float
    other_fraction: float
    per_layer_amr_fraction: list
    per_layer_text_fraction: list
    amr_per_token: float
    text_per_token: float
    amr_text_per_token_ratio: float
    generated_tokens: list = field(default_factory=list)
    gen_aggregate_amr_top10_mass: float = 0.0
    gen_aggregate_text_top10_mass: float = 0.0


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

AMR_OPEN_TAG  = "<amr>"
AMR_CLOSE_TAG = "</amr>"

# ---------------------------------------------------------------------------
# Chat template
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are an expert in event argument extraction task for RAMS dataset.
Your task is to find argument for specific events.
You will be provided with a passage and the Abstract Meaning Representation (AMR) for each
of its sentences in the following format: After every sentence there will be a sequences
of token which represents that sentence's AMR.
You must use the semantic hints from AMRs to guide your understanding and solve the task."""

# Token IDs for LLaMA-3 special tokens (same values used in inference())
_BOS_ID = 128000   # <|begin_of_text|>
_SH_ID  = 128006   # <|start_header_id|>
_EH_ID  = 128007   # <|end_header_id|>
_EOT_ID = 128009   # <|eot_id|>


# apply_chat_template removed — token classification is done directly
# from token IDs via classify_token_ids(), not from a string.


def build_input_embeds(tokenizer, word_embedding, user_content: str, device="cuda"):
    """
    Replicate inference() embedding construction exactly — no newlines,
    matching the manual cat() in the original inference() method:

        BOS | SH system EH | SYSTEM_PROMPT | EOT |
        SH user EH | user_content | EOT |
        SH assistant EH

    Returns:
        inputs_embeds : (1, seq_len, hidden)  — ready for model()
        attention_mask: (1, seq_len)
        input_len     : int  — number of tokens (= seq_len)
    """
    def embed_ids(ids):
        return word_embedding(torch.tensor(ids, device=device))

    def tok(text):
        return tokenizer(text, add_special_tokens=False).input_ids

    # Exactly mirrors inference():
    #   bos | SH system_emb EH | prompt_emb | EOT
    #   SH user_emb EH | user_emb | EOT
    #   SH assistant_emb EH
    inputs_embeds = torch.cat([
        embed_ids([_BOS_ID]),
        embed_ids([_SH_ID]), embed_ids(tok("system")),    embed_ids([_EH_ID]),
        embed_ids(tok(SYSTEM_PROMPT)),
        embed_ids([_EOT_ID]),
        embed_ids([_SH_ID]), embed_ids(tok("user")),      embed_ids([_EH_ID]),
        embed_ids(tok(user_content)),
        embed_ids([_EOT_ID]),
        embed_ids([_SH_ID]), embed_ids(tok("assistant")), embed_ids([_EH_ID]),
    ], dim=0)   # (seq_len, hidden)

    seq_len = inputs_embeds.shape[0]
    inputs_embeds = inputs_embeds.unsqueeze(0)
    attention_mask = torch.ones(1, seq_len, device=device, dtype=torch.long)

    return inputs_embeds, attention_mask, seq_len


# ---------------------------------------------------------------------------
# Token classification — directly from token IDs (no string required)
# ---------------------------------------------------------------------------

def _get_token_id_sequence(tokenizer, user_content: str) -> list:
    """
    Return the flat list of token IDs that build_input_embeds() assembles.
    Mirrors inference() exactly — no newline tokens between headers and content.
    """
    def tok(text):
        return tokenizer(text, add_special_tokens=False).input_ids

    return (
        [_BOS_ID]
        + [_SH_ID] + tok("system")    + [_EH_ID] + tok(SYSTEM_PROMPT) + [_EOT_ID]
        + [_SH_ID] + tok("user")      + [_EH_ID] + tok(user_content)  + [_EOT_ID]
        + [_SH_ID] + tok("assistant") + [_EH_ID]
    )


def classify_token_ids(tokenizer, user_content: str) -> tuple:
    """
    Classify every token in the input sequence as "amr", "text", or "special"
    by working directly from token IDs — no string formatting needed.

    Strategy:
      1. Build the full token ID list (same order as build_input_embeds).
      2. Identify the contiguous slice that corresponds to user_content.
      3. Within that slice, detect <amr>...</amr> spans by re-tokenizing
         just the user_content and using char-offset mapping.
      4. Everything outside user_content is "special".

    Returns:
        label_map       : dict  label -> list of token indices
        token_ids       : list  of all token IDs (length = seq_len)
        user_start      : int   first index of user_content tokens
        user_end        : int   one-past-last index of user_content tokens
    """
    def tok(text):
        return tokenizer(text, add_special_tokens=False).input_ids

    system_ids        = tok("system")
    user_role_ids     = tok("user")
    asst_ids          = tok("assistant")
    system_prompt_ids = tok(SYSTEM_PROMPT)
    user_content_ids  = tok(user_content)

    # Build full sequence and record where user_content starts/ends
    # No newline tokens — matches inference() exactly
    prefix = (
        [_BOS_ID]
        + [_SH_ID] + system_ids + [_EH_ID] + system_prompt_ids + [_EOT_ID]
        + [_SH_ID] + user_role_ids + [_EH_ID]
    )
    user_start = len(prefix)
    user_end   = user_start + len(user_content_ids)

    suffix = (
        [_EOT_ID]
        + [_SH_ID] + asst_ids + [_EH_ID]
    )

    token_ids = prefix + user_content_ids + suffix
    seq_len   = len(token_ids)

    # ── classify user_content tokens as amr / text ──────────────────────────
    # Re-tokenize user_content with offset mapping to find <amr> char spans
    enc = tokenizer(
        user_content,
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    offsets      = enc["offset_mapping"][0].tolist()
    token_strs   = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())

    # Find <amr>...</amr> character spans inside user_content
    amr_spans = []
    for m in re.finditer(
        re.escape(AMR_OPEN_TAG) + r".*?" + re.escape(AMR_CLOSE_TAG),
        user_content, re.DOTALL
    ):
        amr_spans.append((m.start(), m.end()))

    def char_in_amr(cs, ce):
        if cs == ce:
            return False
        for a, b in amr_spans:
            if cs >= a and ce <= b:
                return True
        return False

    labels = {"amr": [], "text": [], "special": []}

    # Everything outside user_content slice is special
    for idx in range(seq_len):
        if idx < user_start or idx >= user_end:
            labels["special"].append(idx)

    # Classify tokens inside user_content
    for local_idx, ((cs, ce), tok_str) in enumerate(zip(offsets, token_strs)):
        global_idx = user_start + local_idx
        if char_in_amr(cs, ce):
            labels["amr"].append(global_idx)
        else:
            labels["text"].append(global_idx)

    return labels, token_ids, user_start, user_end


def build_token_label_array(label_map: dict, seq_len: int) -> list:
    arr = ["special"] * seq_len
    for label, indices in label_map.items():
        for i in indices:
            arr[i] = label
    return arr


# ---------------------------------------------------------------------------
# BOS / attention-sink masking
# ---------------------------------------------------------------------------

def mask_bos_sink(attn: torch.Tensor, bos_index: int = 0) -> torch.Tensor:
    """
    Zero out the BOS column and renormalize rows to sum to 1.
    attn shape: (layers, heads, seq, seq)
    """
    attn_masked = attn.clone()
    attn_masked[:, :, :, bos_index] = 0.0
    row_sums = attn_masked.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return attn_masked / row_sums


# ---------------------------------------------------------------------------
# Attention extraction — forward pass
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_attention_weights(model, tokenizer, word_embedding, user_content: str,
                          device="cuda", mask_bos=True):
    """
    Forward pass using inputs_embeds (matching inference() exactly).
    Returns (layers, heads, seq, seq) attention tensor and seq_len.
    """
    inputs_embeds, attention_mask, seq_len = build_input_embeds(
        tokenizer, word_embedding, user_content, device=device
    )
    outputs = model(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        output_attentions=True,
        return_dict=True,
    )
    attn = torch.stack([a.squeeze(0).cpu().float() for a in outputs.attentions])
    if mask_bos:
        attn = mask_bos_sink(attn)
    return attn, seq_len


# ---------------------------------------------------------------------------
# Attention extraction — generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_generation_attentions(model, tokenizer, word_embedding, user_content: str,
                              max_new_tokens=50, device="cuda", mask_bos=True):
    """
    Run model.generate() using inputs_embeds (matching inference() exactly).
    Returns generated_ids, per_step_attn list, input_len.
    """
    inputs_embeds, attention_mask, input_len = build_input_embeds(
        tokenizer, word_embedding, user_content, device=device
    )

    outputs = model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        output_attentions=True,
        return_dict_in_generate=True,
        do_sample=False,
        eos_token_id=_EOT_ID,
        use_cache=True,
    )

    generated_ids = outputs.sequences[0].tolist()   # no input_ids prefix when using embeds
    per_step_attn = []

    for step_attentions in outputs.attentions:
        layer_tensors = []
        for layer_attn in step_attentions:
            # (1, heads, 1, total_len) -> (heads, total_len)
            layer_tensors.append(layer_attn.squeeze(0).squeeze(1).cpu().float())
        stacked = torch.stack(layer_tensors)        # (layers, heads, total_len)
        stacked = stacked[:, :, :input_len]         # restrict to input tokens only

        if mask_bos:
            stacked[:, :, 0] = 0.0
            row_sums = stacked.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            stacked = stacked / row_sums

        per_step_attn.append(stacked)

    return generated_ids, per_step_attn, input_len


# ---------------------------------------------------------------------------
# Core analysis — encoder attention
# ---------------------------------------------------------------------------

def compute_received_attention(attn, token_indices, layer_agg="mean", head_agg="mean"):
    col_sum = attn[:, :, :, token_indices].sum(dim=-1).sum(dim=-1)  # (layers, heads)

    if head_agg == "mean":
        per_layer = col_sum.mean(dim=-1)
    elif head_agg == "max":
        per_layer = col_sum.max(dim=-1).values
    else:
        raise ValueError(f"head_agg must be mean|max, got {head_agg}")

    per_layer_list = per_layer.tolist()

    if layer_agg == "mean":
        scalar = per_layer.mean().item()
    elif layer_agg == "last":
        scalar = per_layer[-1].item()
    elif layer_agg == "all":
        scalar = per_layer.sum().item()
    else:
        raise ValueError(f"layer_agg must be mean|last|all, got {layer_agg}")

    return scalar, per_layer_list


def analyze_sample(model, tokenizer, word_embedding, raw_text: str, device="cuda",
                   layer_agg="mean", head_agg="mean", mask_bos=True) -> SampleResult:
    """Full pipeline for one input string."""

    # 1. Classify tokens directly from token IDs (no string formatting needed)
    label_map, token_ids, user_start, user_end = classify_token_ids(tokenizer, raw_text)
    seq_len = len(token_ids)

    # 2. Get attention via inputs_embeds (matching inference() exactly)
    attn, seq_len = get_attention_weights(model, tokenizer, word_embedding, raw_text,
                                          device=device, mask_bos=mask_bos)
    num_layers = attn.shape[0]

    # 4. Total mass excluding BOS (index 0)
    non_bos = list(range(1, seq_len))
    total_attn_mass, _ = compute_received_attention(attn, non_bos, layer_agg, head_agg)

    # 5. Per-span stats
    span_results = []
    per_layer_fracs = {}

    for label, indices in label_map.items():
        indices_no_bos = [i for i in indices if i != 0]
        if not indices_no_bos:
            continue
        scalar, per_layer = compute_received_attention(
            attn, indices_no_bos, layer_agg, head_agg
        )
        fraction = scalar / total_attn_mass if total_attn_mass > 0 else 0.0
        n_tokens = len(indices_no_bos)
        # Per-token attention per layer: how much attention does each token
        # in this span receive on average in this layer?
        # Units: attention weight per token per layer.
        # AMR and text curves are now directly comparable — if AMR curve is
        # above text curve at layer L, that layer attends more to each AMR
        # token than each text token.
        per_layer_fracs[label] = [
            v / (n_tokens + 1e-12)
            for v in per_layer
        ]
        span_results.append(SpanAttentionStats(
            label=label,
            token_indices=indices_no_bos,
            token_count=len(indices_no_bos),
            total_attention_received=scalar,
            mean_attention_per_token=scalar / len(indices_no_bos),
            attention_fraction=fraction,
        ))

    # 6. Per-token ratio
    amr_span  = next((s for s in span_results if s.label == "amr"),  None)
    text_span = next((s for s in span_results if s.label == "text"), None)
    amr_per_token  = amr_span.mean_attention_per_token  if amr_span  else 0.0
    text_per_token = text_span.mean_attention_per_token if text_span else 0.0
    ratio = amr_per_token / (text_per_token + 1e-12)

    def frac(lbl):
        for s in span_results:
            if s.label == lbl:
                return s.attention_fraction
        return 0.0

    # Diagnostics
    bos_col_mean = attn[:, :, :, 0].mean().item()
    special_count = len(label_map.get("special", []))
    amr_count     = len(label_map.get("amr",     []))
    text_count    = len(label_map.get("text",    []))
    print(f"  [BOS col mean after masking]: {bos_col_mean:.6f}  (target: 0.0)")
    print(f"  Token breakdown — special: {special_count}  amr: {amr_count}  text: {text_count}  (user tokens: {user_start}..{user_end})")
    print(f"  AMR per-token: {amr_per_token:.5f}  Text per-token: {text_per_token:.5f}  Ratio: {ratio:.3f}")

    return SampleResult(
        input_text=raw_text[:200] + "...",
        token_count=seq_len,
        spans=span_results,
        amr_fraction=frac("amr"),
        text_fraction=frac("text"),
        other_fraction=frac("special"),
        per_layer_amr_fraction=per_layer_fracs.get("amr", []),
        per_layer_text_fraction=per_layer_fracs.get("text", []),
        amr_per_token=amr_per_token,
        text_per_token=text_per_token,
        amr_text_per_token_ratio=ratio,
    )


# ---------------------------------------------------------------------------
# Generation-time attention analysis
# ---------------------------------------------------------------------------

def analyze_generation(model, tokenizer, word_embedding, raw_text: str, max_new_tokens=50,
                       device="cuda", top_k=50, mask_bos=True):
    """
    Run generation and report, for each generated token, which input
    tokens it attended to most (top-k, decoded, labeled AMR/text/special).
    """
    # Classify tokens directly from token IDs
    label_map, token_ids, user_start, user_end = classify_token_ids(tokenizer, raw_text)
    input_tokens    = tokenizer.convert_ids_to_tokens(token_ids)
    token_label_arr = build_token_label_array(label_map, len(token_ids))

    generated_ids, per_step_attn, input_len = get_generation_attentions(
        model, tokenizer, word_embedding, raw_text,
        max_new_tokens=max_new_tokens, device=device, mask_bos=mask_bos,
    )

    # Print full generated text for sanity check
    gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    print(f"\n  Generated text: \"{gen_text}\"")

    gen_token_attns = []

    for step_idx, (gen_id, step_attn) in enumerate(zip(generated_ids, per_step_attn)):
        # step_attn: (layers, heads, input_len)
        # Flatten all leading dims then average -> (input_len,)
        flat      = step_attn.reshape(-1, step_attn.shape[-1])
        mean_attn = flat.mean(dim=0)

        assert mean_attn.dim() == 1, \
            f"Expected 1-D mean_attn, got shape {mean_attn.shape}"

        k = min(top_k, mean_attn.shape[0])
        topk_vals, topk_idxs = torch.topk(mean_attn, k)
        topk_idxs = topk_idxs.view(-1).tolist()
        topk_vals = topk_vals.view(-1).tolist()

        top_tokens = [input_tokens[i] for i in topk_idxs]
        top_labels = [token_label_arr[i] for i in topk_idxs]

        total_top = sum(topk_vals) + 1e-12
        norm_w    = [v / total_top for v in topk_vals]

        amr_mass     = sum(w for w, l in zip(norm_w, top_labels) if l == "amr")
        text_mass    = sum(w for w, l in zip(norm_w, top_labels) if l == "text")
        special_mass = sum(w for w, l in zip(norm_w, top_labels) if l == "special")

        gen_tok_str = tokenizer.convert_ids_to_tokens([gen_id])[0]

        gen_token_attns.append(GeneratedTokenAttention(
            generated_token_id=gen_id,
            generated_token_str=gen_tok_str,
            top10_positions=topk_idxs,
            top10_tokens=top_tokens,
            top10_weights=[round(v, 6) for v in topk_vals],
            top10_labels=top_labels,
            top10_amr_mass=round(amr_mass, 4),
            top10_text_mass=round(text_mass, 4),
            top10_special_mass=round(special_mass, 4),
        ))

        print(f"\n  Generated [{step_idx+1}]: '{gen_tok_str}'  (id={gen_id})")
        print(f"    AMR mass: {amr_mass:.3f}  Text mass: {text_mass:.3f}  Special: {special_mass:.3f}")
        print(f"    {'Pos':>5}  {'Token':<22}  {'Label':<10}  {'Weight':>8}")
        for pos, tok, lbl, wt in zip(topk_idxs, top_tokens, top_labels, topk_vals):
            print(f"    {pos:>5}  {tok:<22}  {lbl:<10}  {wt:>8.5f}")

    agg_amr  = float(np.mean([g.top10_amr_mass  for g in gen_token_attns])) if gen_token_attns else 0.0
    agg_text = float(np.mean([g.top10_text_mass for g in gen_token_attns])) if gen_token_attns else 0.0

    print(f"\n  Generation aggregate —")
    print(f"  Mean AMR  mass in top-{top_k} : {agg_amr:.4f}")
    print(f"  Mean Text mass in top-{top_k} : {agg_text:.4f}")

    return gen_token_attns, agg_amr, agg_text


# ---------------------------------------------------------------------------
# Batch analysis
# ---------------------------------------------------------------------------

def analyze_batch(model, tokenizer, word_embedding, texts: list, device="cuda",
                  layer_agg="mean", head_agg="mean", mask_bos=True,
                  max_new_tokens=50, run_generation=True, verbose=True) -> dict:

    results = []
    for i, text in enumerate(texts):
        # token count on formatted text for display
        _, token_ids_preview, _, _ = classify_token_ids(tokenizer, text)
        n_tok = len(token_ids_preview)
        if verbose:
            print(f"\n{'─'*60}")
            print(f"  Sample {i+1}/{len(texts)}  ({n_tok} tokens after chat template)")
            print(f"{'─'*60}")
        try:
            r = analyze_sample(model, tokenizer, word_embedding, text, device,
                               layer_agg, head_agg, mask_bos=mask_bos)

            if run_generation:
                gen_attns, agg_amr, agg_text = analyze_generation(
                    model, tokenizer, word_embedding, text,
                    max_new_tokens=max_new_tokens, device=device, mask_bos=mask_bos,
                )
                r.generated_tokens = gen_attns
                r.gen_aggregate_amr_top10_mass  = agg_amr
                r.gen_aggregate_text_top10_mass = agg_text

            results.append(r)
        except Exception as e:
            print(f"\nFAILED sample {i}: {e}\n")
            traceback.print_exc()
            raise

    if not results:
        raise ValueError("No results produced.")

    amr_fracs  = [r.amr_fraction  for r in results]
    text_fracs = [r.text_fraction for r in results]
    amr_pt     = [r.amr_per_token  for r in results]
    text_pt    = [r.text_per_token for r in results]
    ratios     = [r.amr_text_per_token_ratio for r in results]
    gen_amr    = [r.gen_aggregate_amr_top10_mass  for r in results if r.generated_tokens]
    gen_text   = [r.gen_aggregate_text_top10_mass for r in results if r.generated_tokens]

    summary = {
        "num_samples": len(results),
        "amr": {
            "mean_attention_fraction":   float(np.mean(amr_fracs)),
            "std_attention_fraction":    float(np.std(amr_fracs)),
            "median_attention_fraction": float(np.median(amr_fracs)),
        },
        "text": {
            "mean_attention_fraction":   float(np.mean(text_fracs)),
            "std_attention_fraction":    float(np.std(text_fracs)),
            "median_attention_fraction": float(np.median(text_fracs)),
        },
        "amr_vs_text_ratio": float(np.mean(amr_fracs)) / (float(np.mean(text_fracs)) + 1e-12),
        "per_token_normalized": {
            "amr_per_token_mean":  float(np.mean(amr_pt)),
            "text_per_token_mean": float(np.mean(text_pt)),
            "ratio_mean":          float(np.mean(ratios)),
            "ratio_std":           float(np.std(ratios)),
            "ratio_median":        float(np.median(ratios)),
        },
        "generation_top_k": {
            "mean_amr_mass":  float(np.mean(gen_amr))  if gen_amr  else None,
            "mean_text_mass": float(np.mean(gen_text)) if gen_text else None,
            "std_amr_mass":   float(np.std(gen_amr))   if gen_amr  else None,
            "std_text_mass":  float(np.std(gen_text))  if gen_text else None,
        },
        "per_sample": [
            {
                "token_count":    r.token_count,
                "amr_fraction":   r.amr_fraction,
                "text_fraction":  r.text_fraction,
                "amr_per_token":  r.amr_per_token,
                "text_per_token": r.text_per_token,
                "amr_text_per_token_ratio": r.amr_text_per_token_ratio,
                "spans": [asdict(s) for s in r.spans],
                "gen_aggregate_amr_top10_mass":  r.gen_aggregate_amr_top10_mass,
                "gen_aggregate_text_top10_mass": r.gen_aggregate_text_top10_mass,
                "generated_tokens": [asdict(g) for g in r.generated_tokens],
            }
            for r in results
        ],
        # per_layer curves = attention received per token per layer.
        # Directly comparable: if amr > text at layer L, that layer attends
        # more to each AMR token than each text token.
        "per_layer_amr_per_token":  _average_curves([r.per_layer_amr_fraction  for r in results if r.per_layer_amr_fraction]),
        "per_layer_text_per_token": _average_curves([r.per_layer_text_fraction for r in results if r.per_layer_text_fraction]),
    }
    return summary


def _average_curves(curves):
    if not curves:
        return []
    min_len = min(len(c) for c in curves)
    arr = np.array([c[:min_len] for c in curves])
    return arr.mean(axis=0).tolist()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_pretrain_model(args):
    print("Creating model ...")
    args.llm_model_path = llama_model_path[args.llm_model_name]
    wrapper = load_model[args.model_name](args=args)
    wrapper = _reload_best_model_search(wrapper, args.job_id, args.time, args)
    print("Model loaded successfully.")
    wrapper.to("cuda:0")
    wrapper.eval()
    # word_embedding must come from the wrapper (same object used in inference())
    return wrapper.model, wrapper.tokenizer, wrapper.word_embedding


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_model_name",      default="8b")
    parser.add_argument("--model_name",          default="llm_amr_single")
    parser.add_argument("--llm_model_path",      type=str, default=None)
    parser.add_argument("--output_dir",          default="/scratch/hoanguyen/thesis/graphprompter_out/output")
    parser.add_argument("--input_file",          default=None)
    parser.add_argument("--single_text",         default=None)
    parser.add_argument("--output_file",         default="/scratch/hoanguyen/thesis/graphprompter-working/attention_results.json")
    parser.add_argument("--plot_dir",            default=".")
    parser.add_argument("--layer_agg",           default="mean", choices=["mean", "last", "all"])
    parser.add_argument("--head_agg",            default="mean", choices=["mean", "max"])
    parser.add_argument("--device",              default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_samples",         type=int, default=None)
    parser.add_argument("--max_new_tokens",      type=int, default=50)
    parser.add_argument("--top_k",               type=int, default=50)
    parser.add_argument("--no_bos_masking",      action="store_true")
    parser.add_argument("--no_generation",       action="store_true")
    parser.add_argument("--lora",                type=int, default=7)
    parser.add_argument("--llm_frozen",          default=None)
    parser.add_argument("--phase2",              default=None)
    parser.add_argument("--phase2_checkpoint",   default=None)
    parser.add_argument("--job_id",              type=str, required=True)
    parser.add_argument("--time",                type=str, required=True)
    parser.add_argument("--disable_flash_atten", action="store_true")
    args = parser.parse_args()

    mask_bos = not args.no_bos_masking
    model, tokenizer, word_embedding = load_pretrain_model(args)

    # Sanity-check: print token IDs and count for a dummy input so you can
    # verify the sequence length and structure matches fine-tuning.
    print("\n=== TOKEN SEQUENCE PREVIEW ===")
    _, preview_ids, p_start, p_end = classify_token_ids(tokenizer, "TEST USER CONTENT")
    print(f"  Total tokens : {len(preview_ids)}")
    print(f"  User content : positions {p_start}..{p_end}")
    print(f"  First 10 ids : {preview_ids[:10]}")
    print(f"  Last  10 ids : {preview_ids[-10:]}")
    print("=== END PREVIEW ===\n")
    Path(args.plot_dir).mkdir(parents=True, exist_ok=True)

    # Single text mode
    if args.single_text:
        print("\nAnalyzing single input ...")
        result = analyze_sample(model, tokenizer, word_embedding, args.single_text,
                                device=args.device, layer_agg=args.layer_agg,
                                head_agg=args.head_agg, mask_bos=mask_bos)
        print(f"\n{'─'*55}")
        print(f"  Token count : {result.token_count}")
        for s in result.spans:
            print(f"  {s.label:<8}  count={s.token_count:<5} "
                  f"fraction={s.attention_fraction:.4f}  "
                  f"per_token={s.mean_attention_per_token:.5f}")
        print(f"  AMR/Text per-token ratio: {result.amr_text_per_token_ratio:.3f}")
        print(f"{'─'*55}\n")
        if not args.no_generation:
            analyze_generation(model, tokenizer, word_embedding, args.single_text,
                               max_new_tokens=args.max_new_tokens,
                               device=args.device, top_k=args.top_k,
                               mask_bos=mask_bos)
        return

    # Batch mode
    if args.input_file:
        with open(args.input_file) as f:
            texts = [json.loads(line)["text"] for line in f if line.strip()]
        if args.max_samples:
            texts = texts[:args.max_samples]
    else:
        print("No input provided — running on built-in example.")
        # texts = [EXAMPLE_INPUT]
        texts = EXAMPLE_INPUT

    print(f"\nAnalyzing {len(texts)} sample(s) ...")
    summary = analyze_batch(
        model, tokenizer, word_embedding, texts,
        device=args.device, layer_agg=args.layer_agg, head_agg=args.head_agg,
        mask_bos=mask_bos, max_new_tokens=args.max_new_tokens,
        run_generation=not args.no_generation,
    )

    out_path = Path(args.output_file)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nResults saved to {out_path}")

    print(f"\n{'='*60}")
    print("  ATTENTION ATTRIBUTION SUMMARY")
    print(f"{'='*60}")
    print(f"  Samples analyzed         : {summary['num_samples']}")
    print(f"  AMR  attention fraction  : {summary['amr']['mean_attention_fraction']:.4f}"
          f" +/- {summary['amr']['std_attention_fraction']:.4f}")
    print(f"  Text attention fraction  : {summary['text']['mean_attention_fraction']:.4f}"
          f" +/- {summary['text']['std_attention_fraction']:.4f}")
    print(f"  AMR/Text frac ratio      : {summary['amr_vs_text_ratio']:.3f}")
    pt = summary["per_token_normalized"]
    print(f"\n  -- Per-token normalized (controls for AMR verbosity) --")
    print(f"  AMR  per-token mean      : {pt['amr_per_token_mean']:.5f}")
    print(f"  Text per-token mean      : {pt['text_per_token_mean']:.5f}")
    print(f"  AMR/Text per-token ratio : {pt['ratio_mean']:.3f} +/- {pt['ratio_std']:.3f}")
    print(f"  (>1.0 = model attends MORE to each AMR token than each text token)")
    g = summary["generation_top_k"]
    if g["mean_amr_mass"] is not None:
        print(f"\n  -- Generation top-10 attention mass --")
        print(f"  Mean AMR  mass : {g['mean_amr_mass']:.4f} +/- {g['std_amr_mass']:.4f}")
        print(f"  Mean Text mass : {g['mean_text_mass']:.4f} +/- {g['std_text_mass']:.4f}")
    print(f"{'='*60}\n")
    print("Done.")


# ---------------------------------------------------------------------------
# Built-in example  (raw user content — chat template applied at runtime)
# ---------------------------------------------------------------------------

# EXAMPLE_INPUT = """Passage: Three specific points illustrate why Americans see Trump as the problem:<amr>(i / illustrate-01 3:ARG0 (p3 / point-04 2:quant 3 0:ARG1-of (s2 / specific-02 1)):ARG1 (t / thing 4:ARG0-of (c / cause-01 4:ARG1 (s / see-01 6:ARG0 (p / person 5:mod (c2 / country 5:name (n / name 5:op1 "America" 5))):ARG1 (p2 / person 7:name (n2 / name 7:op1 "Trump" 7)):ARG2 (p4 / problem 10)))))</amr>1) Trump has trouble working with people beyond his base.<amr>(h / have-trouble-04 4:li 1 0:ARG0 (p / person 2:name (n / name 2:op1 "Trump" 2)):ARG1 (w / work-01 5:ARG0 p:ARG3 (p2 / person 7:mod (b2 / beyond 8:op1 (b / base 10:poss p)))))</amr>In Saddam Hussein's Iraq that might work when opponents can be thrown in jail or exterminated.<amr>(p3 / possible-01 6:ARG1 (w / work-09 7:ARG1 (t / that 5):time (p4 / possible-01 10:ARG1 (o2 / or 15:op1 (t2 / throw-01 12:ARG1 (p2 / person 9:ARG0-of (o / oppose-01 9)):ARG2 (j / jail 14)):op2 (e / exterminate-01 16:ARG1 p2)))):location (c / country 4:name (n2 / name 4:op1 "Iraq" 4):poss (p / person 2:name (n / name 1:op1 "Saddam" 1:op2 "Hussein" 2))))</amr>
# - Event trigger: exterminated 
# - Event type: life.die.n/a 
# - Argument roles: victim, place
# """
EXAMPLE_INPUT=[
"""-Passage:""This could mean a three-party alliance, rather than two-sided alliances [of the US and Japan, and the US and South Korea], and this would pose a damaging threat to the stability of Northeast Asia,""Song said.
<amr>
(s / say-01
   :ARG0 (p2 / person
             :name (n5 / name
                       :op1 ""Song""))
   :ARG1 (a5 / and
             :op1 (p3 / possible-01
                      :ARG1 (m / mean-01
                               :ARG1 (t / this)
                               :ARG2 (a / ally-01
                                        :ARG1-of (i / instead-of-91
                                                    :ARG2 (a2 / ally-01
                                                              :ARG1 (a3 / and
                                                                        :op1 (c / country
                                                                                :name (n / name
                                                                                         :op1 ""US"")
                                                                                :op2 (a4 / and
                                                                                         :op2 (c3 / country
                                                                                                  :name (n3 / name
                                                                                                            :op1 ""South""
                                                                                                            :op2 ""Korea""))))
                                                                        :op1 (c2 / country
                                                                                 :name (n2 / name
                                                                                           :op1 ""Japan"")))
                                                              :mod (o / one-sided
                                                                      :quant 2)))
                                        :ARG2 (p / party
                                                 :quant 3))))
             :op2 (t2 / threaten-01
                      :ARG0 a2
                      :ARG0-of (d / damage-01)
                      :ARG1 (s2 / stability
                                :poss (w / world-region
                                         :name (n4 / name
                                                   :op1 ""Northeast""
                                                   :op2 ""Asia""))))))
</amr>
If South Korea drifts into the orbit of the US and Japan, China's influence on the Korean peninsula could be badly compromised.
<amr>
(p2 / possible-01
    :ARG1 (c / compromise-02
             :ARG1 (i / influence-01
                      :ARG0 (c4 / country
                                :name (n4 / name
                                          :op1 ""China""))
                      :ARG1 (p / peninsula
                               :name (n5 / name
                                         :op1 ""Korean""
                                         :op2 ""Peninsula"")))
             :ARG1-of (b / bad-05))
    :condition (d / drift-01
                  :destination (o / orbit-01
                                  :ARG0 (a / and
                                           :op1 (c2 / country
                                                    :name (n2 / name
                                                              :op1 ""US""))
                                           :op2 (c3 / country
                                                    :name (n3 / name
                                                              :op1 ""Japan"")))))
    :rel (n / name
            :op1 ""South""
            :op2 ""Korea""))
</amr>
At a military parade in Beijing to mark the 70th anniversary of the surrender of Japan last ­September, South Korean President Park Geun-hye was the only American ally present, standing with President Xi Jinping and Russian President Vladimir Putin.
<amr>
(p5 / present-02
    :ARG1 (p2 / person
              :name (n4 / name
                        :op1 ""Park""
                        :op2 ""Moo-hyun"")
              :ARG0-of (h / have-org-role-91
                          :ARG1 (c3 / country
                                    :name (n3 / name
                                              :op1 ""South""
                                              :op2 ""Korea""))
                          :ARG2 (p6 / president))
              :ARG1-of (a / ally-01
                          :ARG2 (c4 / country
                                    :name (n5 / name
                                              :op1 ""America"")))
              :ARG1-of (s / stand-01
                          :ARG2 (a2 / and
                                    :op1 (p3 / person
                                             :name (n6 / name
                                                       :op1 ""Xi""
                                                       :op2 ""Jinping"")
                                             :ARG0-of (h2 / have-org-role-91
                                                          :ARG2 (p7 / president)))
                                    :op2 (p4 / person
                                             :name (n8 / name
                                                       :op1 ""Vladimir""
                                                       :op2 ""Putin"")
                                             :ARG0-of (h3 / have-org-role-91
                                                          :ARG1 (c5 / country
                                                                    :name (n7 / name
                                                                              :op1 ""Russia""))
                                                          :ARG2 (p8 / president)))))
              :mod (o / only))
    :time (p / parade-02
             :ARG0-of (m / mark-01
                         :ARG1 (a3 / anniversary
                                   :ord (o2 / ordinal-entity
                                            :value 70)
                                   :topic (s2 / surrender-01
                                              :ARG0 (c2 / country
                                                        :name (n2 / name
                                                                  :op1 ""Japan""))
                                              :time (d / date-entity
                                                       :mod (l / last)
                                                       :month 9))))
             :location (c / city
                          :name (n / name
                                   :op1 ""Beijing""))
             :mod (m2 / military)))
</amr>
A few months later, the US and Seoul announced they would ­deploy the Terminal High Altitude Area Defense, or THAAD, system.
<amr>
(a3 / announce-01
    :ARG0 (a2 / and
              :op1 (c2 / country
                       :name (n / name
                                :op1 ""US""))
              :op2 (c / city
                      :name (n2 / name
                                :op1 ""Seoul"")))
    :ARG1 (d / deploy-01
             :ARG0 a2
             :ARG1 (s / system
                      :name (n3 / name
                                :op1 ""Terminal""
                                :op2 ""High""
                                :op3 ""Area""
                                :op4 ""Defense"")))
    :rel (l / Altitude)
    :time (a / after
             :quant (f / few
                       :op1 (t / temporal-quantity
                               :quant 1
                               :unit (m / month)))))
</amr>
Its stated purpose is to counter North Korea's missile threat, but it could also be used to watch China.
<amr>
(c / contrast-01
   :ARG1 (h / have-purpose-91
            :ARG1 (i / it)
            :ARG1-of (s / state-01
                        :ARG0 i)
            :ARG2 (c2 / counter-01
                      :ARG0 i
                      :ARG1 (t / threaten-01
                               :ARG0 (c3 / country
                                         :name (n / name
                                                  :op1 ""North""
                                                  :op2 ""Korea""))
                               :ARG1 (m / missile))))
   :ARG2 (p / possible-01
            :ARG1 (u / use-01
                     :ARG1 i
                     :ARG2 (w / watch-01
                              :ARG0 i
                              :ARG1 (c4 / country
                                        :name (n2 / name
                                                  :op1 ""China"")))
                     :mod (a / also))))
</amr>
- Event trigger: surrender
- Event type: conflict.yield.n/a
- Argument roles: place, recipient, yielder""",
"""-Passage:Assad ’s recent military advances around Aleppo – Syria ’s second city – have largely been enabled by the ferocity of Russian airstrikes against opposition positions.
<amr>
(e / enable-01
   :ARG1 (f / ferocity
            :poss (s / strike-01
                     :ARG0 (c3 / country
                               :name (n4 / name
                                         :op1 ""Russia""))
                     :ARG1 (p2 / position
                               :ARG0-of (o / oppose-01))
                     :path (a2 / air)))
   :ARG2 (a / advance-01
            :ARG1 (p / person
                     :name (n / name
                              :op1 ""Assad""))
            :location (a3 / around
                          :op1 (c / city
                                  :name (c2 / country
                                            :name (n3 / name
                                                      :op1 ""Syria""))
                                  :ord (o2 / ordinal-entity
                                           :value 2)))
            :mod (m / military)
            :time (r / recent))
   :degree (l / large)
   :rel (n2 / name
            :op1 ""Aleppo""))
</amr>
There is scepticism that the ceasefire will hold due to the difficulties in marking out what territory is covered, and the way in which some opposition groups are interwoven with al-Nusra Front.
<amr>
(s / skeptical
   :ARG1-of (c / cause-01
               :ARG0 (a / and
                        :op1 (d / difficult
                                :domain (m / mark-02
                                           :ARG1 (t / territory
                                                    :ARG1-of (c3 / cover-01))))
                        :op2 (w / way
                                :manner-of (i / interlink-01
                                              :ARG1 (g / group
                                                       :quant (s2 / some)
                                                       :ARG0-of (o / oppose-01))
                                              :ARG2 (c4 / criminal-organization
                                                        :name (n / name
                                                                 :op1 ""al-Nusra""
                                                                 :op2 ""Front""))))))
   :topic (h / hold-03
             :ARG1 (c2 / cease-01
                       :ARG1 (f / fire-01))))
</amr>
The Syrian government stressed the importance of sealing the borders, halting foreign support to armed groups and “preventing these organisations from strengthening their capabilities or changing their positions”, in order to avoid wrecking the agreement.
<amr>
(s3 / stress-01
    :purpose (a4 / avoid-01
                 :ARG0 (g2 / government-organization
                           :ARG0-of (g / govern-01
                                       :ARG1 (c3 / country
                                                 :name (n / name
                                                          :op1 ""Syria""))))
                 :ARG1 (w / wreck-01
                          :ARG0 g2
                          :ARG1 (a / agree-01)))
    :ARG0 g2
    :ARG1 (i / important-01
             :ARG1 (a2 / and
                       :op1 (s / seal-01
                               :ARG0 g2
                               :ARG1 (b / border))
                       :op2 (h / halt-01
                               :ARG0 g2
                               :ARG1 (s4 / support-01
                                         :ARG1 (g3 / group
                                                   :ARG1-of (a3 / arm-01))
                                         :mod (f / foreign)))
                       :op3 (p2 / prevent-01
                                :ARG1 (o / or
                                         :op1 (s2 / strengthen-01
                                                  :ARG0 g3
                                                  :ARG1 (c / capable-01
                                                           :ARG1 g3))
                                         :op2 (c2 / change-01
                                                  :ARG0 g3
                                                  :ARG1 (p / position-02
                                                           :ARG0 g3)))))))
</amr>
Assad believes Turkey has acted as a supply line for foreign fighters supporting both the “moderate” opposition and Isis.
<amr>
(b / believe-01
   :ARG0 (p / person
            :name (n / name
                     :op1 ""Assad""))
   :ARG1 (a / act-01
            :ARG0 (c / country
                     :name (n2 / name
                               :op1 ""Turkey""))
            :ARG1 (l / line
                     :instrument-of (s / supply-01
                                       :ARG2 (p2 / person
                                                 :ARG0-of (f / fight-01)
                                                 :ARG0-of (s2 / support-01
                                                              :ARG1 (a2 / and
                                                                        :op1 (o / oppose-01
                                                                                :ARG1-of (m / moderate-03))
                                                                        :op2 (c2 / criminal-organization
                                                                                 :name (n3 / name
                                                                                           :op1 ""Isis""))))
                                                 :mod (f2 / foreign))))))
</amr>
Turkey has welcomed the ceasefire plan, but is under pressure from the UN to allow entry to tens of thousands more refugees massed on the Syrian border.
<amr>
(c2 / contrast-01
    :ARG1 (w / welcome-01
             :ARG0 (c3 / country
                       :name (n / name
                                :op1 ""Turkey""))
             :ARG1 (p / plan-01
                      :ARG1 (c / cease-01
                               :ARG1 (f / fire-01))))
    :ARG2 (p2 / pressure-01
              :ARG0 (o / organization
                       :name (n2 / name
                                 :op1 ""UN""))
              :ARG1 c3
              :ARG2 (a / allow-01
                       :ARG0 c3
                       :ARG1 (e / enter-01
                                :ARG0 (r / refugee
                                         :quant (m3 / multiple
                                                    :op1 10000)
                                         :ARG0-of (m / mass-01
                                                     :location (b / border-01
                                                                  :ARG1 c3
                                                                  :ARG2 (c4 / country
                                                                            :name (n3 / name
                                                                                      :op1 ""Syria""))))
                                         :mod (m2 / more))))))
</amr>
- Event trigger: wrecking
- Event type: artifactexistence.damagedestroy.n/a
- Argument roles: artifact, damagerdestroyer, instrument, place"""
]

if __name__ == "__main__":
    main()




# """
# Attention Analysis: AMR vs. Text Token Attribution
# ====================================================
# Analyzes how much attention a fine-tuned LLaMA 8B model pays to
# AMR spans vs. plain text spans across all layers and heads.

# Changes vs. original:
#   1. Chat template applied — raw user text is wrapped with
#      tokenizer.apply_chat_template() before any tokenization so the
#      model sees the exact format it was fine-tuned on.
#   2. add_special_tokens=False — prevents a duplicate BOS token that
#      the template already inserts.
#   3. Chat template tokens classified as "special" — structural tokens
#      like <|start_header_id|>, <|eot_id|>, "assistant", etc. are no
#      longer counted as "text", fixing the inflated text fraction.
#   4. BOS / attention-sink masking — column 0 is zeroed out and rows
#      are renormalized before every attention computation.
#   5. Per-token normalized ratio — amr_per_token / text_per_token
#      controls for AMR linearizations being verbose.
#   6. Generation-time attention — model.generate() captures, for every
#      generated token, the top-k input tokens attended to, decoded and
#      classified as AMR / text / special.

# Usage:
#     python attention_analysis_amr.py \
#         --input_file inputs.jsonl \
#         --output_file results.json \
#         --job_id JOB --time TIME
# """

# import re
# import json
# import argparse
# from pathlib import Path
# from dataclasses import dataclass, field, asdict
# from typing import Optional

# import torch
# import numpy as np
# from transformers import AutoTokenizer, AutoModelForCausalLM
# from src.utils.ckpt import _save_checkpoint, _reload_best_model, _reload_best_model_search
# from src.model import load_model, llama_model_path
# import traceback

# # ---------------------------------------------------------------------------
# # Data structures
# # ---------------------------------------------------------------------------

# @dataclass
# class SpanAttentionStats:
#     label: str
#     token_indices: list
#     token_count: int
#     total_attention_received: float
#     mean_attention_per_token: float
#     attention_fraction: float


# @dataclass
# class GeneratedTokenAttention:
#     generated_token_id: int
#     generated_token_str: str
#     top10_positions: list
#     top10_tokens: list
#     top10_weights: list
#     top10_labels: list
#     top10_amr_mass: float
#     top10_text_mass: float
#     top10_special_mass: float


# @dataclass
# class SampleResult:
#     input_text: str
#     token_count: int
#     spans: list
#     amr_fraction: float
#     text_fraction: float
#     other_fraction: float
#     per_layer_amr_fraction: list
#     per_layer_text_fraction: list
#     amr_per_token: float
#     text_per_token: float
#     amr_text_per_token_ratio: float
#     generated_tokens: list = field(default_factory=list)
#     gen_aggregate_amr_top10_mass: float = 0.0
#     gen_aggregate_text_top10_mass: float = 0.0


# # ---------------------------------------------------------------------------
# # Constants
# # ---------------------------------------------------------------------------

# AMR_OPEN_TAG  = "<amr>"
# AMR_CLOSE_TAG = "</amr>"

# # ---------------------------------------------------------------------------
# # Chat template
# # ---------------------------------------------------------------------------

# SYSTEM_PROMPT = """You are an expert in event argument extraction task for RAMS dataset.
# Your task is to find argument for specific events.
# You will be provided with a passage and the Abstract Meaning Representation (AMR) for each
# of its sentences in the following format: After every sentence there will be a sequences
# of token which represents that sentence's AMR.
# You must use the semantic hints from AMRs to guide your understanding and solve the task."""

# # Token IDs for LLaMA-3 special tokens (same values used in inference())
# _BOS_ID = 128000   # <|begin_of_text|>
# _SH_ID  = 128006   # <|start_header_id|>
# _EH_ID  = 128007   # <|end_header_id|>
# _EOT_ID = 128009   # <|eot_id|>


# # apply_chat_template removed — token classification is done directly
# # from token IDs via classify_token_ids(), not from a string.


# def build_input_embeds(tokenizer, word_embedding, user_content: str, device="cuda"):
#     """
#     Replicate inference() embedding construction exactly — no newlines,
#     matching the manual cat() in the original inference() method:

#         BOS | SH system EH | SYSTEM_PROMPT | EOT |
#         SH user EH | user_content | EOT |
#         SH assistant EH

#     Returns:
#         inputs_embeds : (1, seq_len, hidden)  — ready for model()
#         attention_mask: (1, seq_len)
#         input_len     : int  — number of tokens (= seq_len)
#     """
#     def embed_ids(ids):
#         return word_embedding(torch.tensor(ids, device=device))

#     def tok(text):
#         return tokenizer(text, add_special_tokens=False).input_ids

#     # Exactly mirrors inference():
#     #   bos | SH system_emb EH | prompt_emb | EOT
#     #   SH user_emb EH | user_emb | EOT
#     #   SH assistant_emb EH
#     inputs_embeds = torch.cat([
#         embed_ids([_BOS_ID]),
#         embed_ids([_SH_ID]), embed_ids(tok("system")),    embed_ids([_EH_ID]),
#         embed_ids(tok(SYSTEM_PROMPT)),
#         embed_ids([_EOT_ID]),
#         embed_ids([_SH_ID]), embed_ids(tok("user")),      embed_ids([_EH_ID]),
#         embed_ids(tok(user_content)),
#         embed_ids([_EOT_ID]),
#         embed_ids([_SH_ID]), embed_ids(tok("assistant")), embed_ids([_EH_ID]),
#     ], dim=0)   # (seq_len, hidden)

#     seq_len = inputs_embeds.shape[0]
#     inputs_embeds = inputs_embeds.unsqueeze(0)
#     attention_mask = torch.ones(1, seq_len, device=device, dtype=torch.long)

#     return inputs_embeds, attention_mask, seq_len


# # ---------------------------------------------------------------------------
# # Token classification — directly from token IDs (no string required)
# # ---------------------------------------------------------------------------

# def _get_token_id_sequence(tokenizer, user_content: str) -> list:
#     """
#     Return the flat list of token IDs that build_input_embeds() assembles.
#     Mirrors inference() exactly — no newline tokens between headers and content.
#     """
#     def tok(text):
#         return tokenizer(text, add_special_tokens=False).input_ids

#     return (
#         [_BOS_ID]
#         + [_SH_ID] + tok("system")    + [_EH_ID] + tok(SYSTEM_PROMPT) + [_EOT_ID]
#         + [_SH_ID] + tok("user")      + [_EH_ID] + tok(user_content)  + [_EOT_ID]
#         + [_SH_ID] + tok("assistant") + [_EH_ID]
#     )


# def classify_token_ids(tokenizer, user_content: str) -> tuple:
#     """
#     Classify every token in the input sequence as "amr", "text", or "special"
#     by working directly from token IDs — no string formatting needed.

#     Strategy:
#       1. Build the full token ID list (same order as build_input_embeds).
#       2. Identify the contiguous slice that corresponds to user_content.
#       3. Within that slice, detect <amr>...</amr> spans by re-tokenizing
#          just the user_content and using char-offset mapping.
#       4. Everything outside user_content is "special".

#     Returns:
#         label_map       : dict  label -> list of token indices
#         token_ids       : list  of all token IDs (length = seq_len)
#         user_start      : int   first index of user_content tokens
#         user_end        : int   one-past-last index of user_content tokens
#     """
#     def tok(text):
#         return tokenizer(text, add_special_tokens=False).input_ids

#     system_ids        = tok("system")
#     user_role_ids     = tok("user")
#     asst_ids          = tok("assistant")
#     system_prompt_ids = tok(SYSTEM_PROMPT)
#     user_content_ids  = tok(user_content)

#     # Build full sequence and record where user_content starts/ends
#     # No newline tokens — matches inference() exactly
#     prefix = (
#         [_BOS_ID]
#         + [_SH_ID] + system_ids + [_EH_ID] + system_prompt_ids + [_EOT_ID]
#         + [_SH_ID] + user_role_ids + [_EH_ID]
#     )
#     user_start = len(prefix)
#     user_end   = user_start + len(user_content_ids)

#     suffix = (
#         [_EOT_ID]
#         + [_SH_ID] + asst_ids + [_EH_ID]
#     )

#     token_ids = prefix + user_content_ids + suffix
#     seq_len   = len(token_ids)

#     # ── classify user_content tokens as amr / text ──────────────────────────
#     # Re-tokenize user_content with offset mapping to find <amr> char spans
#     enc = tokenizer(
#         user_content,
#         return_tensors="pt",
#         return_offsets_mapping=True,
#         add_special_tokens=False,
#     )
#     offsets      = enc["offset_mapping"][0].tolist()
#     token_strs   = tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())

#     # Find <amr>...</amr> character spans inside user_content
#     amr_spans = []
#     for m in re.finditer(
#         re.escape(AMR_OPEN_TAG) + r".*?" + re.escape(AMR_CLOSE_TAG),
#         user_content, re.DOTALL
#     ):
#         amr_spans.append((m.start(), m.end()))

#     def char_in_amr(cs, ce):
#         if cs == ce:
#             return False
#         for a, b in amr_spans:
#             if cs >= a and ce <= b:
#                 return True
#         return False

#     labels = {"amr": [], "text": [], "special": []}

#     # Everything outside user_content slice is special
#     for idx in range(seq_len):
#         if idx < user_start or idx >= user_end:
#             labels["special"].append(idx)

#     # Classify tokens inside user_content
#     for local_idx, ((cs, ce), tok_str) in enumerate(zip(offsets, token_strs)):
#         global_idx = user_start + local_idx
#         if char_in_amr(cs, ce):
#             labels["amr"].append(global_idx)
#         else:
#             labels["text"].append(global_idx)

#     return labels, token_ids, user_start, user_end


# def build_token_label_array(label_map: dict, seq_len: int) -> list:
#     arr = ["special"] * seq_len
#     for label, indices in label_map.items():
#         for i in indices:
#             arr[i] = label
#     return arr


# # ---------------------------------------------------------------------------
# # BOS / attention-sink masking
# # ---------------------------------------------------------------------------

# def mask_bos_sink(attn: torch.Tensor, bos_index: int = 0) -> torch.Tensor:
#     """
#     Zero out the BOS column and renormalize rows to sum to 1.
#     attn shape: (layers, heads, seq, seq)
#     """
#     attn_masked = attn.clone()
#     attn_masked[:, :, :, bos_index] = 0.0
#     row_sums = attn_masked.sum(dim=-1, keepdim=True).clamp(min=1e-12)
#     return attn_masked / row_sums


# # ---------------------------------------------------------------------------
# # Attention extraction — forward pass
# # ---------------------------------------------------------------------------

# @torch.no_grad()
# def get_attention_weights(model, tokenizer, word_embedding, user_content: str,
#                           device="cuda", mask_bos=True):
#     """
#     Forward pass using inputs_embeds (matching inference() exactly).
#     Returns (layers, heads, seq, seq) attention tensor and seq_len.
#     """
#     inputs_embeds, attention_mask, seq_len = build_input_embeds(
#         tokenizer, word_embedding, user_content, device=device
#     )
#     outputs = model(
#         inputs_embeds=inputs_embeds,
#         attention_mask=attention_mask,
#         output_attentions=True,
#         return_dict=True,
#     )
#     attn = torch.stack([a.squeeze(0).cpu().float() for a in outputs.attentions])
#     if mask_bos:
#         attn = mask_bos_sink(attn)
#     return attn, seq_len


# # ---------------------------------------------------------------------------
# # Attention extraction — generation
# # ---------------------------------------------------------------------------

# @torch.no_grad()
# def get_generation_attentions(model, tokenizer, word_embedding, user_content: str,
#                               max_new_tokens=50, device="cuda", mask_bos=True):
#     """
#     Run model.generate() using inputs_embeds (matching inference() exactly).
#     Returns generated_ids, per_step_attn list, input_len.
#     """
#     inputs_embeds, attention_mask, input_len = build_input_embeds(
#         tokenizer, word_embedding, user_content, device=device
#     )

#     outputs = model.generate(
#         inputs_embeds=inputs_embeds,
#         attention_mask=attention_mask,
#         max_new_tokens=max_new_tokens,
#         output_attentions=True,
#         return_dict_in_generate=True,
#         do_sample=False,
#         eos_token_id=_EOT_ID,
#         use_cache=True,
#     )

#     generated_ids = outputs.sequences[0].tolist()   # no input_ids prefix when using embeds
#     per_step_attn = []

#     for step_attentions in outputs.attentions:
#         layer_tensors = []
#         for layer_attn in step_attentions:
#             # (1, heads, 1, total_len) -> (heads, total_len)
#             layer_tensors.append(layer_attn.squeeze(0).squeeze(1).cpu().float())
#         stacked = torch.stack(layer_tensors)        # (layers, heads, total_len)
#         stacked = stacked[:, :, :input_len]         # restrict to input tokens only

#         if mask_bos:
#             stacked[:, :, 0] = 0.0
#             row_sums = stacked.sum(dim=-1, keepdim=True).clamp(min=1e-12)
#             stacked = stacked / row_sums

#         per_step_attn.append(stacked)

#     return generated_ids, per_step_attn, input_len


# # ---------------------------------------------------------------------------
# # Core analysis — encoder attention
# # ---------------------------------------------------------------------------

# def compute_received_attention(attn, token_indices, layer_agg="mean", head_agg="mean"):
#     col_sum = attn[:, :, :, token_indices].sum(dim=-1).sum(dim=-1)  # (layers, heads)

#     if head_agg == "mean":
#         per_layer = col_sum.mean(dim=-1)
#     elif head_agg == "max":
#         per_layer = col_sum.max(dim=-1).values
#     else:
#         raise ValueError(f"head_agg must be mean|max, got {head_agg}")

#     per_layer_list = per_layer.tolist()

#     if layer_agg == "mean":
#         scalar = per_layer.mean().item()
#     elif layer_agg == "last":
#         scalar = per_layer[-1].item()
#     elif layer_agg == "all":
#         scalar = per_layer.sum().item()
#     else:
#         raise ValueError(f"layer_agg must be mean|last|all, got {layer_agg}")

#     return scalar, per_layer_list


# def analyze_sample(model, tokenizer, word_embedding, raw_text: str, device="cuda",
#                    layer_agg="mean", head_agg="mean", mask_bos=True) -> SampleResult:
#     """Full pipeline for one input string."""

#     # 1. Classify tokens directly from token IDs (no string formatting needed)
#     label_map, token_ids, user_start, user_end = classify_token_ids(tokenizer, raw_text)
#     seq_len = len(token_ids)

#     # 2. Get attention via inputs_embeds (matching inference() exactly)
#     attn, seq_len = get_attention_weights(model, tokenizer, word_embedding, raw_text,
#                                           device=device, mask_bos=mask_bos)
#     num_layers = attn.shape[0]

#     # 4. Total mass excluding BOS (index 0)
#     non_bos = list(range(1, seq_len))
#     total_attn_mass, _ = compute_received_attention(attn, non_bos, layer_agg, head_agg)

#     # 5. Per-span stats
#     span_results = []
#     per_layer_fracs = {}

#     for label, indices in label_map.items():
#         indices_no_bos = [i for i in indices if i != 0]
#         if not indices_no_bos:
#             continue
#         scalar, per_layer = compute_received_attention(
#             attn, indices_no_bos, layer_agg, head_agg
#         )
#         fraction = scalar / total_attn_mass if total_attn_mass > 0 else 0.0
#         per_layer_fracs[label] = [
#             v / (total_attn_mass / num_layers + 1e-12) for v in per_layer
#         ]
#         span_results.append(SpanAttentionStats(
#             label=label,
#             token_indices=indices_no_bos,
#             token_count=len(indices_no_bos),
#             total_attention_received=scalar,
#             mean_attention_per_token=scalar / len(indices_no_bos),
#             attention_fraction=fraction,
#         ))

#     # 6. Per-token ratio
#     amr_span  = next((s for s in span_results if s.label == "amr"),  None)
#     text_span = next((s for s in span_results if s.label == "text"), None)
#     amr_per_token  = amr_span.mean_attention_per_token  if amr_span  else 0.0
#     text_per_token = text_span.mean_attention_per_token if text_span else 0.0
#     ratio = amr_per_token / (text_per_token + 1e-12)

#     def frac(lbl):
#         for s in span_results:
#             if s.label == lbl:
#                 return s.attention_fraction
#         return 0.0

#     # Diagnostics
#     bos_col_mean = attn[:, :, :, 0].mean().item()
#     special_count = len(label_map.get("special", []))
#     amr_count     = len(label_map.get("amr",     []))
#     text_count    = len(label_map.get("text",    []))
#     print(f"  [BOS col mean after masking]: {bos_col_mean:.6f}  (target: 0.0)")
#     print(f"  Token breakdown — special: {special_count}  amr: {amr_count}  text: {text_count}  (user tokens: {user_start}..{user_end})")
#     print(f"  AMR per-token: {amr_per_token:.5f}  Text per-token: {text_per_token:.5f}  Ratio: {ratio:.3f}")

#     return SampleResult(
#         input_text=raw_text[:200] + "...",
#         token_count=seq_len,
#         spans=span_results,
#         amr_fraction=frac("amr"),
#         text_fraction=frac("text"),
#         other_fraction=frac("special"),
#         per_layer_amr_fraction=per_layer_fracs.get("amr", []),
#         per_layer_text_fraction=per_layer_fracs.get("text", []),
#         amr_per_token=amr_per_token,
#         text_per_token=text_per_token,
#         amr_text_per_token_ratio=ratio,
#     )


# # ---------------------------------------------------------------------------
# # Generation-time attention analysis
# # ---------------------------------------------------------------------------

# def analyze_generation(model, tokenizer, word_embedding, raw_text: str, max_new_tokens=50,
#                        device="cuda", top_k=10, mask_bos=True):
#     """
#     Run generation and report, for each generated token, which input
#     tokens it attended to most (top-k, decoded, labeled AMR/text/special).
#     """
#     # Classify tokens directly from token IDs
#     label_map, token_ids, user_start, user_end = classify_token_ids(tokenizer, raw_text)
#     input_tokens    = tokenizer.convert_ids_to_tokens(token_ids)
#     token_label_arr = build_token_label_array(label_map, len(token_ids))

#     generated_ids, per_step_attn, input_len = get_generation_attentions(
#         model, tokenizer, word_embedding, raw_text,
#         max_new_tokens=max_new_tokens, device=device, mask_bos=mask_bos,
#     )

#     # Print full generated text for sanity check
#     gen_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
#     print(f"\n  Generated text: \"{gen_text}\"")

#     gen_token_attns = []

#     for step_idx, (gen_id, step_attn) in enumerate(zip(generated_ids, per_step_attn)):
#         # step_attn: (layers, heads, input_len)
#         # Flatten all leading dims then average -> (input_len,)
#         flat      = step_attn.reshape(-1, step_attn.shape[-1])
#         mean_attn = flat.mean(dim=0)

#         assert mean_attn.dim() == 1, \
#             f"Expected 1-D mean_attn, got shape {mean_attn.shape}"

#         k = min(top_k, mean_attn.shape[0])
#         topk_vals, topk_idxs = torch.topk(mean_attn, k)
#         topk_idxs = topk_idxs.view(-1).tolist()
#         topk_vals = topk_vals.view(-1).tolist()

#         top_tokens = [input_tokens[i] for i in topk_idxs]
#         top_labels = [token_label_arr[i] for i in topk_idxs]

#         total_top = sum(topk_vals) + 1e-12
#         norm_w    = [v / total_top for v in topk_vals]

#         amr_mass     = sum(w for w, l in zip(norm_w, top_labels) if l == "amr")
#         text_mass    = sum(w for w, l in zip(norm_w, top_labels) if l == "text")
#         special_mass = sum(w for w, l in zip(norm_w, top_labels) if l == "special")

#         gen_tok_str = tokenizer.convert_ids_to_tokens([gen_id])[0]

#         gen_token_attns.append(GeneratedTokenAttention(
#             generated_token_id=gen_id,
#             generated_token_str=gen_tok_str,
#             top10_positions=topk_idxs,
#             top10_tokens=top_tokens,
#             top10_weights=[round(v, 6) for v in topk_vals],
#             top10_labels=top_labels,
#             top10_amr_mass=round(amr_mass, 4),
#             top10_text_mass=round(text_mass, 4),
#             top10_special_mass=round(special_mass, 4),
#         ))

#         print(f"\n  Generated [{step_idx+1}]: '{gen_tok_str}'  (id={gen_id})")
#         print(f"    AMR mass: {amr_mass:.3f}  Text mass: {text_mass:.3f}  Special: {special_mass:.3f}")
#         print(f"    {'Pos':>5}  {'Token':<22}  {'Label':<10}  {'Weight':>8}")
#         for pos, tok, lbl, wt in zip(topk_idxs, top_tokens, top_labels, topk_vals):
#             print(f"    {pos:>5}  {tok:<22}  {lbl:<10}  {wt:>8.5f}")

#     agg_amr  = float(np.mean([g.top10_amr_mass  for g in gen_token_attns])) if gen_token_attns else 0.0
#     agg_text = float(np.mean([g.top10_text_mass for g in gen_token_attns])) if gen_token_attns else 0.0

#     print(f"\n  Generation aggregate —")
#     print(f"  Mean AMR  mass in top-{top_k}: {agg_amr:.4f}")
#     print(f"  Mean Text mass in top-{top_k}: {agg_text:.4f}")

#     return gen_token_attns, agg_amr, agg_text


# # ---------------------------------------------------------------------------
# # Batch analysis
# # ---------------------------------------------------------------------------

# def analyze_batch(model, tokenizer, word_embedding, texts: list, device="cuda",
#                   layer_agg="mean", head_agg="mean", mask_bos=True,
#                   max_new_tokens=50, run_generation=True, verbose=True) -> dict:

#     results = []
#     for i, text in enumerate(texts):
#         # token count on formatted text for display
#         _, token_ids_preview, _, _ = classify_token_ids(tokenizer, text)
#         n_tok = len(token_ids_preview)
#         if verbose:
#             print(f"\n{'─'*60}")
#             print(f"  Sample {i+1}/{len(texts)}  ({n_tok} tokens after chat template)")
#             print(f"{'─'*60}")
#         try:
#             r = analyze_sample(model, tokenizer, word_embedding, text, device,
#                                layer_agg, head_agg, mask_bos=mask_bos)

#             if run_generation:
#                 gen_attns, agg_amr, agg_text = analyze_generation(
#                     model, tokenizer, word_embedding, text,
#                     max_new_tokens=max_new_tokens, device=device, mask_bos=mask_bos,
#                 )
#                 r.generated_tokens = gen_attns
#                 r.gen_aggregate_amr_top10_mass  = agg_amr
#                 r.gen_aggregate_text_top10_mass = agg_text

#             results.append(r)
#         except Exception as e:
#             print(f"\nFAILED sample {i}: {e}\n")
#             traceback.print_exc()
#             raise

#     if not results:
#         raise ValueError("No results produced.")

#     amr_fracs  = [r.amr_fraction  for r in results]
#     text_fracs = [r.text_fraction for r in results]
#     amr_pt     = [r.amr_per_token  for r in results]
#     text_pt    = [r.text_per_token for r in results]
#     ratios     = [r.amr_text_per_token_ratio for r in results]
#     gen_amr    = [r.gen_aggregate_amr_top10_mass  for r in results if r.generated_tokens]
#     gen_text   = [r.gen_aggregate_text_top10_mass for r in results if r.generated_tokens]

#     summary = {
#         "num_samples": len(results),
#         "amr": {
#             "mean_attention_fraction":   float(np.mean(amr_fracs)),
#             "std_attention_fraction":    float(np.std(amr_fracs)),
#             "median_attention_fraction": float(np.median(amr_fracs)),
#         },
#         "text": {
#             "mean_attention_fraction":   float(np.mean(text_fracs)),
#             "std_attention_fraction":    float(np.std(text_fracs)),
#             "median_attention_fraction": float(np.median(text_fracs)),
#         },
#         "amr_vs_text_ratio": float(np.mean(amr_fracs)) / (float(np.mean(text_fracs)) + 1e-12),
#         "per_token_normalized": {
#             "amr_per_token_mean":  float(np.mean(amr_pt)),
#             "text_per_token_mean": float(np.mean(text_pt)),
#             "ratio_mean":          float(np.mean(ratios)),
#             "ratio_std":           float(np.std(ratios)),
#             "ratio_median":        float(np.median(ratios)),
#         },
#         "generation_top10": {
#             "mean_amr_mass":  float(np.mean(gen_amr))  if gen_amr  else None,
#             "mean_text_mass": float(np.mean(gen_text)) if gen_text else None,
#             "std_amr_mass":   float(np.std(gen_amr))   if gen_amr  else None,
#             "std_text_mass":  float(np.std(gen_text))  if gen_text else None,
#         },
#         "per_sample": [
#             {
#                 "token_count":    r.token_count,
#                 "amr_fraction":   r.amr_fraction,
#                 "text_fraction":  r.text_fraction,
#                 "amr_per_token":  r.amr_per_token,
#                 "text_per_token": r.text_per_token,
#                 "amr_text_per_token_ratio": r.amr_text_per_token_ratio,
#                 "spans": [asdict(s) for s in r.spans],
#                 "gen_aggregate_amr_top10_mass":  r.gen_aggregate_amr_top10_mass,
#                 "gen_aggregate_text_top10_mass": r.gen_aggregate_text_top10_mass,
#                 "generated_tokens": [asdict(g) for g in r.generated_tokens],
#             }
#             for r in results
#         ],
#         "per_layer_amr_mean":  _average_curves([r.per_layer_amr_fraction  for r in results if r.per_layer_amr_fraction]),
#         "per_layer_text_mean": _average_curves([r.per_layer_text_fraction for r in results if r.per_layer_text_fraction]),
#     }
#     return summary


# def _average_curves(curves):
#     if not curves:
#         return []
#     min_len = min(len(c) for c in curves)
#     arr = np.array([c[:min_len] for c in curves])
#     return arr.mean(axis=0).tolist()


# # ---------------------------------------------------------------------------
# # Model loading
# # ---------------------------------------------------------------------------

# def load_pretrain_model(args):
#     print("Creating model ...")
#     args.llm_model_path = llama_model_path[args.llm_model_name]
#     wrapper = load_model[args.model_name](args=args)
#     wrapper = _reload_best_model_search(wrapper, args.job_id, args.time, args)
#     print("Model loaded successfully.")
#     wrapper.to("cuda:0")
#     wrapper.eval()
#     # word_embedding must come from the wrapper (same object used in inference())
#     return wrapper.model, wrapper.tokenizer, wrapper.word_embedding


# def just_generate(model,tokenizer,message):
#     input = tokenizer(message, add_special_tokens=False,return_tensors="pt").to("cuda")
#     input_ids= input.input_ids
#     attention_mask= input.attention_mask

#     outputs = model.generate(     
#         input_ids=input_ids,
#         max_new_tokens=50,
#         attention_mask=attention_mask,
#         eos_token_id=128009,
#         do_sample=False,
#         use_cache=True
#     )
#     pred = tokenizer.batch_decode(outputs, skip_special_tokens = True)
#     print("-----------test model generation-----------------")
#     print(pred)

# # ---------------------------------------------------------------------------
# # CLI
# # ---------------------------------------------------------------------------

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--llm_model_name",      default="8b")
#     parser.add_argument("--model_name",          default="llm_amr_single")
#     parser.add_argument("--llm_model_path",      type=str, default=None)
#     parser.add_argument("--output_dir",          default="/scratch/hoanguyen/thesis/graphprompter_out/output")
#     parser.add_argument("--input_file",          default=None)
#     parser.add_argument("--single_text",         default=None)
#     parser.add_argument("--output_file",         default="/scratch/hoanguyen/thesis/graphprompter-working/attention_results.json")
#     parser.add_argument("--plot_dir",            default=".")
#     parser.add_argument("--layer_agg",           default="mean", choices=["mean", "last", "all"])
#     parser.add_argument("--head_agg",            default="mean", choices=["mean", "max"])
#     parser.add_argument("--device",              default="cuda" if torch.cuda.is_available() else "cpu")
#     parser.add_argument("--max_samples",         type=int, default=None)
#     parser.add_argument("--max_new_tokens",      type=int, default=50)
#     parser.add_argument("--top_k",               type=int, default=10)
#     parser.add_argument("--no_bos_masking",      action="store_true")
#     parser.add_argument("--no_generation",       action="store_true")
#     parser.add_argument("--lora",                type=int, default=7)
#     parser.add_argument("--llm_frozen",          default=None)
#     parser.add_argument("--phase2",              default=None)
#     parser.add_argument("--phase2_checkpoint",   default=None)
#     parser.add_argument("--job_id",              type=str, required=True)
#     parser.add_argument("--time",                type=str, required=True)
#     parser.add_argument("--disable_flash_atten", action="store_true")
#     args = parser.parse_args()

#     mask_bos = not args.no_bos_masking
#     model, tokenizer, word_embedding = load_pretrain_model(args)

#     # Sanity-check: print token IDs and count for a dummy input so you can
#     # verify the sequence length and structure matches fine-tuning.
#     print("\n=== TOKEN SEQUENCE PREVIEW ===")
#     _, preview_ids, p_start, p_end = classify_token_ids(tokenizer, "TEST USER CONTENT")
#     print(f"  Total tokens : {len(preview_ids)}")
#     print(f"  User content : positions {p_start}..{p_end}")
#     print(f"  First 10 ids : {preview_ids[:10]}")
#     print(f"  Last  10 ids : {preview_ids[-10:]}")
#     print("=== END PREVIEW ===\n")
#     Path(args.plot_dir).mkdir(parents=True, exist_ok=True)

#     # Single text mode
#     if args.single_text:
#         print("\nAnalyzing single input ...")
#         result = analyze_sample(model, tokenizer, word_embedding, args.single_text,
#                                 device=args.device, layer_agg=args.layer_agg,
#                                 head_agg=args.head_agg, mask_bos=mask_bos)
#         print(f"\n{'─'*55}")
#         print(f"  Token count : {result.token_count}")
#         for s in result.spans:
#             print(f"  {s.label:<8}  count={s.token_count:<5} "
#                   f"fraction={s.attention_fraction:.4f}  "
#                   f"per_token={s.mean_attention_per_token:.5f}")
#         print(f"  AMR/Text per-token ratio: {result.amr_text_per_token_ratio:.3f}")
#         print(f"{'─'*55}\n")
#         if not args.no_generation:
#             analyze_generation(model, tokenizer, word_embedding, args.single_text,
#                                max_new_tokens=args.max_new_tokens,
#                                device=args.device, top_k=args.top_k,
#                                mask_bos=mask_bos)
#         return

#     # Batch mode
#     if args.input_file:
#         with open(args.input_file) as f:
#             texts = [json.loads(line)["text"] for line in f if line.strip()]
#         if args.max_samples:
#             texts = texts[:args.max_samples]
#     else:
#         print("No input provided — running on built-in example.")
#         texts = [EXAMPLE_INPUT]

#     print(f"\nAnalyzing {len(texts)} sample(s) ...")
#     summary = analyze_batch(
#         model, tokenizer, word_embedding, texts,
#         device=args.device, layer_agg=args.layer_agg, head_agg=args.head_agg,
#         mask_bos=mask_bos, max_new_tokens=args.max_new_tokens,
#         run_generation=not args.no_generation,
#     )

#     out_path = Path(args.output_file)
#     out_path.write_text(json.dumps(summary, indent=2))
#     print(f"\nResults saved to {out_path}")

#     print(f"\n{'='*60}")
#     print("  ATTENTION ATTRIBUTION SUMMARY")
#     print(f"{'='*60}")
#     print(f"  Samples analyzed         : {summary['num_samples']}")
#     print(f"  AMR  attention fraction  : {summary['amr']['mean_attention_fraction']:.4f}"
#           f" +/- {summary['amr']['std_attention_fraction']:.4f}")
#     print(f"  Text attention fraction  : {summary['text']['mean_attention_fraction']:.4f}"
#           f" +/- {summary['text']['std_attention_fraction']:.4f}")
#     print(f"  AMR/Text frac ratio      : {summary['amr_vs_text_ratio']:.3f}")
#     pt = summary["per_token_normalized"]
#     print(f"\n  -- Per-token normalized (controls for AMR verbosity) --")
#     print(f"  AMR  per-token mean      : {pt['amr_per_token_mean']:.5f}")
#     print(f"  Text per-token mean      : {pt['text_per_token_mean']:.5f}")
#     print(f"  AMR/Text per-token ratio : {pt['ratio_mean']:.3f} +/- {pt['ratio_std']:.3f}")
#     print(f"  (>1.0 = model attends MORE to each AMR token than each text token)")
#     g = summary["generation_top10"]
#     if g["mean_amr_mass"] is not None:
#         print(f"\n  -- Generation top-10 attention mass --")
#         print(f"  Mean AMR  mass : {g['mean_amr_mass']:.4f} +/- {g['std_amr_mass']:.4f}")
#         print(f"  Mean Text mass : {g['mean_text_mass']:.4f} +/- {g['std_text_mass']:.4f}")
#     print(f"{'='*60}\n")
#     print("Done.")


#     just_generate(model,tokenizer,whole_mes)


# # ---------------------------------------------------------------------------
# # Built-in example  (raw user content — chat template applied at runtime)
# # ---------------------------------------------------------------------------

# EXAMPLE_INPUT = """Passage: Three specific points illustrate why Americans see Trump as the problem:<amr>(i / illustrate-01 3:ARG0 (p3 / point-04 2:quant 3 0:ARG1-of (s2 / specific-02 1)):ARG1 (t / thing 4:ARG0-of (c / cause-01 4:ARG1 (s / see-01 6:ARG0 (p / person 5:mod (c2 / country 5:name (n / name 5:op1 "America" 5))):ARG1 (p2 / person 7:name (n2 / name 7:op1 "Trump" 7)):ARG2 (p4 / problem 10)))))</amr>1) Trump has trouble working with people beyond his base.<amr>(h / have-trouble-04 4:li 1 0:ARG0 (p / person 2:name (n / name 2:op1 "Trump" 2)):ARG1 (w / work-01 5:ARG0 p:ARG3 (p2 / person 7:mod (b2 / beyond 8:op1 (b / base 10:poss p)))))</amr>In Saddam Hussein's Iraq that might work when opponents can be thrown in jail or exterminated.<amr>(p3 / possible-01 6:ARG1 (w / work-09 7:ARG1 (t / that 5):time (p4 / possible-01 10:ARG1 (o2 / or 15:op1 (t2 / throw-01 12:ARG1 (p2 / person 9:ARG0-of (o / oppose-01 9)):ARG2 (j / jail 14)):op2 (e / exterminate-01 16:ARG1 p2)))):location (c / country 4:name (n2 / name 4:op1 "Iraq" 4):poss (p / person 2:name (n / name 1:op1 "Saddam" 1:op2 "Hussein" 2))))</amr>
# - Event trigger: exterminated 
# - Event type: life.die.n/a 
# - Argument roles: victim, place
# """
# whole_mes = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>You are an expert in event argument extraction task for RAMS dataset.
# Your task is to find argument for specific events.
# You will be provided with a passage and the Abstract Meaning Representation (AMR) for each
# of its sentences in the following format: After every sentence there will be a sequences
# of token which represents that sentence's AMR.
# You must use the semantic hints from AMRs to guide your understanding and solve the task.<|eot_id|><|start_header_id|>user<|end_header_id|>Passage: Three specific points illustrate why Americans see Trump as the problem:<amr>(i / illustrate-01 3:ARG0 (p3 / point-04 2:quant 3 0:ARG1-of (s2 / specific-02 1)):ARG1 (t / thing 4:ARG0-of (c / cause-01 4:ARG1 (s / see-01 6:ARG0 (p / person 5:mod (c2 / country 5:name (n / name 5:op1 "America" 5))):ARG1 (p2 / person 7:name (n2 / name 7:op1 "Trump" 7)):ARG2 (p4 / problem 10)))))</amr>1) Trump has trouble working with people beyond his base.<amr>(h / have-trouble-04 4:li 1 0:ARG0 (p / person 2:name (n / name 2:op1 "Trump" 2)):ARG1 (w / work-01 5:ARG0 p:ARG3 (p2 / person 7:mod (b2 / beyond 8:op1 (b / base 10:poss p)))))</amr>In Saddam Hussein's Iraq that might work when opponents can be thrown in jail or exterminated.<amr>(p3 / possible-01 6:ARG1 (w / work-09 7:ARG1 (t / that 5):time (p4 / possible-01 10:ARG1 (o2 / or 15:op1 (t2 / throw-01 12:ARG1 (p2 / person 9:ARG0-of (o / oppose-01 9)):ARG2 (j / jail 14)):op2 (e / exterminate-01 16:ARG1 p2)))):location (c / country 4:name (n2 / name 4:op1 "Iraq" 4):poss (p / person 2:name (n / name 1:op1 "Saddam" 1:op2 "Hussein" 2))))</amr>
# - Event trigger: exterminated 
# - Event type: life.die.n/a 
# - Argument roles: victim, place
# <|eot_id|><|start_header_id|>assistant<|end_header_id|>"""



# if __name__ == "__main__":
#     main()