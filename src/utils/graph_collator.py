"""
GraphTextCollator
-----------------
Collates batches that contain both:
  - standard text fields  (input_ids, attention_mask, labels)
  - graph fields          (node_feats, edge_index, graph_batch)

Usage with SFTTrainer:
    trainer = SFTTrainer(
        ...
        data_collator=GraphTextCollator(tokenizer, max_length=2048),
    )

Expected dataset columns (after formatting_prompts_func):
    "prompt"      : str   — the input text (no loss)
    "completion"  : str   — the target text (loss here only)
    "node_feats"  : list[list[float]]  — node feature matrix (variable size per sample)
    "edge_index"  : list[list[int]]    — [[src,...],[dst,...]] edge index
"""

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class GraphTextCollator:
    tokenizer:  PreTrainedTokenizerBase
    max_length: int = 2048

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # ── 1. Tokenize prompt + completion separately ────────────────────
        # Prompt: no loss  →  labels = -100
        # Completion: loss →  labels = token ids
        all_input_ids   = []
        all_attn_masks  = []
        all_labels      = []

        for f in features:
            prompt_ids = self.tokenizer(
                f["prompt"],
                add_special_tokens=True,
                truncation=True,
                max_length=self.max_length,
            )["input_ids"]

            completion_ids = self.tokenizer(
                f["completion"],
                add_special_tokens=False,    # BOS already added by prompt
                truncation=True,
                max_length=self.max_length - len(prompt_ids),
            )["input_ids"]

            # Append EOS to completion
            if completion_ids[-1] != self.tokenizer.eos_token_id:
                completion_ids.append(self.tokenizer.eos_token_id)

            input_ids = prompt_ids + completion_ids
            labels    = [-100] * len(prompt_ids) + completion_ids

            all_input_ids.append(torch.tensor(input_ids,  dtype=torch.long))
            all_attn_masks.append(torch.ones(len(input_ids), dtype=torch.long))
            all_labels.append(torch.tensor(labels, dtype=torch.long))

        # ── 2. Pad text tensors (right-pad with pad_token_id / -100) ─────
        input_ids_padded = pad_sequence(
            all_input_ids, batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        attn_mask_padded = pad_sequence(
            all_attn_masks, batch_first=True, padding_value=0
        )
        labels_padded = pad_sequence(
            all_labels, batch_first=True, padding_value=-100
        )

        batch: Dict[str, Any] = {
            "input_ids":      input_ids_padded,
            "attention_mask": attn_mask_padded,
            "labels":         labels_padded,
        }

        # ── 3. Collate graph data (if present) ────────────────────────────
        # node_feats and edge_index come from the dataset as plain Python lists.
        # We concatenate all graphs into one big tensor and build a PyG-style
        # batch vector so the GNN can scatter-pool per graph.

        if "node_feats" in features[0] and features[0]["node_feats"] is not None:
            node_feat_list  = []
            edge_index_list = []
            batch_vector    = []
            node_offset     = 0   # running node count for edge re-indexing

            for graph_idx, f in enumerate(features):
                nf = torch.tensor(f["node_feats"], dtype=torch.float)
                # nf: [num_nodes_i, node_feat_dim]
                num_nodes = nf.size(0)
                node_feat_list.append(nf)

                # Re-index edge_index by adding node_offset
                ei = torch.tensor(f["edge_index"], dtype=torch.long)  # [2, num_edges_i]
                edge_index_list.append(ei + node_offset)

                # Build batch vector: graph_idx repeated num_nodes times
                batch_vector.append(
                    torch.full((num_nodes,), graph_idx, dtype=torch.long)
                )

                node_offset += num_nodes

            batch["node_feats"]  = torch.cat(node_feat_list,  dim=0)   # [total_nodes, F]
            batch["edge_index"]  = torch.cat(edge_index_list, dim=1)   # [2, total_edges]
            batch["graph_batch"] = torch.cat(batch_vector,    dim=0)   # [total_nodes]

        return batch