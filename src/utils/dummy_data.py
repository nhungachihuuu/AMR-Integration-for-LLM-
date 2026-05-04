"""
dummy_dataset.py
----------------
Generates a fake dataset that matches exactly the format expected by
GraphTextCollator and MixtralWithGNN, so you can test the full pipeline
without loading real AMR data or the real Mixtral weights.
 
Usage
-----
# Quick collator test (no model needed):
    python -m src.data.dummy_dataset
 
# Full pipeline smoke test (loads a tiny LM instead of Mixtral):
    python -m src.data.dummy_dataset --full
 
What it generates per sample
-----------------------------
  prompt      : "Describe the graph:\n<some sentence>"
  completion  : "The graph has N nodes."
  node_feats  : list[list[float]]  shape [num_nodes, NODE_FEAT_DIM]
                num_nodes is random in [MIN_NODES, MAX_NODES]
  edge_index  : list[list[int]]    shape [2, num_edges]
                a random connected graph (random spanning tree + extra edges)
 
All values are reproducible given the same seed.
"""
 
import random
import argparse
import torch
from datasets import Dataset
from typing import List, Dict, Any
 
# ── Constants — must match your MixtralGNNConfig ─────────────────────────────
NODE_FEAT_DIM = 256   # node_feat_dim in config
MIN_NODES     = 5     # minimum nodes per AMR graph
MAX_NODES     = 20    # maximum nodes per AMR graph
EXTRA_EDGES   = 4     # random extra edges beyond the spanning tree
SEED          = 42
 
 
# ── Graph generators ──────────────────────────────────────────────────────────
 
def make_random_graph(num_nodes: int, extra_edges: int = EXTRA_EDGES):
    """
    Returns (node_feats, edge_index) as plain Python lists.
 
    Graph structure: random spanning tree (guarantees connectivity)
    + `extra_edges` random additional edges. This mimics AMR graphs
    which are directed acyclic graphs with a single root.
 
    node_feats : list[list[float]]  shape [num_nodes, NODE_FEAT_DIM]
    edge_index : list[list[int]]    shape [2, num_edges]  [[src...],[dst...]]
    """
    # Node features: uniform random in [-1, 1]
    node_feats = [
        [random.uniform(-1.0, 1.0) for _ in range(NODE_FEAT_DIM)]
        for _ in range(num_nodes)
    ]
 
    # Build a random spanning tree by connecting each new node to a random
    # existing node — this guarantees the graph is connected
    src_list, dst_list = [], []
    for node in range(1, num_nodes):
        parent = random.randint(0, node - 1)
        src_list.append(parent)
        dst_list.append(node)
        # AMR edges are directed but add reverse for message passing
        src_list.append(node)
        dst_list.append(parent)
 
    # Add random extra edges (avoid self-loops and duplicates)
    existing = set(zip(src_list, dst_list))
    attempts = 0
    added    = 0
    while added < extra_edges and attempts < extra_edges * 10:
        s = random.randint(0, num_nodes - 1)
        d = random.randint(0, num_nodes - 1)
        if s != d and (s, d) not in existing:
            src_list.append(s)
            dst_list.append(d)
            existing.add((s, d))
            added += 1
        attempts += 1
 
    edge_index = [src_list, dst_list]   # [[src,...], [dst,...]]
    return node_feats, edge_index
 
 
def make_dummy_sample(idx: int) -> Dict[str, Any]:
    """Produces one dataset sample with text + graph fields."""
    num_nodes  = random.randint(MIN_NODES, MAX_NODES)
    node_feats, edge_index = make_random_graph(num_nodes)
    num_edges  = len(edge_index[0])
 
    # Simple template text — replace with real RAMS/AMR prompts later
    sentences = [
        "The president signed the bill into law yesterday.",
        "Scientists discovered a new species in the Amazon.",
        "The company announced record profits for Q3.",
        "Protesters gathered outside the courthouse.",
        "A magnitude 6.2 earthquake struck the coastal region.",
    ]
    sentence   = sentences[idx % len(sentences)]
    task_infos = "Extract the events and their arguments."
 
    prompt     = f"You are an event extraction system.\n{sentence}\n{task_infos}\nAnswer:"
    completion = f" Event: [type=sample, arg0=entity_{idx % 3}, arg1=entity_{(idx+1) % 3}]"
 
    return {
        "prompt":     prompt,
        "completion": completion,
        "node_feats": node_feats,    # list[list[float]]
        "edge_index": edge_index,    # list[list[int]]
        # raw fields (mimic what your real dataset would have before formatting)
        "_sentence":  [sentence],
        "_task_infos": task_infos,
        "_assistant": completion.strip(),
    }
 
 
def make_dummy_dataset(size: int, seed: int = SEED) -> Dataset:
    """Returns a HuggingFace Dataset with `size` dummy samples."""
    random.seed(seed)
    records = [make_dummy_sample(i) for i in range(size)]
    return Dataset.from_list(records)