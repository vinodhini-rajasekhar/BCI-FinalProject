"""Contextual language-model embedding for every word epoch in the cache (GPT-2, offline).

Each recording's words are taken in onset order (the order they were heard) and run through GPT-2.
A word's embedding is the hidden state, at layer --layer, of its last sub-word token, computed with
the preceding words of the same recording as context (up to --context words). Middle layers of
causal LMs are the ones that best predict brain responses to speech, hence the default layer 8 of 12.

Writes <cache>/words_lm_<model>_L<layer>.npy, (n_word_trials, 768) float32, aligned with words_meta.pkl.

Usage:
    HF_HUB_OFFLINE=1 python deep_decoding/lm_embeddings.py [--model openai-community/gpt2 --layer 8]
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch

from common import DEFAULT_CACHE, log


@torch.no_grad()
def embed_recording(words, tok, model, layer, context, chunk, device):
    """words: list of str in order. Returns (len(words), hidden) array."""
    out = np.zeros((len(words), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(words), chunk):
        ctx0 = max(0, start - context)
        span = words[ctx0:start + chunk]
        enc = tok(span, is_split_into_words=True, return_tensors="pt", truncation=True,
                  max_length=model.config.n_positions)
        wid = enc.word_ids()
        # drop context from the left if truncation cut the targets (keeps the newest tokens)
        if wid[-1] is None or wid[-1] < len(span) - 1:
            raise RuntimeError("chunk too long for the model context; lower --context or --chunk")
        hs = model(**{k: v.to(device) for k, v in enc.items()}, output_hidden_states=True).hidden_states[layer][0]
        last_tok = {}
        for t, w in enumerate(wid):
            if w is not None:
                last_tok[w] = t
        for w in range(start - ctx0, len(span)):
            out[ctx0 + w] = hs[last_tok[w]].float().cpu().numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--model", default="openai-community/gpt2")
    ap.add_argument("--layer", type=int, default=8)
    ap.add_argument("--context", type=int, default=300, help="preceding words given as context")
    ap.add_argument("--chunk", type=int, default=100, help="words embedded per forward pass")
    args = ap.parse_args()

    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, add_prefix_space=True)
    model = AutoModel.from_pretrained(args.model).to(device).eval()

    meta = pd.read_pickle(os.path.join(args.cache, "words_meta.pkl"))
    emb = np.zeros((len(meta), model.config.hidden_size), dtype=np.float32)
    rec = meta["subject"] + "_" + meta["session"].astype(str) + "_" + meta["task"].astype(str)

    memo = {}  # the same story heard by different subjects gives the same word sequence
    for r in pd.unique(rec):
        idx = np.where(rec == r)[0]
        idx = idx[np.argsort(meta["onset"].to_numpy()[idx], kind="stable")]
        words = [str(w) for w in meta["word"].to_numpy()[idx]]
        key = tuple(words)
        if key not in memo:
            memo[key] = embed_recording(words, tok, model, args.layer, args.context, args.chunk, device)
        emb[idx] = memo[key]
        log(f"{r}: {len(idx)} words ({len(memo)} unique sequences)")

    name = f"words_lm_{args.model.split('/')[-1]}_L{args.layer}"
    np.save(os.path.join(args.cache, f"{name}.npy"), emb)
    info_path = os.path.join(args.cache, "cache_info.json")
    info = json.load(open(info_path))
    info.setdefault("lm_embeddings", {})[name] = {
        "model": args.model, "layer": args.layer, "context_words": args.context,
        "token": "last sub-word token of each word", "text": "column `word`, in onset order per recording"}
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    log(f"saved {name}.npy {emb.shape}")


if __name__ == "__main__":
    main()
