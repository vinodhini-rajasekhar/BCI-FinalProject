"""Train one deep decoder on data pooled across subjects, for one story fold, and score each subject.

Evaluation is matched to the linear baselines (decoding/decode_subjects.py):
  * fold k tests story (task) 3 - k, for every subject; the model never sees that story;
  * phoneme / voicing: balanced accuracy, per subject, on that subject's held-out-story trials;
  * semantic: balanced top-10 accuracy over the subject's 250-word vocabulary (the baseline's own
    vocab.csv when available), cosine ranking, hit rate averaged per word then across words.
The only difference is the training data: one model for all subjects (with a per-subject input
layer) instead of one model per subject.

Validation / early stopping: 10% of the training sentences (`task`, `sequence_id`), same sentences
held out for every subject, so no sentence is in both training and validation.

Losses: class-weighted cross-entropy (phoneme, voicing); CLIP-style contrastive loss to word2vec or
a contextual LM embedding (semantic).

Outputs, in <out>/<run>/fold_<k>/:
  scores.csv          one row per subject: score, n_trials, chance
  predictions.csv.gz  one row per test trial (same columns as the baseline prediction CSVs)
  history.csv         loss and validation score per epoch
  config.json         settings, sizes, timing
  model.pt            best weights (by validation score)

Usage:
  python deep_decoding/train.py --task phoneme --model eegnet --fold 0
  python deep_decoding/train.py --task semantic --model cnntransformer --embedding lm --fold 0
"""

import argparse
import json
import os
import queue
import threading
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score

from common import (DEFAULT_BASELINE, DEFAULT_CACHE, DEFAULT_OUT, FOLD_TEST_TASK, N_VOCAB, TOP_K,
                    check_baseline_folds, load_cache, log, sub_name)
from models import MODELS, ClipLoss

META_COLS = ["story", "session", "task", "onset", "recording_trial"]
MAX_CLASS_WEIGHT = 10.0   # cap on the (mean-1) class weight of any phoneme


# --------------------------------------------------------------------------- data

def prefetch(gen, n=4):
    """Run a batch generator in a background thread so data loading overlaps GPU compute."""
    q = queue.Queue(n)
    done = object()

    def work():
        for item in gen:
            q.put(item)
        q.put(done)

    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not done:
        yield item


def batches(X, subj, y, idx, batch_size, device, shuffle, rng=None, max_steps=None):
    if shuffle:
        idx = rng.permutation(idx)
    n_steps = int(np.ceil(len(idx) / batch_size))
    if max_steps:
        n_steps = min(n_steps, max_steps)
    for i in range(n_steps):
        b = np.sort(idx[i * batch_size:(i + 1) * batch_size])   # sorted reads are faster
        xb = torch.from_numpy(X[b]).to(device, non_blocking=True).float()
        sb = torch.from_numpy(subj[b]).to(device, non_blocking=True)
        yb = torch.from_numpy(y[b]).to(device, non_blocking=True) if y is not None else None
        yield b, xb, sb, yb


def split_rows(meta, fold, val_frac, seed, exclude):
    """Row indices for train / val / test. Test = held-out story (all subjects, incl. excluded)."""
    task = meta["task"].to_numpy()
    test_task = FOLD_TEST_TASK[fold]
    test = np.where(task == test_task)[0]
    pool = np.where((task != test_task) & ~meta["subject"].isin(exclude).to_numpy())[0]

    sent = meta["task"].astype(str).to_numpy() + "_" + meta["sequence_id"].astype(str).to_numpy()
    uniq = np.unique(sent[pool])
    rng = np.random.default_rng(seed)
    val_sent = rng.choice(uniq, size=max(1, int(round(val_frac * len(uniq)))), replace=False)
    is_val = np.isin(sent[pool], val_sent)
    return pool[~is_val], pool[is_val], test


# --------------------------------------------------------------------------- scoring

def topk_scores(pred, words, vocab, cand):
    """Baseline semantic scorer (decode_words): restrict to vocab words, rank the vocab by cosine,
    top-10 hit, average per word then across words. pred: (n, d); cand: (n_vocab, d) normalised."""
    keep = np.isin(words, vocab)
    pred, words = pred[keep], words[keep]
    pred = pred / np.linalg.norm(pred, axis=1, keepdims=True)
    sim = pred @ cand.T
    order = np.argsort(sim, axis=1)[:, ::-1]
    lookup = {w: i for i, w in enumerate(vocab)}
    true_idx = np.array([lookup[w] for w in words])
    top = order[:, :TOP_K]
    hit = (top == true_idx[:, None]).any(axis=1)
    score = np.mean([hit[words == w].mean() for w in np.unique(words)]) if len(words) else np.nan
    rank = np.argmax(order == true_idx[:, None], axis=1) + 1
    return score, keep, dict(hit=hit, rank=rank, top=top, cos_true=sim[np.arange(len(words)), true_idx])


def subject_vocab(baseline_dir, sub, words_sub):
    """The baseline's 250 words for this subject (vocab.csv), else recompute it the same way."""
    f = os.path.join(baseline_dir, sub, "vocab.csv")
    if os.path.exists(f):
        return pd.read_csv(f, keep_default_na=False)["word"].astype(str).to_numpy(), "baseline vocab.csv"
    u, c = np.unique(words_sub, return_counts=True)
    return u[np.argsort(c, kind="stable")[::-1][:N_VOCAB]], "recomputed"


def candidate_embeddings(vocab, words, emb, rows_pref, rows_all):
    """One unit vector per vocab word: mean of the unit target embeddings of its trials in rows_pref
    (training rows), falling back to rows_all. For word2vec this is exactly the word's vector."""
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    out = np.zeros((len(vocab), emb.shape[1]), dtype=np.float32)
    n_fallback = 0
    for rows in (rows_pref, rows_all):
        w = words[rows]
        df = pd.DataFrame({"w": w, "i": np.arange(len(w))})
        groups = df.groupby("w")["i"].apply(np.asarray).to_dict()
        for j, v in enumerate(vocab):
            if out[j].any() or v not in groups:
                continue
            out[j] = e[rows[groups[v]]].mean(0)
            n_fallback += rows is rows_all
    assert out.any(axis=1).all(), "a vocab word has no trials"
    return out / np.linalg.norm(out, axis=1, keepdims=True), n_fallback


@torch.no_grad()
def predict(model, X, subj, idx, batch_size, device, amp):
    model.eval()
    outs = []
    for _, xb, sb, _ in prefetch(batches(X, subj, None, idx, batch_size, device, shuffle=False)):
        with amp():
            outs.append(model(xb, sb).float().cpu())
    return torch.cat(outs).numpy() if outs else np.zeros((0, 1), np.float32)


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["phoneme", "voicing", "semantic"])
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--fold", type=int, required=True, choices=range(4))
    ap.add_argument("--embedding", default="w2v",
                    help="semantic target: w2v, lm (= words_lm_gpt2_L8.npy) or a words_*.npy name in the cache")
    ap.add_argument("--cache", default=DEFAULT_CACHE)
    ap.add_argument("--baseline", default=DEFAULT_BASELINE, help="baseline results (for vocab.csv)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--tag", default="", help="suffix for the run name")
    ap.add_argument("--subjects", nargs="*", default=None, help="use only these subjects (default all)")
    ap.add_argument("--exclude-subjects", nargs="*", default=[],
                    help="leave these subjects out of training; they are still tested (unseen-subject test)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps-per-epoch", type=int, default=None, help="cap steps per epoch")
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-3 eegnet, 3e-4 cnntransformer")
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-train-trials", type=int, default=None, help="subsample training (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    check_baseline_folds(args.baseline)

    # ---------------------------------------------------------------- data
    kind = "words" if args.task == "semantic" else "phonemes"
    X_mm, meta, cache_info = load_cache(args.cache, kind)
    keep = np.ones(len(meta), bool)
    if args.subjects:
        keep &= meta["subject"].isin([sub_name(s) for s in args.subjects]).to_numpy()
    if args.task == "semantic":
        keep &= meta["has_w2v"].to_numpy()   # same word trials as the ridge baseline
    rows = np.where(keep)[0]
    log(f"loading {len(rows)} {kind} trials into memory ...")
    X = np.array(X_mm[rows] if len(rows) < len(meta) else X_mm)   # copy into RAM (not a memmap view)
    meta = meta.iloc[rows].reset_index(drop=True)
    log(f"X {X.shape} {X.dtype}, {X.nbytes / 1e9:.1f} GB")

    subjects = sorted(meta["subject"].unique())
    exclude = [sub_name(s) for s in args.exclude_subjects]
    train_subjects = [s for s in subjects if s not in exclude]
    subj_map = {s: i for i, s in enumerate(train_subjects)}
    subj = meta["subject"].map(lambda s: subj_map.get(s, -1)).to_numpy().astype(np.int64)

    train_idx, val_idx, test_idx = split_rows(meta, args.fold, args.val_frac, args.seed, exclude)
    if args.max_train_trials and len(train_idx) > args.max_train_trials:
        train_idx = np.sort(rng.choice(train_idx, args.max_train_trials, replace=False))
    log(f"fold {args.fold} (test story task={FOLD_TEST_TASK[args.fold]}): "
        f"train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)}")

    if args.task == "semantic":
        emb_name = {"w2v": "words_w2v", "lm": "words_lm_gpt2_L8"}.get(args.embedding, args.embedding)
        emb = np.load(os.path.join(args.cache, f"{emb_name}.npy"), mmap_mode="r")[rows].astype(np.float32)
        if emb_name != "words_w2v":
            # LM hidden states are dominated by a few outlier dimensions (GPT-2 layer 8: random word
            # pairs have cosine ~0.5); z-score each dimension with training-row statistics.
            mu, sd = emb[train_idx].mean(0), emb[train_idx].std(0) + 1e-6
            emb = (emb - mu) / sd
        y = emb
        words = meta["word_lower"].astype(str).to_numpy()
        n_out = emb.shape[1]
        classes = None
        # pooled vocab for validation: 250 most frequent training words
        u, c = np.unique(words[train_idx], return_counts=True)
        val_vocab = u[np.argsort(c, kind="stable")[::-1][:N_VOCAB]]
        val_cand, _ = candidate_embeddings(val_vocab, words, emb, train_idx, train_idx)
    else:
        col = "phoneme" if args.task == "phoneme" else "voiced"
        labels = meta[col].to_numpy()
        classes = np.unique(labels)
        y = np.searchsorted(classes, labels).astype(np.int64)
        n_out = len(classes)
        counts = np.bincount(y[train_idx], minlength=n_out).astype(np.float64)
        # Phoneme (39 classes): inverse square-root frequency, mean 1, capped at MAX_CLASS_WEIGHT. Plain
        # inverse frequency gave /zh/ (343 of 720k training phonemes) a weight of ~54, and the model
        # collapsed onto predicting it. Voicing (2 classes): plain inverse frequency (~0.66 / 2.1), which
        # is safe and fully balances voiced vs. unvoiced.
        power = 1.0 if n_out == 2 else 0.5
        w = 1.0 / np.maximum(counts, 1) ** power
        w = np.minimum(w / w.mean(), MAX_CLASS_WEIGHT)
        class_w = torch.tensor(w / w.mean(), dtype=torch.float32)
        log("class weights: min {:.2f}, max {:.2f} ({})".format(w.min() / w.mean(), w.max() / w.mean(),
                                                               classes[int(np.argmax(w))]))

    # ---------------------------------------------------------------- model
    model_kw = {} if args.dropout is None else {"dropout": args.dropout}
    model = MODELS[args.model](len(train_subjects), X.shape[1], X.shape[2], n_out, **model_kw).to(device)
    if args.task == "semantic":
        loss_fn = ClipLoss().to(device)
    else:
        loss_fn = nn.CrossEntropyLoss(weight=class_w.to(device), label_smoothing=0.1)
    params = list(model.parameters()) + list(loss_fn.parameters())
    lr = args.lr or (1e-3 if args.model == "eegnet" else 3e-4)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    use_cuda = device.type == "cuda"
    # bf16 only where it is native (Ampere+, compute capability >= 8). is_bf16_supported() is also True on
    # Turing (RTX 2080), where bf16 is emulated: 5.8 s/step there vs 0.09 s/step on an A5000.
    bf16 = use_cuda and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if bf16 else torch.float16
    amp = (lambda: torch.autocast("cuda", dtype=amp_dtype)) if use_cuda else (lambda: torch.autocast("cpu", enabled=False))
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and not bf16)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"{args.model}: {n_params / 1e6:.2f} M parameters, {len(train_subjects)} subject layers, "
        f"device {device}, amp {amp_dtype if use_cuda else 'off'}, lr {lr}")

    def val_score():
        out = predict(model, X, subj, val_idx, 1024, device, amp)
        if args.task == "semantic":
            return topk_scores(out, words[val_idx], val_vocab, val_cand)[0]
        pred = out.argmax(1)
        share = np.bincount(pred, minlength=n_out) / len(pred)
        top = np.argsort(share)[::-1][:3]
        log("  val predictions: " + ", ".join(f"{classes[k]} {100 * share[k]:.1f}%" for k in top)
            + f"; {int((share > 0).sum())}/{n_out} classes predicted")
        return balanced_accuracy_score(y[val_idx], pred)

    # ---------------------------------------------------------------- train
    history, best, best_state, bad = [], -np.inf, None, 0
    for epoch in range(args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for _, xb, sb, yb in prefetch(batches(X, subj, y, train_idx, args.batch_size, device, True, rng,
                                              args.steps_per_epoch)):
            with amp():
                out = model(xb, sb)
            loss = loss_fn(out.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(xb)
            n += len(xb)
        vs = val_score()
        sched.step(vs)
        history.append({"epoch": epoch, "train_loss": tot / n, "val_score": vs,
                        "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0})
        improved = vs > best
        if improved:
            best, bad = vs, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_loss_state = {k: v.detach().clone() for k, v in loss_fn.state_dict().items()}
        else:
            bad += 1
        log(f"epoch {epoch:2d}: train loss {tot / n:.4f}, val {vs:.4f}{' *' if improved else ''} "
            f"[{time.time() - t0:.0f} s]")
        if bad >= args.patience:
            log("early stopping")
            break
    model.load_state_dict(best_state)
    loss_fn.load_state_dict(best_loss_state)

    # ---------------------------------------------------------------- test, per subject
    run = f"{args.task}_{args.model}" + (f"_{args.embedding}" if args.task == "semantic" else "") \
        + (f"_{args.tag}" if args.tag else "")
    out_dir = os.path.join(args.out, run, f"fold_{args.fold}")
    os.makedirs(out_dir, exist_ok=True)
    out = predict(model, X, subj, test_idx, 1024, device, amp)
    score_rows, pred_parts, vocab_source = [], [], {}
    for s in subjects:
        m = (meta["subject"].to_numpy()[test_idx] == s)
        ti, o = test_idx[m], out[m]
        base_cols = meta.iloc[ti][["subject", "trial_index"] + META_COLS].reset_index(drop=True)
        if args.task == "semantic":
            s_rows = np.where(meta["subject"].to_numpy() == s)[0]
            vocab, vocab_source[s] = subject_vocab(args.baseline, s, words[s_rows])
            cand, n_fb = candidate_embeddings(vocab, words, emb, train_idx, s_rows)
            score, kept, r = topk_scores(o, words[ti], vocab, cand)
            chance = TOP_K / len(vocab)
            d = base_cols[kept].reset_index(drop=True)
            d.insert(2, "true", words[ti][kept])
            d["hit_top10"], d["rank_true"], d["cos_true"] = r["hit"], r["rank"], r["cos_true"]
            d["top10"] = [";".join(vocab[t]) for t in r["top"]]
            n_scored = int(kept.sum())
        else:
            pred = o.argmax(1)
            score = balanced_accuracy_score(y[ti], pred)
            chance = 1 / len(classes)
            d = base_cols.copy()
            d["true"], d["pred"] = classes[y[ti]], classes[pred]
            d["correct"] = d["true"] == d["pred"]
            n_scored = len(ti)
        d.insert(2, "fold", args.fold)
        pred_parts.append(d)
        score_rows.append({"subject": s, "fold": args.fold, "test_task": FOLD_TEST_TASK[args.fold],
                           "score": score, "chance": chance, "n_trials": n_scored,
                           "seen_in_training": s not in exclude})
        log(f"{s}: {score:.4f} (chance {chance:.4f}, n={n_scored})")

    scores = pd.DataFrame(score_rows)
    scores.to_csv(os.path.join(out_dir, "scores.csv"), index=False)
    pd.concat(pred_parts).to_csv(os.path.join(out_dir, "predictions.csv.gz"), index=False)
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)
    torch.save({"model": best_state, "loss": best_loss_state, "args": vars(args),
                "subjects": train_subjects, "classes": None if classes is None else classes.tolist()},
               os.path.join(out_dir, "model.pt"))
    config = {"args": vars(args), "run": run, "n_params": n_params, "lr": lr,
              "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
              "train_subjects": train_subjects, "excluded_subjects": exclude,
              "classes": None if classes is None else classes.tolist(),
              "best_val_score": best, "best_epoch": int(np.argmax([h["val_score"] for h in history])),
              "n_epochs_run": len(history), "minutes": (time.time() - t_start) / 60,
              "device": str(device), "gpu": torch.cuda.get_device_name() if use_cuda else None,
              "window_s": cache_info[kind]["window_s"], "torch": torch.__version__}
    if args.task == "semantic":
        config["vocab_source"] = vocab_source
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2, default=str)
    log(f"mean over subjects {scores['score'].mean():.4f} -> {out_dir} "
        f"[{(time.time() - t_start) / 60:.1f} min]")


if __name__ == "__main__":
    main()
