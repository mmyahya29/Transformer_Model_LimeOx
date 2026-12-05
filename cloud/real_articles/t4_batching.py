"""Batch preparation and calibration embedded in the Stage 10 Colab notebook."""

import gc
import time

import numpy as np
import torch
from torch.utils.data import Dataset


class CachedSummaries(Dataset):
    def __init__(self, frame, tokenizer, max_length, input_mode="summary"):
        if input_mode != "summary":
            raise ValueError("This continuation uses summary input.")
        self.labels = torch.tensor(frame.label_id.to_numpy(), dtype=torch.long)
        self.ids = torch.empty((len(frame), max_length), dtype=torch.int32)
        self.special = torch.empty_like(self.ids, dtype=torch.bool)
        self.lengths = np.empty(len(frame), dtype=np.int32)
        for start in range(0, len(frame), 512):
            texts = frame.summary.iloc[start:start + 512].astype(str).tolist()
            tokens = tokenizer(texts, padding="max_length", truncation=True,
                               max_length=max_length, return_tensors="pt",
                               return_special_tokens_mask=True)
            rows = slice(start, start + len(texts))
            self.ids[rows] = tokens.input_ids
            self.special[rows] = tokens.special_tokens_mask
            self.lengths[rows] = tokens.attention_mask.sum(1).numpy()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return index

    def collate(self, rows):
        width = (int(self.lengths[rows].max()) + 7) // 8 * 8
        indices = torch.as_tensor(rows)
        ids = self.ids[:, :width][indices]
        lengths = torch.from_numpy(self.lengths[rows])
        return dict(input_ids=ids, labels=self.labels[indices],
                    special_tokens_mask=self.special[:, :width][indices].long(),
                    attention_mask=(torch.arange(ids.shape[1]) < lengths[:, None]).long())


def bucket_batches(order, batch_size, lengths, rng):
    batches = []
    for start in range(0, len(order), batch_size * 32):
        group = sorted(order[start:start + batch_size * 32], key=lengths.__getitem__)
        batches.extend(group[i:i + batch_size] for i in range(0, len(group), batch_size))
    tail = batches.pop() if len(batches[-1]) < batch_size else None
    rng.shuffle(batches)
    return batches + ([tail] if tail else [])


def calibrate(model, sample, config):
    # Use disposable weights and the same optimizer, loss, clipping and AMP as training.
    model = model.cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["encoder_lr"], fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    maximum = config["max_length"]
    widths = [min(maximum, (int(x) + 7) // 8 * 8) for x in
              np.quantile(sample.lengths, [0.125, 0.375, 0.625, 0.875])]
    free, total = torch.cuda.mem_get_info()
    budget = free + torch.cuda.memory_allocated() - max(512 * 2**20, int(total * .05))
    rates = {}

    def update(size, width):
        ids = torch.full((size, width), 42, device="cuda", dtype=torch.int32)
        mask = torch.ones_like(ids)
        labels = torch.arange(size, device="cuda") % 10
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(ids, mask, torch.zeros_like(mask))
            loss = torch.nn.functional.cross_entropy(logits, labels, label_smoothing=config["label_smoothing"])
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    def trial(size):
        try:
            torch.cuda.reset_peak_memory_stats()
            # Two passes include resident AdamW moments on the second backward.
            for _ in range(2):
                update(size, maximum)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated()
            if peak > budget:
                print(f"{size} exceeds memory headroom", flush=True)
                return False
            started = time.perf_counter()
            for width in widths:
                update(size, width)
            torch.cuda.synchronize()
            rates[size] = len(widths) * size / (time.perf_counter() - started)
            print(f"Batch {size}: {rates[size]:.1f} articles/s, peak {peak/2**30:.2f} GiB", flush=True)
            return True
        except torch.cuda.OutOfMemoryError:
            print(f"Batch {size} exceeds available VRAM", flush=True)
            return False
        finally:
            optimizer.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()

    size = 1
    while trial(size):
        size *= 2
    if not rates:
        raise RuntimeError("Even one full-length article could not fit on the GPU.")
    lower, upper = size // 2, size
    while upper - lower > 8:
        middle = (upper + lower) // 2
        if trial(middle):
            lower = middle
        else:
            upper = middle
    return max(rates, key=rates.get), rates
