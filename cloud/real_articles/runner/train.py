"""Fine-tune a RoBERTa summary classifier from the finalized step 09 splits."""

import json
import random
import os
import time
from pathlib import Path
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from filelock import FileLock, Timeout
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup


ROOT = Path(__file__).resolve().parents[2]
CLASS_NAMES = ["market", "health", "sports", "world", "science", "entertainment",
               "politics", "technology", "energy", "other"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])


def atomic_torch_save(payload, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def append_progress(path, payload):
    line = json.dumps(payload, default=float)
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(line, flush=True)


class SummaryDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length, input_mode="summary"):
        self.text = [" ".join(text.split()) for text in frame.summary.astype(str).tolist()]
        self.paired = input_mode == "title_summary"
        if self.paired:
            self.text = list(zip(frame.title.astype(str), self.text))
        self.labels = frame.label_id.astype(int).to_numpy()
        teacher_columns = [f"teacher_{i}" for i in range(10)]
        self.teacher = frame[teacher_columns].to_numpy(dtype="float32") if set(teacher_columns).issubset(frame.columns) else None
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        teacher = self.teacher[index] if self.teacher is not None else None
        return self.text[index], self.labels[index], teacher

    def collate(self, rows):
        texts, labels, teacher = zip(*rows)
        has_teacher = teacher[0] is not None
        columns = [list(column) for column in zip(*texts)] if self.paired else [list(texts)]
        encoded = self.tokenizer(*columns, max_length=self.max_length,
                                 truncation=True, padding="longest", pad_to_multiple_of=8,
                                 return_special_tokens_mask=True, return_tensors="pt")
        encoded["labels"] = torch.as_tensor(labels, dtype=torch.long)
        if has_teacher:
            encoded["teacher_probs"] = torch.as_tensor(np.asarray(teacher), dtype=torch.float32)
        return encoded



class RobertaSummaryClassifier(nn.Module):
    def __init__(self, model_name, class_count, dropout, gradient_checkpointing, head_width):
        super().__init__()
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(Path(__file__).resolve().parent.parent / "encoder", local_files_only=True))
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()
        hidden = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Linear(hidden, head_width), nn.LayerNorm(head_width), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(head_width, class_count))

    def forward(self, input_ids, attention_mask, special_tokens_mask):
        states = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        content_mask = attention_mask * (1 - special_tokens_mask)
        content_mask = content_mask.unsqueeze(-1).to(states.dtype)
        pooled = (states * content_mask).sum(1) / content_mask.sum(1).clamp(min=1)
        return self.head(pooled)


def load_splits(split_dir, class_names=CLASS_NAMES, input_mode="summary"):
    frames = {name: pd.read_csv(split_dir / filename)
              for name, filename in {"train":"train.csv", "validation":"val.csv", "test":"test.csv"}.items()}
    expected = set(class_names)
    for name, frame in frames.items():
        if not {"article_id", "summary", "label", "label_id", "story_group_id"}.issubset(frame.columns):
            raise ValueError(f"{name} split is missing required columns.")
        if frame.article_id.duplicated().any() or frame.summary.fillna("").str.strip().eq("").any():
            raise ValueError(f"{name} contains duplicate IDs or empty summaries.")
        if input_mode == "title_summary" and ("title" not in frame or frame.title.fillna("").str.strip().eq("").any()):
            raise ValueError(f"{name} has a missing title")
        if not frame.label_id.map(dict(enumerate(class_names))).equals(frame.label):
            raise ValueError(f"{name} label IDs and category names disagree")
        if set(frame.label_id.unique()) != set(range(len(class_names))):
            raise ValueError(f"{name} must include all configured classes.")
        if frame.groupby("label_id").label.nunique().max() != 1:
            raise ValueError(f"{name} has inconsistent names for label IDs.")
        if set(frame.label.unique()) != expected:
            raise ValueError(f"{name} class names do not match the saved class map.")
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if set(frames[left].story_group_id) & set(frames[right].story_group_id):
            raise ValueError(f"Story-group leakage between {left} and {right}.")
    return frames


def evaluate(model, loader, device, criterion, class_count):
    model.eval()
    losses, labels, predictions = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(batch["input_ids"], batch["attention_mask"], batch["special_tokens_mask"])
            losses.append(criterion(logits, batch["labels"]).item() * len(batch["labels"]))
            predictions.extend(logits.argmax(1).cpu().numpy())
            labels.extend(batch["labels"].cpu().numpy())
    return {"loss": float(sum(losses) / len(labels)), "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
            "labels": np.asarray(labels), "predictions": np.asarray(predictions)}


def train(args):
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("WARNING: CUDA is unavailable. Full-corpus RoBERTa fine-tuning on CPU will be slow.", flush=True)
    split_dir = Path(args.split_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    class_names = CLASS_NAMES
    if args.input_mode == "title_summary":
        import hashlib
        manifest = json.loads((split_dir / "summary.json").read_text(encoding="utf-8"))
        class_names = manifest["classes"]
        for file in ("train.csv","val.csv","test.csv"):
            with (split_dir / file).open("rb") as stream:
                if hashlib.file_digest(stream,"sha256").hexdigest() != manifest["files"][file]["sha256"]:
                    raise ValueError(f"Split checksum mismatch: {file}")
    frames = load_splits(split_dir, class_names, args.input_mode)
    counts = frames["train"].label_id.value_counts().reindex(range(len(class_names)), fill_value=0).to_numpy()
    weights = np.sqrt(counts.sum() / (len(counts) * counts))
    weights = weights / weights.mean()
    if args.balance == "none":
        weights = np.ones_like(weights)
    elif args.balance == "custom":
        weights = np.asarray(args.class_weights, dtype=float)
    if len(weights) != len(class_names):
        raise ValueError("Provide one weight per class")
    tokenizer = AutoTokenizer.from_pretrained(Path(__file__).resolve().parent.parent / "encoder", local_files_only=True)
    if args.teacher_scores_path:
        teacher = np.load(args.teacher_scores_path)
        ids = pd.read_csv(Path(args.teacher_scores_path).with_name("teacher_index.csv"))
        if teacher.shape != (len(ids), len(class_names)) or not ids.article_id.is_unique:
            raise ValueError("Invalid teacher score matrix")
        teacher_frame = pd.DataFrame(teacher, columns=[f"teacher_{i}" for i in range(len(class_names))])
        teacher_frame.insert(0, "article_id", ids.article_id)
        frames = {name: frame.merge(teacher_frame, on="article_id", how="left", validate="one_to_one")
                  for name, frame in frames.items()}
        if any(frame.filter(regex=r"^teacher_").isna().any().any() for frame in frames.values()):
            raise ValueError("Teacher scores do not cover every split article")
    datasets = {name: SummaryDataset(frame, tokenizer, args.max_length, args.input_mode) for name, frame in frames.items()}
    loaders = {name: DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                collate_fn=dataset.collate, num_workers=args.num_workers, pin_memory=device.type == "cuda")
               for name, dataset in datasets.items()}
    model = RobertaSummaryClassifier(args.model_name, len(class_names),
                                     dropout=args.dropout, head_width=args.head_width,
                                     gradient_checkpointing=args.gradient_checkpointing).to(device)
    if args.initial_model_path and not (args.resume and (output_dir / "resume_checkpoint.pt").exists()):
        initial = torch.load(args.initial_model_path, map_location="cpu", weights_only=False)
        if initial.get("class_names") != class_names or initial.get("model_name") != args.model_name:
            raise ValueError("Initial weights and target label map/model must match")
        model.load_state_dict(initial["model_state"])
        print(f"Initialized from {args.initial_model_path}", flush=True)
        del initial
    if args.distillation_weight and args.teacher_scores_path is None:
        raise ValueError("Distillation requires teacher_scores_path")
    if not args.distillation_weight and args.teacher_scores_path:
        print("Teacher scores loaded but distillation_weight is zero.", flush=True)
    encoder_params = list(model.encoder.parameters())
    encoder_ids = {id(parameter) for parameter in encoder_params}
    head_params = [parameter for parameter in model.parameters() if id(parameter) not in encoder_ids]
    optimizer = torch.optim.AdamW([{"params": encoder_params, "lr": args.encoder_lr},
                                   {"params": head_params, "lr": args.head_lr}], weight_decay=args.weight_decay,
                                  betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_eps, fused=device.type == "cuda")
    train_batch_count = int(np.ceil(len(datasets["train"]) / args.batch_size))
    updates_per_epoch = int(np.ceil(train_batch_count / args.accumulation_steps))
    total_updates = updates_per_epoch * args.epochs
    windows = args.validation_windows_per_epoch
    if windows > updates_per_epoch:
        raise ValueError("Each validation window needs at least one optimizer update")
    guarded = args.minimum_macro_f1 is not None
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_updates * args.warmup_ratio), total_updates)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device),
                                    label_smoothing=args.label_smoothing)
    use_amp = args.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best = {"macro_f1": -1.0, "accuracy": -1.0}
    no_improvement = 0
    best_loss = float("inf")
    stopped = False
    decay_anchor = None
    history = []
    epoch_correct, epoch_seen = 0, 0
    global_step, start_epoch, start_batch = 0, 1, 0
    resume_path = (Path(args.checkpoint_path).resolve() if args.checkpoint_path
                   else output_dir / "resume_checkpoint.pt")
    resume_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.jsonl"
    pause_path = output_dir / f"pause-{os.getpid()}.request"
    prior_loss_sum, prior_loss_batches = 0.0, 0
    if args.resume and resume_path.exists():
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        previous = checkpoint["args"]
        for key, default in (("minimum_macro_f1", None), ("validation_windows_per_epoch", 1), ("evaluate_test", True)):
            if previous.get(key, default) != getattr(args, key):
                raise ValueError(f"Cannot change {key} during resume")
        # An optimizer checkpoint includes its own parameter groups and sampler position.
        # Changing these settings requires a separate run.
        legacy = {"deterministic":False,"input_mode":"summary","head_width": 256, "dropout": 0.30, "adam_beta1": 0.9, "adam_beta2": 0.999,
                  "adam_eps": 1e-8, "mixed_precision": True, "class_weights": None}
        for key in ("model_name","input_mode","deterministic","initial_model_path","teacher_scores_path","distillation_weight","distillation_temperature","head_width","dropout","max_length","batch_size","accumulation_steps",
                    "split_dir","seed","encoder_lr","head_lr","weight_decay","adam_beta1","adam_beta2",
                    "adam_eps","warmup_ratio","label_smoothing","balance","class_weights","mixed_precision","max_grad_norm"):
            if previous.get(key, legacy.get(key)) != getattr(args, key):
                raise ValueError(f"Checkpoint setting {key} differs. Use a separate output_dir for a new experiment.")
        if args.epochs < previous["epochs"]:
            raise ValueError("Cannot shorten the saved schedule on resume. Use a separate output_dir.")
        if args.input_mode == "title_summary" and checkpoint.get("split_manifest") != manifest:
            raise ValueError("PRD training split changed since checkpoint")
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        best = checkpoint["best"]
        policy = checkpoint.get("loss_stopping", {})
        best_loss = policy.get("best_loss", min((r["validation_loss"] for r in checkpoint["history"]), default=float("inf")))
        no_improvement = policy.get("bad_epochs", 0)
        stopped = policy.get("stopped", False) and args.early_stopping
        history = checkpoint["history"]
        epoch_correct = checkpoint.get("epoch_correct", 0)
        epoch_seen = checkpoint.get("epoch_seen", 0)
        global_step = checkpoint["global_step"]
        decay_anchor = checkpoint.get("decay_anchor")
        if args.epochs > previous["epochs"]:
            decay_anchor = (scheduler.last_epoch, [g["lr"] / base for g, base in zip(optimizer.param_groups, scheduler.base_lrs)])
        if decay_anchor is not None:
            anchor_step, scales = decay_anchor
            scheduler.lr_lambdas = [
                lambda step, scale=scale: scale * max(0, total_updates-step) / max(1, total_updates-anchor_step)
                for scale in scales
            ]
        start_epoch, start_batch = checkpoint["next_epoch"], checkpoint["next_batch"]
        restore_rng_state(checkpoint["rng_state"])
        prior_loss_sum = checkpoint.get("epoch_loss_sum", 0.0)
        prior_loss_batches = checkpoint.get("epoch_loss_batches", 0)
        del checkpoint
        print(f"Resuming from epoch {start_epoch}, batch {start_batch + 1}, optimizer step {global_step}.", flush=True)
        append_progress(progress_path, {"event": "resume_started", "epoch": start_epoch,
            "next_batch": start_batch + 1, "optimizer_step": global_step,
            "checkpoint": str(resume_path)})
    else:
        print("Starting a fresh training run.", flush=True)

    effective = vars(args) | {"planned_optimizer_steps": total_updates, "class_weights_used": weights.tolist(),
                             "selection_metric": "validation_accuracy_with_f1_floor" if guarded else "validation_macro_f1",
                             "early_stopping_metric": "validation_loss"}
    (output_dir / "effective_config.json").write_text(json.dumps(effective, indent=2, default=str), encoding="utf-8")
    started_at = time.time()
    resume_step_at_start = global_step
    for window in range(start_epoch, args.epochs * windows + 1):
        if stopped:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_losses = []
        epoch = (window - 1) // windows + 1
        part = (window - 1) % windows
        order_rng = np.random.default_rng(args.seed + epoch)
        order = order_rng.permutation(len(datasets["train"])).tolist()
        epoch_batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]
        start = (part * updates_per_epoch // windows) * args.accumulation_steps
        end = ((part + 1) * updates_per_epoch // windows) * args.accumulation_steps
        epoch_batches = epoch_batches[start:end]
        train_batch_count = len(epoch_batches)
        epoch_start_batch = start_batch if window == start_epoch else 0
        train_loader = DataLoader(datasets["train"], batch_sampler=epoch_batches[epoch_start_batch:],
                                  collate_fn=datasets["train"].collate, num_workers=args.num_workers,
                                  pin_memory=device.type == "cuda",
                                  generator=torch.Generator().manual_seed(args.seed + epoch) if args.deterministic else None)
        for step, batch in enumerate(train_loader, start=epoch_start_batch):
            step_number = step + 1
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(batch["input_ids"], batch["attention_mask"], batch["special_tokens_mask"])
                hard_loss = criterion(logits, batch["labels"])
                if args.distillation_weight:
                    if "teacher_probs" not in batch:
                        raise ValueError("Distillation rows are missing teacher probabilities")
                    temperature = args.distillation_temperature
                    soft_loss = nn.functional.kl_div(
                        nn.functional.log_softmax(logits / temperature, dim=-1),
                        (batch["teacher_probs"].clamp_min(1e-8).log() / temperature).softmax(dim=-1),
                        reduction="batchmean") * temperature ** 2
                    hard_loss = (1 - args.distillation_weight) * hard_loss + args.distillation_weight * soft_loss
                loss = hard_loss / args.accumulation_steps
            epoch_correct += int((logits.detach().argmax(1) == batch["labels"]).sum().item())
            epoch_seen += int(batch["labels"].size(0))
            scaler.scale(loss).backward()
            epoch_losses.append(loss.item() * args.accumulation_steps)
            if step_number % args.accumulation_steps == 0 or step_number == train_batch_count:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.log_every_steps == 0:
                    elapsed = time.time() - started_at
                    rate = (global_step - resume_step_at_start) / max(elapsed, 1e-6)
                    remaining = max(total_updates - global_step, 0) / max(rate, 1e-6)
                    append_progress(progress_path, {"event": "train_progress", "epoch": epoch,
                        "validation_window": part + 1, "batch": step_number, "batches_in_window": train_batch_count,
                        "batches_in_epoch": int(np.ceil(len(order) / args.batch_size)),
                        "optimizer_step": global_step, "planned_optimizer_steps": total_updates,
                        "gpu_peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                        "loss_window": float(np.mean(epoch_losses[-args.log_every_steps * args.accumulation_steps:])),
                        "elapsed_seconds": round(elapsed, 1), "eta_seconds": round(remaining, 1),
                        "learning_rates": [group["lr"] for group in optimizer.param_groups]})
                pause_requested = pause_path.is_file()
                if pause_requested or global_step % args.save_every_steps == 0:
                    atomic_torch_save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
                        "next_epoch": window, "next_batch": step_number, "global_step": global_step,
                        "best": best, "history": history, "decay_anchor": decay_anchor,
                        "loss_stopping": {"best_loss": best_loss, "bad_epochs": no_improvement, "stopped": stopped},
                        "rng_state": rng_state(), "args": vars(args),
            "split_manifest": manifest if args.input_mode == "title_summary" else None,
                        "epoch_loss_sum": prior_loss_sum + sum(epoch_losses),
                        "epoch_loss_batches": prior_loss_batches + len(epoch_losses),
                        "epoch_correct": epoch_correct, "epoch_seen": epoch_seen}, resume_path)
                    append_progress(progress_path, {"event": "checkpoint_saved", "path": str(resume_path),
                        "epoch": epoch, "next_batch": step_number + 1, "optimizer_step": global_step})
                    if pause_requested:
                        append_progress(progress_path, {"event": "run_paused", "epoch": epoch,
                            "optimizer_step": global_step, "next_batch": step_number + 1})
                        pause_path.unlink(missing_ok=True)
                        return
                if args.step_delay_seconds:
                    time.sleep(args.step_delay_seconds)
        valid = evaluate(model, loaders["validation"], device, criterion, len(class_names))
        if args.initial_model_path and args.balance == "none":
            reports = output_dir / "validation_by_epoch"
            reports.mkdir(exist_ok=True)
            class_report = classification_report(
                valid["labels"], valid["predictions"], labels=list(range(len(class_names))),
                target_names=class_names, output_dict=True, zero_division=0)
            (reports / f"window_{window:04d}.json").write_text(json.dumps(class_report, indent=2))
        row = {"epoch": window / windows, "optimizer_step": global_step, "train_loss": (prior_loss_sum + sum(epoch_losses)) / max(prior_loss_batches + len(epoch_losses), 1),
               "train_batches_seen_for_loss": prior_loss_batches + len(epoch_losses),
               "train_accuracy": epoch_correct / max(epoch_seen, 1),
               "train_examples_seen_for_accuracy": epoch_seen,
               "validation_loss": valid["loss"], "validation_accuracy": float(valid["accuracy"]),
               "validation_macro_f1": float(valid["macro_f1"])}
        if valid["loss"] < best_loss - args.min_delta:
            best_loss = valid["loss"]
            no_improvement = 0
        else:
            no_improvement += 1
        stopped = args.early_stopping and no_improvement >= args.patience
        row.update(accuracy_target_met=valid["accuracy"] >= args.accuracy_target,
                   loss_target_met=None if args.loss_target is None else valid["loss"] <= args.loss_target,
                   best_validation_loss=float(best_loss), epochs_without_loss_improvement=no_improvement)
        history.append(row)
        append_progress(progress_path, {"event": "epoch_validation"} | row)
        if guarded:
            better = (valid["macro_f1"] >= args.minimum_macro_f1 and
                      (valid["accuracy"], valid["macro_f1"]) > (best["accuracy"], best["macro_f1"]))
        else:
            better = (valid["macro_f1"], valid["accuracy"]) > (best["macro_f1"], best["accuracy"])
        if better:
            best = {"macro_f1": valid["macro_f1"], "accuracy": valid["accuracy"]}
            model_path = output_dir / "best_model.pt"
            atomic_torch_save({"model_state": model.state_dict(), "model_name": args.model_name,
                        "class_names": class_names, "input_mode": args.input_mode, "head_width": args.head_width, "dropout": args.dropout,
                        "max_length": args.max_length,
                        "balance": args.balance, "class_weights": weights.tolist(), "seed": args.seed,
                        "train_metrics": {"loss": row["train_loss"], "accuracy": row["train_accuracy"],
                                          "examples_seen_for_accuracy": row["train_examples_seen_for_accuracy"]},
                        "validation_metrics": {"loss": row["validation_loss"],
                                               "accuracy": row["validation_accuracy"],
                                               "macro_f1": row["validation_macro_f1"]}}, model_path)
            tokenizer.save_pretrained(output_dir / "tokenizer")
            report = classification_report(valid["labels"], valid["predictions"], target_names=class_names,
                                           output_dict=True, zero_division=0)
            (output_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            pd.DataFrame(confusion_matrix(valid["labels"], valid["predictions"], labels=range(len(class_names))),
                         index=class_names, columns=class_names).rename_axis("reference").to_csv(output_dir / "validation_confusion.csv")
            if guarded:
                frames["validation"].assign(prediction=np.asarray(class_names)[valid["predictions"]]).to_csv(
                    output_dir / "validation_predictions.csv", index=False)
        start_batch = 0
        prior_loss_sum, prior_loss_batches = 0.0, 0
        epoch_correct, epoch_seen = 0, 0
        next_epoch = window + 1
        atomic_torch_save({"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
            "next_epoch": next_epoch, "next_batch": 0, "global_step": global_step,
            "best": best, "history": history, "decay_anchor": decay_anchor,
                        "loss_stopping": {"best_loss": best_loss, "bad_epochs": no_improvement, "stopped": stopped},
            "rng_state": rng_state(), "args": vars(args),
            "split_manifest": manifest if args.input_mode == "title_summary" else None,
            "epoch_correct": epoch_correct, "epoch_seen": epoch_seen}, resume_path)
        append_progress(progress_path, {"event": "checkpoint_saved", "path": str(resume_path),
            "epoch": epoch, "next_epoch": next_epoch, "optimizer_step": global_step})
        if stopped:
            append_progress(progress_path, {"event": "early_stopping", "epoch": epoch, "monitor": "validation_loss",
                                            "best_loss": best_loss, "bad_epochs": no_improvement})
            break
    best_path = output_dir / "best_model.pt"
    if best_path.exists() and args.evaluate_test:
        best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_checkpoint["model_state"])
        (output_dir / "best_model_train_validation_metrics.json").write_text(json.dumps({
            "train": best_checkpoint.get("train_metrics"),
            "validation": best_checkpoint.get("validation_metrics")}, indent=2), encoding="utf-8")
        del best_checkpoint
        test_metrics = evaluate(model, loaders["test"], device, criterion, len(class_names))
        test_report = classification_report(test_metrics["labels"], test_metrics["predictions"],
                                            target_names=class_names, output_dict=True, zero_division=0)
        (output_dir / "test_metrics.json").write_text(json.dumps({
            "loss": test_metrics["loss"], "accuracy": float(test_metrics["accuracy"]),
            "macro_f1": float(test_metrics["macro_f1"]),
            "selected_by": "validation macro-F1, then validation accuracy"}, indent=2), encoding="utf-8")
        (output_dir / "test_report.json").write_text(json.dumps(test_report, indent=2), encoding="utf-8")
        pd.DataFrame(confusion_matrix(test_metrics["labels"], test_metrics["predictions"], labels=range(len(class_names))),
                     index=class_names, columns=class_names).rename_axis("reference").to_csv(output_dir / "test_confusion.csv")
        append_progress(progress_path, {"event": "test_evaluation", "loss": test_metrics["loss"],
            "accuracy": float(test_metrics["accuracy"]), "macro_f1": float(test_metrics["macro_f1"])})
    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output_dir / "training_history.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history_frame.epoch, history_frame.train_loss, marker="o", label="train")
    axes[0].plot(history_frame.epoch, history_frame.validation_loss, marker="o", label="validation")
    axes[0].set(title="Loss by epoch", xlabel="Epoch", ylabel="Weighted cross-entropy")
    axes[0].legend()
    axes[1].plot(history_frame.epoch, history_frame.validation_accuracy, marker="o", label="accuracy")
    axes[1].plot(history_frame.epoch, history_frame.validation_macro_f1, marker="o", label="macro-F1")
    axes[1].set(title="Validation metrics by epoch", xlabel="Epoch", ylabel="Score", ylim=(0, 1))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "learning_curves.png", dpi=160)
    plt.close(fig)
    config = vars(args) | {"device": str(device), "cuda_available": torch.cuda.is_available(),
                           "train_rows": len(frames["train"]), "validation_rows": len(frames["validation"]),
                           "test_rows_reserved_for_step_11": len(frames["test"]),
                           "train_class_counts": counts.tolist(), "class_weights": weights.tolist(),
                           "best_validation_macro_f1": best["macro_f1"], "best_validation_accuracy": best["accuracy"]}
    (output_dir / "training_config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    print(f"Best checkpoint and charts saved under {output_dir}", flush=True)


if __name__ == "__main__":
    from trainer_config import parse_args

    arguments = parse_args()
    lock_output = Path(arguments.output_dir).resolve()
    lock_output.mkdir(parents=True, exist_ok=True)
    guard = FileLock(lock_output / "training.guard", timeout=0)
    try:
        guard.acquire()
    except Timeout:
        raise SystemExit("A trainer already owns this output directory.")
    owner = lock_output / "training.lock"
    try:
        owner.write_text(str(os.getpid()), encoding="utf-8")
        if not arguments.resume and (lock_output / "progress.jsonl").exists():
            raise SystemExit("Choose a new output_dir for a fresh run.")
        train(arguments)
    finally:
        try:
            owner.unlink(missing_ok=True)
        finally:
            guard.release()
