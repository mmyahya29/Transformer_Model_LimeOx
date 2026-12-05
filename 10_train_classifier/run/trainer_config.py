"""Load the local trainer profile. CLI overrides take precedence over JSON."""
import argparse
import json
import math
from pathlib import Path

DEFAULT = Path(__file__).with_name("train_config.json")
ROOT = DEFAULT.parents[2]
CHOICES = {"input_mode":{"summary","title_summary"}, "optimizer": {"adamw"}, "scheduler": {"linear_warmup_decay"},
           "balance": {"sqrt", "none", "custom"}, "loss": {"cross_entropy"}}

# Types describe the file format independently of the values in the user's profile.
TYPES = {
    str: ("initial_model_path", "teacher_scores_path", "split_dir", "output_dir", "checkpoint_path", "model_name", "input_mode", "optimizer", "scheduler", "loss", "balance"),
    int: ("epochs", "validation_windows_per_epoch", "batch_size", "accumulation_steps", "max_length", "seed", "head_width",
          "patience", "num_workers", "save_every_steps", "log_every_steps"),
    float: ("minimum_macro_f1", "distillation_weight", "distillation_temperature", "dropout", "encoder_lr", "head_lr", "weight_decay", "adam_beta1", "adam_beta2",
            "adam_eps", "warmup_ratio", "max_grad_norm", "label_smoothing", "min_delta",
            "accuracy_target", "loss_target", "step_delay_seconds"),
    bool: ("evaluate_test", "deterministic", "resume", "gradient_checkpointing", "mixed_precision", "early_stopping"),
    list: ("class_weights",),
}
NULLABLE = {"minimum_macro_f1", "initial_model_path", "teacher_scores_path", "checkpoint_path", "class_weights", "loss_target"}



def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=DEFAULT)
    config_path = pre.parse_known_args(argv)[0].config
    parser = argparse.ArgumentParser(parents=[pre], description=__doc__,
                                     argument_default=argparse.SUPPRESS)
    schema = {key: kind for kind, keys in TYPES.items() for key in keys}
    try:
        defaults = json.loads(DEFAULT.read_text(encoding="utf-8-sig"))
        if not isinstance(defaults, dict) or set(defaults) != set(schema):
            raise ValueError("The default train_config.json must contain the full training profile.")
        fields = json.loads(config_path.read_text(encoding="utf-8-sig"))
        if not isinstance(fields, dict):
            raise ValueError("Expected a JSON object.")
        unknown = fields.keys() - schema.keys()
        if unknown:
            raise ValueError(f"Unknown training settings: {', '.join(sorted(unknown))}")
        for key, kind in schema.items():
            flag = "--" + key.replace("_", "-")
            if kind is bool:
                parser.add_argument(flag, action=argparse.BooleanOptionalAction)
            else:
                parser.add_argument(flag, type=json.loads if kind is list else kind, choices=CHOICES.get(key))
        args = argparse.Namespace(**(defaults | fields | vars(parser.parse_args(argv))))
        for key, kind in schema.items():
            value = getattr(args, key)
            if value is None and key in NULLABLE:
                continue
            if type(value) is not kind and not (kind is float and type(value) is int):
                raise ValueError(f"{key} requires a {kind.__name__} value")
            if type(value) is float and not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
            if key in CHOICES and value not in CHOICES[key]:
                raise ValueError(f"{key} must be one of {sorted(CHOICES[key])}")
        if args.minimum_macro_f1 is not None and not 0 <= args.minimum_macro_f1 <= 1:
            raise ValueError("minimum_macro_f1 must be in [0, 1]")
        for key in ("epochs","validation_windows_per_epoch","batch_size","accumulation_steps","max_length","head_width","patience",
                    "save_every_steps","log_every_steps","encoder_lr","head_lr","adam_eps","max_grad_norm"):
            if getattr(args,key) <= 0:
                raise ValueError(f"{key} must be positive")
        for key in ("distillation_weight","dropout","label_smoothing","warmup_ratio","accuracy_target"):
            if not 0 <= getattr(args,key) <= 1:
                raise ValueError(f"{key} must be between zero and one")
        for key in ("adam_beta1","adam_beta2"):
            if not 0 <= getattr(args,key) < 1:
                raise ValueError(f"{key} must be in [0, 1)")
        if min(args.weight_decay,args.min_delta,args.step_delay_seconds,args.num_workers,args.seed) < 0:
            raise ValueError("Weight decay, min_delta, delay, workers and seed must be nonnegative")
        if args.loss_target is not None and (type(args.loss_target) not in (int,float) or not math.isfinite(args.loss_target) or args.loss_target < 0):
            raise ValueError("loss_target must be null or a nonnegative number")
        if args.balance == "custom":
            if not isinstance(args.class_weights,list) or not args.class_weights or not all(type(w) in (int,float) and math.isfinite(w) and w>0 for w in args.class_weights):
                raise ValueError("custom balance requires positive class_weights in label_id order")
        elif args.class_weights is not None:
            raise ValueError("Use balance=custom to supply class_weights")
        for key in ("split_dir","output_dir","checkpoint_path","initial_model_path","teacher_scores_path"):
            value = getattr(args,key)
            if value is not None:
                setattr(args,key,(ROOT / value).resolve())
        return args
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))
