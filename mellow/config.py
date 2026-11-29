"""Model and training configuration presets (plan.md section 6)."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class GPTConfig:
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    vocab_size: int = 65  # Tiny Shakespeare, character level
    dropout: float = 0.0
    bias: bool = True

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )

    @property
    def head_size(self) -> int:
        return self.n_embd // self.n_head


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 64
    max_steps: int = 5000
    lr: float = 3e-4
    min_lr_ratio: float = 0.1  # cosine decays to lr * min_lr_ratio
    warmup_steps: int = 100
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_iters: int = 200
    seed: int = 1337


MODEL_PRESETS: dict[str, GPTConfig] = {
    "debug": GPTConfig(n_layer=2, n_head=2, n_embd=64, block_size=32),
    "small": GPTConfig(n_layer=4, n_head=4, n_embd=128, block_size=128, dropout=0.1),
    "base": GPTConfig(n_layer=6, n_head=6, n_embd=384, block_size=256, dropout=0.2),
}


def get_model_config(name: str, **overrides) -> GPTConfig:
    """Return a preset by name, optionally overriding fields (e.g. vocab_size)."""
    try:
        cfg = MODEL_PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown preset {name!r}; choose from {list(MODEL_PRESETS)}")
    return replace(cfg, **overrides)
