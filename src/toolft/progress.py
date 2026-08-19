from __future__ import annotations

import time
from typing import Any

try:
    from transformers import TrainerCallback
except ImportError:  # pragma: no cover - training env provides transformers
    class TrainerCallback:  # type: ignore[no-redef]
        pass

class TrainingProgressCallback(TrainerCallback):
    def __init__(self, label: str, heartbeat_seconds: int = 300) -> None:
        self.label = label
        self.heartbeat_seconds = heartbeat_seconds
        self._last_emit = 0.0
        self._start = 0.0

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._start = time.time()
        self._last_emit = self._start
        total = getattr(state, "max_steps", None)
        if total:
            print(f"[{self.label}] start: target_steps={total}", flush=True)
        else:
            print(f"[{self.label}] start", flush=True)
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        now = time.time()
        if now - self._last_emit < self.heartbeat_seconds:
            return control
        self._last_emit = now
        total = getattr(state, "max_steps", None) or 0
        step = getattr(state, "global_step", None) or 0
        epoch = getattr(state, "epoch", None)
        parts = [f"[{self.label}] step={step}"]
        if total:
            parts.append(f"total={total}")
            parts.append(f"pct={step / total:.1%}")
        if epoch is not None:
            parts.append(f"epoch={epoch:.2f}")
        elapsed = int(now - self._start)
        parts.append(f"elapsed={elapsed}s")
        print(" ".join(parts), flush=True)
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        elapsed = int(time.time() - self._start)
        print(f"[{self.label}] done elapsed={elapsed}s", flush=True)
        return control
