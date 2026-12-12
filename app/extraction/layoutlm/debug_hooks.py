"""Record training signals without changing tensors or gradients."""

import json
import math
from functools import partial
from types import TracebackType
from typing import Any, Self

import torch

from app.extraction.layoutlm.artifacts import LayoutLMArtifacts


class TrainingHookDebugger:
    """Capture selected activations, gradients, and optimizer updates for an epoch.

    Hooks monitor the classifier, word embeddings, and output projections in the
    first and last encoder layers. Weight snapshots exclude the large embedding
    table. Records are written as JSON Lines, including when training fails.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        artifacts: LayoutLMArtifacts,
        epoch: int,
        log_every: int = 25,
    ) -> None:
        """Select tensors to monitor without attaching hooks yet."""
        if log_every < 1:
            raise ValueError("log_every must be positive")
        self.model = model
        self.optimizer = optimizer
        self.artifacts = artifacts
        self.epoch = epoch
        self.log_every = log_every
        self.step = 0
        self.handles = []
        self.snapshots = {}
        self.stream = None
        self.parameters = dict(model.named_parameters())
        modules = dict(model.named_modules())
        layers = [
            name
            for name in modules
            if name.startswith("backbone.encoder.layer.") and name.count(".") == 3
        ]
        self.modules = [
            name
            for name in ("classifier", "backbone.embeddings.word_embeddings")
            if name in modules
        ]
        if layers:
            self.modules.extend(dict.fromkeys((layers[0], layers[-1])))
        projections = {f"{name}.output.dense.weight" for name in self.modules}
        self.monitored = [
            name
            for name in self.parameters
            if name.startswith("classifier.")
            or name == "backbone.embeddings.word_embeddings.weight"
            or name in projections
        ]

    @staticmethod
    def statistics(tensor: torch.Tensor) -> dict:
        """Return finite checks and norms without retaining the autograd graph."""
        value = tensor.detach().float()
        finite = bool(torch.isfinite(value).all())
        norm = float(value.norm()) if finite else None
        norm_finite = norm is not None and math.isfinite(norm)
        return {
            "finite": finite,
            "norm": norm if norm_finite else None,
            "norm_finite": norm_finite,
            "shape": list(value.shape),
        }

    def _should_record(self) -> bool:
        """Return whether the current step is sampled for hook statistics."""
        return self.step <= 1 or self.step % self.log_every == 0

    def record(self, event: str, **values: Any) -> None:
        """Append one event to the hook stream."""
        if self.stream is None:
            raise RuntimeError("Training debug hooks are not active")
        self.stream.write(
            json.dumps(
                {"epoch": self.epoch, "step": self.step, "event": event, **values},
                allow_nan=False,
            )
            + "\n"
        )

    def forward_start(self, module: torch.nn.Module, args: tuple) -> None:
        """Number training forwards within the current epoch."""
        self.step += 1

    def activation(
        self, name: str, module: torch.nn.Module, args: tuple, output: Any
    ) -> None:
        """Record tensor statistics without retaining the forward graph."""
        if not self._should_record():
            return
        value = output[0] if isinstance(output, tuple) else output
        if isinstance(value, torch.Tensor):
            self.record("activation", name=name, **self.statistics(value))

    def gradient(self, name: str, gradient: torch.Tensor) -> None:
        """Observe gradients before clipping without changing their values."""
        if not self._should_record():
            return
        self.record("gradient_before_clipping", name=name, **self.statistics(gradient))

    def before_step(
        self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        """Check optimizer gradients after clipping and snapshot selected weights."""
        if not self._should_record():
            return
        self.record(
            "optimizer",
            learning_rates=[group["lr"] for group in optimizer.param_groups],
        )
        for name in self.monitored:
            parameter = self.parameters[name]
            self.record(
                "gradient_after_clipping",
                name=name,
                requires_grad=parameter.requires_grad,
                missing=parameter.grad is None,
                **(
                    self.statistics(parameter.grad)
                    if parameter.grad is not None
                    else {}
                ),
            )
            if (
                parameter.requires_grad
                and name != "backbone.embeddings.word_embeddings.weight"
            ):
                self.snapshots[name] = parameter.detach().clone()

    def after_step(
        self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict
    ) -> None:
        """Measure optimizer updates and release the weight snapshots."""
        if not self.snapshots:
            return
        for name, before in self.snapshots.items():
            self.record(
                "weight_update",
                name=name,
                **self.statistics(self.parameters[name].detach() - before),
            )
        self.snapshots.clear()
        if self.stream is not None:
            self.stream.flush()

    def __enter__(self) -> Self:
        """Attach temporary hooks and append to the shared event stream."""
        self.artifacts.output_dir.mkdir(parents=True, exist_ok=True)
        optimizer_ids = {
            id(parameter)
            for group in self.optimizer.param_groups
            for parameter in group["params"]
        }
        audit = {
            "epoch": self.epoch,
            "monitored_parameters": self.monitored,
            "parameters": [
                {
                    "name": name,
                    "requires_grad": parameter.requires_grad,
                    "in_optimizer": id(parameter) in optimizer_ids,
                    "shape": list(parameter.shape),
                }
                for name, parameter in self.parameters.items()
            ],
        }
        audit_path = self.artifacts.output_dir / "parameter_audit.json"
        if not audit_path.exists():
            self.artifacts.write_json(audit_path, audit)
        initial = self.artifacts.read_json(audit_path)
        self.stream = (self.artifacts.output_dir / "training_hooks.jsonl").open(
            "a", encoding="utf-8"
        )
        try:
            if (
                initial["parameters"] != audit["parameters"]
                or initial["monitored_parameters"] != audit["monitored_parameters"]
            ):
                self.record("parameter_audit_change", **audit)
            self.handles.append(
                self.model.register_forward_pre_hook(self.forward_start)
            )
            modules = dict(self.model.named_modules())
            for name in self.modules:
                self.handles.append(
                    modules[name].register_forward_hook(partial(self.activation, name))
                )
            for name in self.monitored:
                if self.parameters[name].requires_grad:
                    self.handles.append(
                        self.parameters[name].register_hook(
                            partial(self.gradient, name)
                        )
                    )
            self.handles.append(self.optimizer.register_step_pre_hook(self.before_step))
            self.handles.append(self.optimizer.register_step_post_hook(self.after_step))
        except Exception:
            self.close()
            raise
        return self

    def close(self) -> None:
        """Remove all hooks and release snapshots on success or failure."""
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.snapshots.clear()
        if self.stream is not None:
            self.stream.close()

    def __exit__(
        self,
        error_type: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the event stream and propagate training errors."""
        self.close()
