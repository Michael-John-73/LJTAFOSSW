"""First-order episodic training for one hybrid verifier on a cached CUDA bank."""

from __future__ import annotations

import time
from collections.abc import Callable

import torch
from torch.func import functional_call


STEPS, TASKS, SUPPORT, QUERY = 4000, 4, 8, 4
INNER_LR, OUTER_LR, ADAPTED_WEIGHT = 0.05, 0.001, 0.5
WARMUP = 3


def _batch(data, indices):
    return {key: value.index_select(0, indices) for key, value in data.items()}


def _grad(loss, params):
    # A task can lack examples for the auxiliary ratio head.
    weights = tuple(params.values())
    grads = torch.autograd.grad(loss, weights, allow_unused=True)
    return [torch.zeros_like(w) if g is None else g for w, g in zip(weights, grads)]


def _gradients(model, bank, truth, row):
    """Populate .grad on the original parameters. Each task starts from theta."""
    theta = dict(model.named_parameters())
    adapted_grad = [torch.zeros_like(p) for p in theta.values()]
    history = []
    for task in range(TASKS):
        support = row[task, :SUPPORT]
        loss_s = model(_batch(bank, support), _batch(truth, support)).mean()
        grad_s = _grad(loss_s, theta)
        # Cutting the inner graph gives FOMAML's first-order update.
        fast = {
            name: (param - INNER_LR * grad).detach().requires_grad_(True)
            for (name, param), grad in zip(theta.items(), grad_s)
        }
        query = row[task, SUPPORT:]
        args = (_batch(bank, query), _batch(truth, query))
        loss_q = functional_call(model, fast, args).mean()
        for acc, grad in zip(adapted_grad, _grad(loss_q, fast)):
            acc.add_(grad / TASKS)
        history.extend((loss_s.detach(), loss_q.detach()))

    # Reuse all 16 query examples at the original parameters.
    query = row[:, SUPPORT:].reshape(-1)
    direct = model(_batch(bank, query), _batch(truth, query)).mean()
    for param, adapted, grad in zip(theta.values(), adapted_grad, _grad(direct, theta)):
        param.grad = ADAPTED_WEIGHT * adapted + (1.0 - ADAPTED_WEIGHT) * grad
    return torch.stack([*history, direct.detach()])


def train(
    model: torch.nn.Module,
    bank: dict[str, torch.Tensor],
    truth: dict[str, torch.Tensor],
    schedule: torch.Tensor,
    progress: Callable[[int, int, float], None],
) -> dict:
    """Train one initialized model in place on its original 4,000-step schedule.

    We capture the gradient kernels only. AdamW and the schedule advance once
    per actual update, including the first three warmup updates.
    """
    device = schedule.device
    if device.type != "cuda" or schedule.dtype != torch.long:
        raise ValueError("A CUDA int64 schedule is required.")
    if tuple(schedule.shape) != (STEPS, TASKS, SUPPORT + QUERY):
        raise ValueError("Expected the saved schedule of shape (4000, 4, 12).")
    if any(t.device != device for d in (bank, truth) for t in d.values()):
        raise ValueError("The schedule, cached candidates and labels must share one GPU.")
    if any(p.device != device for p in model.parameters()):
        raise ValueError("Model and training data must share one GPU.")

    start = time.perf_counter()
    with torch.cuda.device(device), torch.enable_grad():
        model.train()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            optimizer = torch.optim.AdamW(model.parameters(), lr=OUTER_LR, capturable=True)
            row = torch.empty_like(schedule[0])
            graph = torch.cuda.CUDAGraph()
            losses = torch.empty((STEPS, 2 * TASKS + 1), device=device, dtype=torch.float32)
            last_report = 0
            for step in range(STEPS):
                row.copy_(schedule[step])
                if step < WARMUP:
                    optimizer.zero_grad(set_to_none=True)
                    values = _gradients(model, bank, truth, row)
                else:
                    if step == WARMUP:
                        optimizer.zero_grad(set_to_none=True)
                        with torch.cuda.graph(graph, stream=stream):
                            values = _gradients(model, bank, truth, row)
                    # Replays overwrite all captured gradients. Do not clear
                    # the .grad pointers between replays.
                    graph.replay()
                losses[step].copy_(values)
                optimizer.step()
                done = step + 1
                if done == WARMUP or done % 50 == 0 or done == STEPS:
                    if not torch.isfinite(losses[last_report:done]).all().item():
                        raise FloatingPointError(
                            f"Nonfinite support or query loss in updates {last_report + 1}-{done}."
                        )
                    final_loss = losses[step, -1].item()
                    progress(done, STEPS, final_loss)
                    last_report = done
            if not torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all().item():
                raise FloatingPointError("Nonfinite trained parameter.")
            optimizer.zero_grad(set_to_none=True)
        stream.synchronize()
        model.eval()

    return {
        "mode": "fomaml",
        "steps": STEPS,
        "tasks_per_step": TASKS,
        "support": SUPPORT,
        "query": QUERY,
        "inner_steps": 1,
        "inner_lr": INNER_LR,
        "outer_lr": OUTER_LR,
        "optimizer": "AdamW",
        "fomaml_adapted_weight": ADAPTED_WEIGHT,
        "cuda_graph_gradients": True,
        "warmup_steps_included": WARMUP,
        "final_loss": final_loss,
        "train_seconds": time.perf_counter() - start,
    }
