"""SpikingJelly-native reproduction of BindsNET's DiehlAndCook2015 model.

The model is intentionally separate from any dataset/training loop.  Feed it a
time-major binary spike tensor ``[T, B, n_input]`` and call ``reset_state()``
between samples (or batches).  The learned input weights and adaptive threshold
offsets are preserved by ``reset_state()``.

Tested interface target: SpikingJelly ``activation_based`` API.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from spikingjelly.activation_based import base, layer


class CurrentLIFNode(base.MemoryModule):
    """Current-based LIF with BindsNET-style physical voltage parameters.

    This small SpikingJelly ``MemoryModule`` extension is needed because the
    stock LIFNode has a scalar threshold, whereas Diehl-Cook uses a persistent
    per-neuron adaptive threshold offset on the excitatory population.
    """

    def __init__(
        self,
        size: int,
        *,
        dt: float,
        tau: float,
        v_rest: float,
        v_reset: float,
        v_threshold: float,
        refractory_ms: float,
        adaptive: bool = False,
        theta_plus: float = 0.05,
        tau_theta: float = 1e7,
        winner_take_all: bool = False,
    ) -> None:
        super().__init__()
        self.size = size
        self.dt = float(dt)
        self.tau = float(tau)
        self.v_rest = float(v_rest)
        self.v_reset = float(v_reset)
        self.v_threshold = float(v_threshold)
        self.refractory_steps = int(math.ceil(refractory_ms / dt))
        self.adaptive = adaptive
        self.theta_plus = float(theta_plus)
        self.tau_theta = float(tau_theta)
        self.winner_take_all = winner_take_all

        # None gives lazy batch/device/dtype initialization on the first input.
        self.register_memory("v", None)
        self.register_memory("refrac_count", None)
        self.register_memory("spike", None)

        # Theta is learned homeostatic state, not ordinary sample state.  It is
        # a buffer so it is included in state_dict and moved by model.to(...).
        self.register_buffer("theta", torch.zeros(size))

    def _ensure_state(self, x: Tensor) -> None:
        shape = x.shape
        if self.v is None or self.v.shape != shape:
            self.v = torch.full_like(x, self.v_rest)
            self.refrac_count = torch.zeros_like(x, dtype=torch.long)
            self.spike = torch.zeros_like(x)

    def forward(self, current: Tensor) -> Tensor:
        if current.ndim != 2 or current.shape[1] != self.size:
            raise ValueError(
                f"Expected current [B, {self.size}], got {tuple(current.shape)}"
            )
        self._ensure_state(current)

        # BindsNET uses exact exponential decay toward rest, then adds current.
        decay = math.exp(-self.dt / self.tau)
        active = self.refrac_count <= 0
        candidate_v = self.v_rest + (self.v - self.v_rest) * decay + current
        self.v = torch.where(active, candidate_v, self.v)

        if self.adaptive:
            self.theta.mul_(math.exp(-self.dt / self.tau_theta))
            threshold = self.v_threshold + self.theta.unsqueeze(0)
        else:
            threshold = self.v_threshold

        spike = active & (self.v >= threshold)

        # BindsNET's DiehlAndCookNodes permits at most one excitatory winner per
        # batch element and time step.
        if self.winner_take_all and spike.any():
            masked_v = self.v.masked_fill(~spike, -torch.inf)
            winner = masked_v.argmax(dim=1, keepdim=True)
            one_winner = torch.zeros_like(spike)
            one_winner.scatter_(1, winner, True)
            spike = spike & one_winner

        self.spike = spike.to(current.dtype)
        self.v = torch.where(spike, torch.as_tensor(self.v_reset, device=self.v.device), self.v)
        self.refrac_count = torch.where(
            spike,
            torch.full_like(self.refrac_count, self.refractory_steps),
            torch.clamp(self.refrac_count - 1, min=0),
        )
        if self.adaptive:
            self.theta.add_(self.theta_plus * self.spike.sum(dim=0))
        return self.spike

    def reset(self) -> None:
        """Clear sample dynamics while deliberately preserving ``theta``."""
        self.v = None
        self.refrac_count = None
        self.spike = None

    @torch.no_grad()
    def reset_adaptation(self) -> None:
        self.theta.zero_()


class DiehlAndCook2015SJ(nn.Module):
    """SpikingJelly implementation matching BindsNET ``DiehlAndCook2015``.

    Topology: X -> Ae (plastic), Ae -> Ai (one-to-one), and Ai -> Ae
    (all-to-all except the matching neuron). Only X -> Ae is plastic.
    """

    def __init__(
        self,
        n_input: int,
        n_neurons: int = 100,
        *,
        exc: float = 22.5,
        inh: float = 17.5,
        dt: float = 1.0,
        nu: Tuple[float, float] = (1e-4, 1e-2),
        w_min: float = 0.0,
        w_max: float = 1.0,
        norm: float = 78.4,
        theta_plus: float = 0.05,
        tau_theta: float = 1e7,
        exc_threshold: float = -52.0,
        inh_threshold: float = -40.0,
        tau_trace: float = 20.0,
        significant_update_threshold: float = 0.01,
    ) -> None:
        super().__init__()
        self.n_input = int(n_input)
        self.n_neurons = int(n_neurons)
        self.dt = float(dt)
        self.nu_pre, self.nu_post = map(float, nu)
        self.w_min = float(w_min)
        self.w_max = float(w_max)
        self.norm = float(norm)
        self.tau_trace = float(tau_trace)
        self.significant_update_threshold = float(significant_update_threshold)
        if not 0.0 <= self.significant_update_threshold <= 1.0:
            raise ValueError("significant_update_threshold must be between 0 and 1")

        self.input_exc = layer.Linear(n_input, n_neurons, bias=False)
        nn.init.uniform_(self.input_exc.weight, 0.0, 0.3)
        self.input_exc.weight.requires_grad_(False)

        self.exc_inh = layer.Linear(n_neurons, n_neurons, bias=False)
        self.inh_exc = layer.Linear(n_neurons, n_neurons, bias=False)
        with torch.no_grad():
            self.exc_inh.weight.copy_(exc * torch.eye(n_neurons))
            self.inh_exc.weight.copy_(
                -inh * (torch.ones(n_neurons, n_neurons) - torch.eye(n_neurons))
            )
        self.exc_inh.weight.requires_grad_(False)
        self.inh_exc.weight.requires_grad_(False)

        self.exc_neurons = CurrentLIFNode(
            n_neurons, dt=dt, tau=100.0, v_rest=-65.0, v_reset=-60.0,
            v_threshold=exc_threshold, refractory_ms=5.0, adaptive=True,
            theta_plus=theta_plus, tau_theta=tau_theta, winner_take_all=True,
        )
        self.inh_neurons = CurrentLIFNode(
            n_neurons, dt=dt, tau=10.0, v_rest=-60.0, v_reset=-45.0,
            v_threshold=inh_threshold, refractory_ms=2.0,
        )

        self.register_buffer("pre_trace", torch.empty(0), persistent=False)
        self.register_buffer("post_trace", torch.empty(0), persistent=False)
        self.register_buffer("prev_exc", torch.empty(0), persistent=False)
        self.register_buffer("prev_inh", torch.empty(0), persistent=False)
        # One cumulative counter per plastic X -> Ae synapse. This persistent
        # buffer is included in state_dict and therefore in checkpoints.
        self.register_buffer(
            "significant_update_counts",
            torch.zeros(n_neurons, n_input, dtype=torch.long),
        )
        self.normalize_weights()

    def _ensure_sequence_state(self, x: Tensor) -> None:
        batch = x.shape[0]
        if self.pre_trace.shape != (batch, self.n_input):
            self.pre_trace = x.new_zeros(batch, self.n_input)
            self.post_trace = x.new_zeros(batch, self.n_neurons)
            self.prev_exc = x.new_zeros(batch, self.n_neurons)
            self.prev_inh = x.new_zeros(batch, self.n_neurons)

    @torch.no_grad()
    def normalize_weights(self) -> None:
        """Set each excitatory neuron's incoming-weight sum to ``norm``."""
        w = self.input_exc.weight
        scale = self.norm / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        w.mul_(scale).clamp_(self.w_min, self.w_max)

    @torch.no_grad()
    def stdp_step(self, x_spike: Tensor, exc_spike: Tensor) -> None:
        """BindsNET PostPre pair-STDP, averaged across the batch."""
        trace_decay = math.exp(-self.dt / self.tau_trace)
        self.pre_trace.mul_(trace_decay).add_(x_spike)
        self.post_trace.mul_(trace_decay).add_(exc_spike)

        # Linear weights are [post, pre]. These two outer products implement
        # pre-event depression and post-event potentiation respectively.
        depression = torch.einsum("bi,bj->bij", self.post_trace, x_spike)
        potentiation = torch.einsum("bi,bj->bij", exc_spike, self.pre_trace)
        dw = -self.nu_pre * depression + self.nu_post * potentiation
        weight_before = self.input_exc.weight.clone()
        self.input_exc.weight.add_(dw.mean(dim=0))
        self.input_exc.weight.clamp_(self.w_min, self.w_max)
        self.normalize_weights()

        # Count changes relative to the complete allowed weight range. Taking
        # the snapshot before add/clamp/normalization measures the actual final
        # change experienced by every physical synapse during this STDP step.
        weight_range = self.w_max - self.w_min
        if weight_range <= 0.0:
            raise RuntimeError("w_max must be greater than w_min")
        relative_change = (
            (self.input_exc.weight - weight_before).abs() / weight_range
        ).clamp_(0.0, 1.0)
        self.significant_update_counts.add_(
            relative_change.gt(self.significant_update_threshold)
        )

    @torch.no_grad()
    def reset_significant_update_counts(self) -> None:
        """Clear the cumulative per-synapse significant-update counters."""
        self.significant_update_counts.zero_()

    def single_step(self, x_spike: Tensor, *, learn: bool = False) -> Tuple[Tensor, Tensor]:
        """Advance one millisecond-like step; input shape is ``[B, n_input]``."""
        x_spike = x_spike.to(dtype=self.input_exc.weight.dtype)
        self._ensure_sequence_state(x_spike)

        # Fixed connections use previous-step spikes, matching BindsNET's
        # synchronous network update rather than instantaneous feedback.
        exc_current = self.input_exc(x_spike) + self.inh_exc(self.prev_inh)
        inh_current = self.exc_inh(self.prev_exc)
        exc_spike = self.exc_neurons(exc_current)
        inh_spike = self.inh_neurons(inh_current)

        if learn:
            self.stdp_step(x_spike, exc_spike)
        else:
            decay = math.exp(-self.dt / self.tau_trace)
            self.pre_trace.mul_(decay).add_(x_spike)
            self.post_trace.mul_(decay).add_(exc_spike)

        self.prev_exc = exc_spike.detach()
        self.prev_inh = inh_spike.detach()
        return exc_spike, inh_spike

    def forward(self, x: Tensor, *, learn: bool = False) -> Dict[str, Tensor]:
        """Run time-major spikes ``[T,B,n_input]`` (or ``[T,n_input]``)."""
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[-1] != self.n_input:
            raise ValueError(f"Expected [T,B,{self.n_input}], got {tuple(x.shape)}")

        exc_steps, inh_steps = [], []
        for t in range(x.shape[0]):
            se, si = self.single_step(x[t], learn=learn)
            exc_steps.append(se)
            inh_steps.append(si)
        result = {"X": x, "Ae": torch.stack(exc_steps), "Ai": torch.stack(inh_steps)}
        if squeeze_batch:
            result = {name: value.squeeze(1) for name, value in result.items()}
        return result

    def reset_state(self) -> None:
        """Reset voltages, refractory counters, traces and delayed spikes."""
        self.exc_neurons.reset()
        self.inh_neurons.reset()
        device = self.input_exc.weight.device
        dtype = self.input_exc.weight.dtype
        self.pre_trace = torch.empty(0, device=device, dtype=dtype)
        self.post_trace = torch.empty(0, device=device, dtype=dtype)
        self.prev_exc = torch.empty(0, device=device, dtype=dtype)
        self.prev_inh = torch.empty(0, device=device, dtype=dtype)

    @torch.no_grad()
    def reset_adaptation(self) -> None:
        self.exc_neurons.reset_adaptation()


def poisson_encode(image: Tensor, time_steps: int, max_rate_hz: float = 63.75, dt_ms: float = 1.0) -> Tensor:
    """Encode normalized images ``[B,...]`` into time-major Bernoulli spikes."""
    flat = image.flatten(1).clamp(0, 1)
    probability = (flat * max_rate_hz * dt_ms / 1000.0).clamp_max(1.0)
    return (torch.rand(time_steps, *flat.shape, device=flat.device) < probability).float()


if __name__ == "__main__":
    # Minimal smoke example; replace images with a DataLoader batch.
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DiehlAndCook2015SJ(n_input=28 * 28, n_neurons=100).to(device)
    images = torch.rand(4, 1, 28, 28, device=device)
    encoded = poisson_encode(images, time_steps=350)
    activity = net(encoded, learn=True)
    print("Excitatory spike counts:", activity["Ae"].sum(dim=(0, 2)).tolist())
    net.reset_state()  # theta and weights remain learned
