# STDP timing revision: 2026-10-02-past-traces
"""Locally connected Diehl--Cook SNN with a finite conductance floor.

Connected weights represent G/G_high and lie in [w_min, 1]. Set w_min
to G_low/G_high. Absent connections remain zero: they are not devices.
Weight-sum normalization and hard weight clipping are absent. STDP is
softly bounded: potentiation fades near w_max, depression near w_min.
An exponential update integrates both terms without overshooting the bounds.
This is a phenomenological learning rule, not a device switching model.

The input image is split into overlapping spatial receptive fields.  Every
location owns ``n_filters`` independent excitatory neurons; neurons viewing the
same location compete through local winner-take-all inhibition.  Only existing
input-to-excitatory synapses are plastic.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
from spikingjelly.activation_based import base, layer


def soft_clip_weights(
    weight: Tensor, potentiation: Tensor, depression: Tensor,
    w_min: float, w_max: float = 1.0,
) -> Tensor:
    """Bounded update for nonnegative LTP/LTD amplitudes and valid weights.

    Small-update limit:
      dw = LTP * (w_max-w)/(w_max-w_min)
         - LTD * (w-w_min)/(w_max-w_min).
    Integrate this linear equation exactly with amplitudes held constant
    over one learning step. The result is a convex combination of the
    current weight and an equilibrium within the bounds, even for large
    amplitudes. No weight clipping or synapse-sum normalization is used.
    """
    span = w_max - w_min
    if span == 0.0:
        return torch.full_like(weight, w_min)
    total = potentiation + depression
    denominator = torch.where(total > 0, total, torch.ones_like(total))
    equilibrium = w_min + span * (potentiation / denominator)
    fraction = -torch.expm1(-total / span)
    return (1.0 - fraction) * weight + fraction * equilibrium


def output_size(input_size: int, kernel_size: int, stride: int) -> int:
    if kernel_size <= 0 or stride <= 0:
        raise ValueError("kernel_size and stride must be positive")
    if kernel_size > input_size:
        raise ValueError("kernel_size cannot exceed input_size")
    return (input_size - kernel_size) // stride + 1


def build_local_mask(
    input_shape: Tuple[int, int], kernel_size: int, stride: int, n_filters: int
) -> Tuple[Tensor, Tensor, Tensor]:
    """Return ``mask[post, pre]``, patch ids and patch top-left coordinates."""
    height, width = map(int, input_shape)
    rows = output_size(height, kernel_size, stride)
    cols = output_size(width, kernel_size, stride)
    n_locations = rows * cols
    n_neurons = n_locations * n_filters
    mask = torch.zeros(n_neurons, height * width, dtype=torch.bool)
    patch_ids = torch.arange(n_locations).repeat_interleave(n_filters)
    coordinates = []
    location = 0
    for row in range(rows):
        top = row * stride
        for col in range(cols):
            left = col * stride
            coordinates.append((top, left))
            pixels = []
            for dy in range(kernel_size):
                start = (top + dy) * width + left
                pixels.extend(range(start, start + kernel_size))
            neuron_slice = slice(location * n_filters, (location + 1) * n_filters)
            mask[neuron_slice, pixels] = True
            location += 1
    return mask, patch_ids, torch.tensor(coordinates, dtype=torch.long)


class GroupedCurrentLIFNode(base.MemoryModule):
    """Current LIF with persistent adaptive thresholds and local WTA groups."""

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
        group_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if group_size is not None and size % group_size != 0:
            raise ValueError("size must be divisible by group_size")
        self.size = int(size)
        self.dt = float(dt)
        self.tau = float(tau)
        self.v_rest = float(v_rest)
        self.v_reset = float(v_reset)
        self.v_threshold = float(v_threshold)
        self.refractory_steps = int(math.ceil(refractory_ms / dt))
        self.adaptive = bool(adaptive)
        self.theta_plus = float(theta_plus)
        self.tau_theta = float(tau_theta)
        self.group_size = group_size
        self.register_memory("v", None)
        self.register_memory("refrac_count", None)
        self.register_memory("spike", None)
        self.register_buffer("theta", torch.zeros(size))

    def _ensure_state(self, x: Tensor) -> None:
        if self.v is None or self.v.shape != x.shape:
            self.v = torch.full_like(x, self.v_rest)
            self.refrac_count = torch.zeros_like(x, dtype=torch.long)
            self.spike = torch.zeros_like(x)

    def _local_winners(self, spike: Tensor) -> Tensor:
        if self.group_size is None or not spike.any():
            return spike
        batch = spike.shape[0]
        groups = self.size // self.group_size
        grouped_spike = spike.view(batch, groups, self.group_size)
        grouped_v = self.v.view(batch, groups, self.group_size)
        candidates = grouped_v.masked_fill(~grouped_spike, -torch.inf)
        winners = candidates.argmax(dim=2, keepdim=True)
        one_winner = torch.zeros_like(grouped_spike)
        one_winner.scatter_(2, winners, True)
        any_candidate = grouped_spike.any(dim=2, keepdim=True)
        return (grouped_spike & one_winner & any_candidate).view_as(spike)

    def forward(self, current: Tensor) -> Tensor:
        if current.ndim != 2 or current.shape[1] != self.size:
            raise ValueError(f"Expected [B, {self.size}], got {tuple(current.shape)}")
        self._ensure_state(current)
        active = self.refrac_count <= 0
        decay = math.exp(-self.dt / self.tau)
        candidate_v = self.v_rest + (self.v - self.v_rest) * decay + current
        self.v = torch.where(active, candidate_v, self.v)
        if self.adaptive:
            self.theta.mul_(math.exp(-self.dt / self.tau_theta))
            threshold = self.v_threshold + self.theta.unsqueeze(0)
        else:
            threshold = self.v_threshold
        spike = self._local_winners(active & (self.v >= threshold))
        self.spike = spike.to(current.dtype)
        self.v = torch.where(spike, self.v_reset, self.v)
        self.refrac_count = torch.where(
            spike,
            self.refractory_steps,
            torch.clamp(self.refrac_count - 1, min=0),
        )
        if self.adaptive:
            self.theta.add_(self.theta_plus * self.spike.sum(dim=0))
        return self.spike

    def reset(self) -> None:
        self.v = self.refrac_count = self.spike = None

    @torch.no_grad()
    def reset_adaptation(self) -> None:
        self.theta.zero_()


class LocalDiehlAndCookConductanceSJ(nn.Module):
    """Two-layer locally connected STDP SNN with competition per input patch."""

    def __init__(
        self,
        input_shape: Tuple[int, int] = (20, 20),
        *,
        kernel_size: int = 12,
        stride: int = 4,
        n_filters: int = 100,
        exc: float = 22.5,
        local_inh: float = 17.5,
        dt: float = 1.0,
        nu: Tuple[float, float] = (1e-4, 1e-2),
        w_min: float = 0.01,
        w_max: float = 1.0,
        theta_plus: float = 0.05,
        tau: float = 100.0,
        tau_theta: float = 1e7,
        exc_threshold: float = -52.0,
        inh_threshold: float = -40.0,
        tau_trace: float = 20.0,
        significant_update_threshold: float = 0.01,
        failure_mode: str = "none",
        failure_after_updates: int = 1000,
        connectivity: str = "local",
    ) -> None:
        super().__init__()
        self.input_shape = tuple(map(int, input_shape))
        self.n_input = self.input_shape[0] * self.input_shape[1]
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.n_filters = int(n_filters)
        self.architecture = connectivity
        if connectivity == "diehl_cook":
            if self.n_filters <= 0 or min(self.input_shape) <= 0:
                raise ValueError("Input dimensions and hidden neuron count must be positive")
            mask = torch.ones(self.n_filters, self.n_input, dtype=torch.bool)
            patch_ids = torch.zeros(self.n_filters, dtype=torch.long)
            patch_coordinates = torch.zeros((1, 2), dtype=torch.long)
        elif connectivity == "local":
            mask, patch_ids, patch_coordinates = build_local_mask(
                self.input_shape, self.kernel_size, self.stride, self.n_filters
            )
        else:
            raise ValueError("connectivity must be local or diehl_cook")
        self.n_locations = int(patch_coordinates.shape[0])
        self.n_neurons = self.n_locations * self.n_filters
        self.dt = float(dt)
        self.tau = float(tau)
        self.tau_theta = float(tau_theta)
        if self.tau <= 0.0:
            raise ValueError("tau must be positive")
        if self.tau_theta <= 0.0:
            raise ValueError("tau_theta must be positive")
        self.nu_pre, self.nu_post = map(float, nu)
        if any(not math.isfinite(value) or value < 0 for value in (self.nu_pre, self.nu_post)):
            raise ValueError("STDP learning rates must be finite and non-negative")
        self.w_min, self.w_max = float(w_min), float(w_max)
        if not math.isfinite(self.w_min) or not 0.0 <= self.w_min <= 1.0:
            raise ValueError("w_min must be finite and between 0 and 1 (G_low/G_high)")
        if self.w_max != 1.0:
            raise ValueError("w_max must be 1: weights are normalized conductance G/G_high")
        self.tau_trace = float(tau_trace)
        if not math.isfinite(significant_update_threshold) or significant_update_threshold <= 0:
            raise ValueError("significant_update_threshold must be finite and positive")
        if failure_mode not in ("none", "lrs", "hrs", "mrs"):
            raise ValueError("failure_mode must be none, lrs, hrs or mrs")
        if failure_after_updates <= 0 or int(failure_after_updates) != failure_after_updates:
            raise ValueError("failure_after_updates must be a positive integer")
        self.significant_update_threshold = float(significant_update_threshold)
        self.failure_mode = failure_mode
        self.failure_after_updates = int(failure_after_updates)
        if not math.isfinite(self.tau_trace) or self.tau_trace <= 0:
            raise ValueError("tau_trace must be finite and positive")
        self.register_buffer("connection_mask", mask)
        # Constant receptive-field indices; not stored in checkpoints.
        self.register_buffer(
            "connected_input_indices",
            mask.nonzero(as_tuple=False)[:, 1].reshape(self.n_neurons, -1),
            persistent=False,
        )
        self.register_buffer("patch_ids", patch_ids)
        self.register_buffer("patch_coordinates", patch_coordinates)
        self.register_buffer("significant_update_counts", torch.zeros_like(mask, dtype=torch.int64))
        self.register_buffer("failed_synapses", torch.zeros_like(mask))
        self.register_buffer("cumulative_absolute_changes", torch.zeros_like(mask, dtype=torch.float64))
        self.register_buffer("input_routes", self.connected_input_indices.clone())
        self._identity_routes = True
        self.register_load_state_dict_post_hook(self._refresh_routes_after_load)

        self.input_exc = layer.Linear(self.n_input, self.n_neurons, bias=False)
        with torch.no_grad():
            # Independent initialization; expected weight is min + 0.1*span.
            # No per-neuron rescaling is performed, including at startup.
            nn.init.uniform_(self.input_exc.weight, self.w_min,
                             self.w_min + 0.2 * (self.w_max - self.w_min))
            self.input_exc.weight.mul_(self.connection_mask)
        self.input_exc.weight.requires_grad_(False)

        # Store fixed connection strengths as scalars instead of allocating two
        # dense N x N matrices. The equivalent connections are Ae_i -> Ai_i
        # and Ai_i -> every Ae_j in the same patch except Ae_i.
        self.exc_strength = float(exc)
        self.local_inh_strength = float(local_inh)

        self.exc_neurons = GroupedCurrentLIFNode(
            self.n_neurons, dt=dt, tau=self.tau, v_rest=-65.0, v_reset=-60.0,
            v_threshold=exc_threshold, refractory_ms=5.0, adaptive=True,
            theta_plus=theta_plus, tau_theta=self.tau_theta, group_size=n_filters,
        )
        self.inh_neurons = GroupedCurrentLIFNode(
            self.n_neurons, dt=dt, tau=10.0, v_rest=-60.0, v_reset=-45.0,
            v_threshold=inh_threshold, refractory_ms=2.0,
        )
        self.register_buffer("pre_trace", torch.empty(0), persistent=False)
        self.register_buffer("post_trace", torch.empty(0), persistent=False)
        self.register_buffer("prev_exc", torch.empty(0), persistent=False)
        self.register_buffer("prev_inh", torch.empty(0), persistent=False)

    @property
    def n_physical_synapses(self) -> int:
        return int(self.connection_mask.sum().item())

    @torch.no_grad()
    def set_input_routes(self, routes: Tensor) -> None:
        """Assign source pixels to physical RF slots without moving device wear.

        Accept [locations, slots_per_neuron] or [neurons, slots_per_neuron].
        Fully connected rows must each contain every input exactly once.
        Assignment, testing and STDP all use the same routes.
        """
        routes = torch.as_tensor(routes, dtype=torch.long, device=self.input_routes.device)
        if routes.shape == (self.n_locations, self.input_routes.shape[1]):
            routes = routes.repeat_interleave(self.n_filters, dim=0)
        if routes.shape != self.input_routes.shape:
            raise ValueError(f"Expected routes {tuple(self.input_routes.shape)}, got {tuple(routes.shape)}")
        if bool(((routes < 0) | (routes >= self.n_input)).any()):
            raise ValueError("Input routes contain an invalid source pixel")
        if self.architecture == "diehl_cook":
            expected = torch.arange(self.n_input, device=routes.device).expand_as(routes)
            if not torch.equal(routes.sort(dim=1).values, expected):
                raise ValueError("Fully connected routes must be a permutation of all inputs per neuron")
        self.input_routes.copy_(routes)
        self._identity_routes = torch.equal(self.input_routes, self.connected_input_indices)
        self.reset_state()

    def _refresh_routes_after_load(self, module, incompatible_keys) -> None:
        self._identity_routes = torch.equal(self.input_routes, self.connected_input_indices)
        self.enforce_failures()

    @property
    def failure_weight(self) -> float:
        """Stuck weight in conductance units; MRS is the arithmetic weight midpoint."""
        if self.failure_mode == "lrs":
            return self.w_max
        if self.failure_mode == "hrs":
            return self.w_min
        if self.failure_mode == "mrs":
            return (self.w_min + self.w_max) / 2.0
        raise ValueError("No stuck weight for failure_mode='none'")

    @torch.no_grad()
    def enforce_failures(self) -> None:
        """Restore permanent physical stuck conductances after a load/edit."""
        if self.failure_mode != "none":
            value = self.failure_weight
            self.input_exc.weight.masked_fill_(self.failed_synapses & self.connection_mask, value)

    def _ensure_sequence_state(self, x: Tensor) -> None:
        batch = x.shape[0]
        if self.pre_trace.shape != (batch, self.n_input):
            self.pre_trace = x.new_zeros(batch, self.n_input)
            self.post_trace = x.new_zeros(batch, self.n_neurons)
            self.prev_exc = x.new_zeros(batch, self.n_neurons)
            self.prev_inh = x.new_zeros(batch, self.n_neurons)

    @torch.no_grad()
    def stdp_step(self, x_spike: Tensor, exc_spike: Tensor) -> None:
        trace_decay = math.exp(-self.dt / self.tau_trace)
        # Pair current spikes only with strictly earlier spikes.
        self.pre_trace.mul_(trace_decay)
        self.post_trace.mul_(trace_decay)
        try:
            # Depression still applies on input spikes after an output spike,
            # even if no output neuron fires on this particular timestep.
            if self.w_min == self.w_max:
                return
            has_input = bool(x_spike.any())
            active_rows = exc_spike.any(dim=0)
            if has_input:
                active_rows = active_rows | self.post_trace.any(dim=0)
            rows = active_rows.nonzero(as_tuple=False).flatten()
            if rows.numel() == 0:
                return
            inputs = self.connected_input_indices[rows]
            sources = self.input_routes[rows]
            if x_spike.shape[0] == 1:
                # Assignment/training use batch size one; avoid batch outer products.
                ltp = self.nu_post * exc_spike[0, rows, None] * self.pre_trace[0, sources]
                ltd = self.nu_pre * self.post_trace[0, rows, None] * x_spike[0, sources]
            else:
                ltp = self.nu_post * torch.einsum(
                    "br,brk->rk", exc_spike[:, rows], self.pre_trace[:, sources]
                ) / x_spike.shape[0]
                ltd = self.nu_pre * torch.einsum(
                    "br,brk->rk", self.post_trace[:, rows], x_spike[:, sources]
                ) / x_spike.shape[0]
            # Evaluate the expensive soft bound only where an update is nonzero.
            healthy = ~self.failed_synapses[rows[:, None], inputs]
            local_rows, local_inputs = (((ltp + ltd) > 0) & healthy).nonzero(as_tuple=True)
            if local_rows.numel() == 0:
                return
            post = rows[local_rows]
            pre = inputs[local_rows, local_inputs]
            w = self.input_exc.weight
            old = w[post, pre]
            updated = soft_clip_weights(
                old, ltp[local_rows, local_inputs],
                ltd[local_rows, local_inputs], self.w_min, self.w_max,
            )
            change = (updated - old).abs()
            self.cumulative_absolute_changes[post, pre] += change.to(torch.float64)
            self.significant_update_counts[post, pre] += (
                change >= self.significant_update_threshold).to(torch.int64)
            w[post, pre] = updated
            if self.failure_mode != "none":
                failed = self.significant_update_counts[post, pre] >= self.failure_after_updates
                self.failed_synapses[post[failed], pre[failed]] = True
                w[post[failed], pre[failed]] = self.failure_weight
        finally:
            # Advance traces even when an early return skips weight updates.
            self.pre_trace.add_(x_spike)
            self.post_trace.add_(exc_spike)

    def single_step(self, x_spike: Tensor, *, learn: bool = False) -> Tuple[Tensor, Tensor]:
        x_spike = x_spike.to(dtype=self.input_exc.weight.dtype)
        self._ensure_sequence_state(x_spike)
        grouped_inh = self.prev_inh.view(
            x_spike.shape[0], self.n_locations, self.n_filters
        )
        inhibition = grouped_inh.sum(dim=2, keepdim=True) - grouped_inh
        # Sparse physical RF slots support field/pixel routing, including overlaps.
        if self._identity_routes:
            input_current = self.input_exc(x_spike)
        else:
            weights = self.input_exc.weight.gather(1, self.connected_input_indices)
            input_current = (x_spike[:, self.input_routes] * weights.unsqueeze(0)).sum(dim=-1)
        exc_current = input_current - self.local_inh_strength * inhibition.flatten(1)
        inh_current = self.exc_strength * self.prev_exc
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

    def forward(
        self, x: Tensor, *, learn: bool = False, record_inh: bool = True,
    ) -> Dict[str, Tensor]:
        """Run every timestep; optionally omit the unused inhibitory recording.

        Inhibitory neurons still run and influence the excitatory neurons.
        record_inh controls only whether the Ai history is collected/returned.
        """
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[-1] != self.n_input:
            raise ValueError(f"Expected [T,B,{self.n_input}], got {tuple(x.shape)}")
        exc_steps, inh_steps = [], []
        for t in range(x.shape[0]):
            exc, inh = self.single_step(x[t], learn=learn)
            exc_steps.append(exc)
            if record_inh:
                inh_steps.append(inh)
        result = {"X": x, "Ae": torch.stack(exc_steps)}
        if record_inh:
            result["Ai"] = torch.stack(inh_steps)
        if squeeze_batch:
            result = {key: value.squeeze(1) for key, value in result.items()}
        return result

    def reset_state(self) -> None:
        self.exc_neurons.reset()
        self.inh_neurons.reset()
        device, dtype = self.input_exc.weight.device, self.input_exc.weight.dtype
        self.pre_trace = torch.empty(0, device=device, dtype=dtype)
        self.post_trace = torch.empty(0, device=device, dtype=dtype)
        self.prev_exc = torch.empty(0, device=device, dtype=dtype)
        self.prev_inh = torch.empty(0, device=device, dtype=dtype)

    @torch.no_grad()
    def reset_adaptation(self) -> None:
        self.exc_neurons.reset_adaptation()


class DiehlAndCookConductanceSJ(LocalDiehlAndCookConductanceSJ):
    """Fully connected variant sharing the local model's exact learning/dynamics.

    All hidden neurons compete in one WTA/inhibitory group. No neuron-level
    normalization is introduced. Physical devices remain indexed [post, slot].
    """

    def __init__(self, input_shape=(20, 20), *, n_hidden=400, **kwargs):
        if isinstance(n_hidden, bool) or int(n_hidden) != n_hidden or n_hidden <= 0:
            raise ValueError("n_hidden must be a positive integer")
        super().__init__(input_shape=input_shape, kernel_size=input_shape[0],
                         stride=1, n_filters=int(n_hidden),
                         connectivity="diehl_cook", **kwargs)
        self.n_hidden = self.n_neurons


def poisson_encode(
    image: Tensor, time_steps: int, max_rate_hz: float = 63.75, dt_ms: float = 1.0
) -> Tensor:
    flat = image.flatten(1).clamp(0, 1)
    probability = (flat * max_rate_hz * dt_ms / 1000.0).clamp_max(1.0)
    return (torch.rand(time_steps, *flat.shape, device=flat.device) < probability).float()


if __name__ == "__main__":
    torch.manual_seed(0)
    net = LocalDiehlAndCookConductanceSJ(
        input_shape=(20, 20), kernel_size=12, stride=4, n_filters=10
    )
    images = torch.rand(2, 1, 20, 20)
    activity = net(poisson_encode(images, 20, 60.0), learn=True)
    print(net.n_locations, net.n_neurons, net.n_physical_synapses)
    print(activity["Ae"].shape)
