"""Locally connected Diehl--Cook-style SNN implemented with SpikingJelly.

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
        reset = torch.as_tensor(self.v_reset, device=self.v.device, dtype=self.v.dtype)
        self.v = torch.where(spike, reset, self.v)
        self.refrac_count = torch.where(
            spike,
            torch.full_like(self.refrac_count, self.refractory_steps),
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


class LocalDiehlAndCookSJ(nn.Module):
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
        w_min: float = 0.0,
        w_max: float = 1.0,
        norm: Optional[float] = None,
        theta_plus: float = 0.05,
        tau: float = 100.0,
        tau_theta: float = 1e7,
        exc_threshold: float = -52.0,
        inh_threshold: float = -40.0,
        tau_trace: float = 20.0,
        significant_update_threshold: float = 0.01,
        failure_mode: str = "none",
        failure_after_updates: int = 1000,
    ) -> None:
        super().__init__()
        self.input_shape = tuple(map(int, input_shape))
        self.n_input = self.input_shape[0] * self.input_shape[1]
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.n_filters = int(n_filters)
        mask, patch_ids, patch_coordinates = build_local_mask(
            self.input_shape, self.kernel_size, self.stride, self.n_filters
        )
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
        self.w_min, self.w_max = float(w_min), float(w_max)
        # The Diehl--Cook default 0.1 per connected input gives 78.4 for 784.
        self.norm = float(norm if norm is not None else 0.1 * kernel_size * kernel_size)
        self.tau_trace = float(tau_trace)
        self.significant_update_threshold = float(significant_update_threshold)
        self.failure_mode = failure_mode.lower()
        self.failure_after_updates = int(failure_after_updates)
        if self.failure_mode not in ("none", "hrs", "lrs"):
            raise ValueError("failure_mode must be none, hrs or lrs")
        if self.failure_after_updates <= 0:
            raise ValueError("failure_after_updates must be positive")
        if not 0.0 < self.significant_update_threshold <= self.w_max - self.w_min:
            raise ValueError("significant_update_threshold must be positive and at most the weight range")
        self.register_buffer("connection_mask", mask)
        self.register_buffer("patch_ids", patch_ids)
        self.register_buffer("patch_coordinates", patch_coordinates)

        self.input_exc = layer.Linear(self.n_input, self.n_neurons, bias=False)
        with torch.no_grad():
            nn.init.uniform_(self.input_exc.weight, 0.0, 0.3)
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
        # Counts are stored in the same [postsynaptic neuron, input pixel]
        # layout as input_exc.weight. Only physical connections are counted.
        self.register_buffer(
            "significant_update_counts",
            torch.zeros(self.n_neurons, self.n_input, dtype=torch.int64),
        )
        # Stored in checkpoints so failures persist across training stages.
        self.register_buffer("failed_synapses", torch.zeros_like(mask, dtype=torch.bool))
        # Destination physical group/input slot -> original image pixel.
        self.register_buffer("input_routes", torch.arange(self.n_input).repeat(self.n_locations, 1))
        self._routing_active = False
        self.normalize_weights()

    @torch.no_grad()
    def set_input_routes(self, routes) -> None:
        routes = torch.as_tensor(routes, dtype=torch.long, device=self.input_routes.device)
        if routes.shape != self.input_routes.shape:
            raise ValueError(f"Expected routes {tuple(self.input_routes.shape)}, got {tuple(routes.shape)}")
        if (routes < 0).any() or (routes >= self.n_input).any():
            raise ValueError("Input routes contain invalid image-pixel indices")
        # Every destination field must receive exactly one complete source field.
        patch_pixels = [self.connection_mask[l * self.n_filters].nonzero().flatten()
                        for l in range(self.n_locations)]
        assigned = []
        for location, pixels in enumerate(patch_pixels):
            source = routes[location, pixels].sort().values
            matches = [l for l, candidates in enumerate(patch_pixels)
                       if torch.equal(source, candidates)]
            if len(matches) != 1:
                raise ValueError("Each field must receive a permutation of one complete source field")
            assigned.append(matches[0])
        if len(set(assigned)) != self.n_locations:
            raise ValueError("Source fields must be assigned one-to-one")
        self.input_routes.copy_(routes)
        self._routing_active = not torch.equal(routes, torch.arange(self.n_input, device=routes.device).expand_as(routes))
        self.reset_state()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Older checkpoints have identity routing.
        key = prefix + "input_routes"
        if key not in state_dict:
            state_dict[key] = torch.arange(self.n_input, device=self.input_routes.device).repeat(self.n_locations, 1)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._routing_active = not torch.equal(self.input_routes, torch.arange(self.n_input, device=self.input_routes.device).expand_as(self.input_routes))

    @property
    def n_physical_synapses(self) -> int:
        return int(self.connection_mask.sum().item())

    def _ensure_sequence_state(self, x: Tensor) -> None:
        batch = x.shape[0]
        if self.pre_trace.shape != (batch, self.n_input):
            self.pre_trace = x.new_zeros(batch, self.n_input)
            self.post_trace = x.new_zeros(batch, self.n_neurons)
            self.prev_exc = x.new_zeros(batch, self.n_neurons)
            self.prev_inh = x.new_zeros(batch, self.n_neurons)

    @torch.no_grad()
    def normalize_weights(self) -> None:
        w = self.input_exc.weight
        mask = self.connection_mask.to(w.dtype)
        active = self.connection_mask & ~self.failed_synapses
        active_float = active.to(w.dtype)
        # A failed device is fixed; only healthy devices may be rescaled.
        fixed_sum = (w * self.failed_synapses).sum(dim=1, keepdim=True)
        active_sum = (w * active_float).sum(dim=1, keepdim=True)
        target = (self.norm - fixed_sum).clamp_min(0)
        scale = torch.where(active_sum > 0, target / active_sum.clamp_min(1e-12),
                            torch.ones_like(active_sum))
        w.mul_(torch.where(active, scale.expand_as(w), torch.ones_like(w)))
        w.clamp_(self.w_min, self.w_max).mul_(mask)
        self.enforce_failures()

    @torch.no_grad()
    def enforce_failures(self) -> None:
        if self.failure_mode != "none":
            stuck_weight = self.w_min if self.failure_mode == "hrs" else self.w_max
            self.input_exc.weight.masked_fill_(self.failed_synapses, stuck_weight)

    @torch.no_grad()
    def stdp_step(self, x_spike: Tensor, exc_spike: Tensor) -> None:
        trace_decay = math.exp(-self.dt / self.tau_trace)
        self.pre_trace.mul_(trace_decay).add_(x_spike)
        self.post_trace.mul_(trace_decay).add_(exc_spike)
        if self._routing_active:
            # Route both spikes and traces identically; weights stay physical.
            routed_x = x_spike[:, self.input_routes]
            routed_trace = self.pre_trace[:, self.input_routes]
            post = self.post_trace.reshape(-1, self.n_locations, self.n_filters)
            spikes = exc_spike.reshape_as(post)
            depression = torch.einsum("blf,bli->blfi", post, routed_x).flatten(1, 2)
            potentiation = torch.einsum("blf,bli->blfi", spikes, routed_trace).flatten(1, 2)
        else:
            depression = torch.einsum("bi,bj->bij", self.post_trace, x_spike)
            potentiation = torch.einsum("bi,bj->bij", exc_spike, self.pre_trace)
        dw = (-self.nu_pre * depression + self.nu_post * potentiation).mean(dim=0)
        active = self.connection_mask & ~self.failed_synapses
        mask = active.to(dw.dtype)
        before = self.input_exc.weight.clone()
        self.input_exc.weight.add_(dw * mask)
        self.input_exc.weight.clamp_(self.w_min, self.w_max).mul_(mask)
        self.normalize_weights()
        # Measure the actual effective update, including normalization and
        # clipping, against an absolute weight-change threshold.
        significant = ((self.input_exc.weight - before).abs() >= self.significant_update_threshold) & active
        self.significant_update_counts.add_(significant)
        if self.failure_mode != "none":
            newly_failed = active & (self.significant_update_counts >= self.failure_after_updates)
            self.failed_synapses.logical_or_(newly_failed)
            self.enforce_failures()

    def single_step(self, x_spike: Tensor, *, learn: bool = False) -> Tuple[Tensor, Tensor]:
        x_spike = x_spike.to(dtype=self.input_exc.weight.dtype)
        self._ensure_sequence_state(x_spike)
        grouped_inh = self.prev_inh.view(
            x_spike.shape[0], self.n_locations, self.n_filters
        )
        inhibition = grouped_inh.sum(dim=2, keepdim=True) - grouped_inh
        if self._routing_active:
            routed_x = x_spike[:, self.input_routes]
            weights = self.input_exc.weight.reshape(self.n_locations, self.n_filters, self.n_input)
            input_current = torch.einsum("bli,lfi->blf", routed_x, weights).flatten(1)
        else:
            input_current = self.input_exc(x_spike)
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

    def forward(self, x: Tensor, *, learn: bool = False) -> Dict[str, Tensor]:
        squeeze_batch = x.ndim == 2
        if squeeze_batch:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[-1] != self.n_input:
            raise ValueError(f"Expected [T,B,{self.n_input}], got {tuple(x.shape)}")
        exc_steps, inh_steps = [], []
        for t in range(x.shape[0]):
            exc, inh = self.single_step(x[t], learn=learn)
            exc_steps.append(exc)
            inh_steps.append(inh)
        result = {"X": x, "Ae": torch.stack(exc_steps), "Ai": torch.stack(inh_steps)}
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

    @torch.no_grad()
    def reset_significant_update_counts(self) -> None:
        if self.failed_synapses.any():
            raise RuntimeError("Cannot clear stress counts while synapses have failed")
        self.significant_update_counts.zero_()


def poisson_encode(
    image: Tensor, time_steps: int, max_rate_hz: float = 63.75, dt_ms: float = 1.0
) -> Tensor:
    flat = image.flatten(1).clamp(0, 1)
    probability = (flat * max_rate_hz * dt_ms / 1000.0).clamp_max(1.0)
    return (torch.rand(time_steps, *flat.shape, device=flat.device) < probability).float()


if __name__ == "__main__":
    torch.manual_seed(0)
    net = LocalDiehlAndCookSJ(
        input_shape=(20, 20), kernel_size=12, stride=4, n_filters=10
    )
    images = torch.rand(2, 1, 20, 20)
    activity = net(poisson_encode(images, 20, 60.0), learn=True)
    print(net.n_locations, net.n_neurons, net.n_physical_synapses)
    print(activity["Ae"].shape)
