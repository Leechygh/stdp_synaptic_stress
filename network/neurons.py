"""
neurons.py

Wrappers around SpikingJelly neuron models.

Version 0:
- Standard LIF neurons, with a hard V_min clamp (see below)
- No custom membrane equations otherwise
- No refractory implementation
- No adaptation

adapted from Lucas DORIGO KHATER's spkjelly_pcl repo
"""

import torch

from spikingjelly.activation_based import neuron
from spikingjelly.activation_based import surrogate

V_MIN = -20.0  # Table 2, both layers


class VClampedLIFNode(neuron.LIFNode):
    # LIFNode with a hard floor on the membrane potential (Table 2's
    # Vmin), applied after charging and before the threshold comparison.

    def neuronal_charge(self, x):
        super().neuronal_charge(x)
        self.v = torch.clamp(self.v, min=V_MIN)


class SimpleNeuron(VClampedLIFNode):
    # LIF neuron used in the Simple layer.

    def __init__(self, threshold: float = 10.0):

        super().__init__(
            tau=18.0,
            v_threshold=threshold,
            v_reset=0.0,
            decay_input=False,
            surrogate_function=surrogate.ATan(),
            detach_reset=False,
            step_mode='s'
        )


class ComplexNeuron(VClampedLIFNode):
    # LIF neuron used in the Complex layer.

    def __init__(self, threshold: float = 3.0):

        super().__init__(
            tau=50.0,
            v_threshold=threshold,
            v_reset=0.0,
            decay_input=False,
            surrogate_function=surrogate.ATan(),
            detach_reset=False,
            step_mode='s'
        )