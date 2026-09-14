"""
Two layer SNN model, adapted from the Diehl and Cook architecture, made for N-MNIST saccades
Learning is driven only by STDP
Lateral inhibition and homeostasis (todo) for regularization
"""

import torch
import torch.nn as nn

from spikingjelly.activation_based import (
    neuron,
    layer,
    learning,
    functional,
)
from network.neurons import SimpleNeuron

class ONOFFSTDPNetwork(nn.Module):

    def __init__(
        self,
        n_exc=400,
        tau_pre=20.0,
        tau_post=20.0,
        exc_inh_weight=5.0,
        inh_exc_weight = 0.01
    ):
        super().__init__()

        n_input = 34 * 34

        # ==================================================
        # ON -> Excitatory
        # ==================================================

        self.on_exc = layer.Linear(
            n_input,
            n_exc,
            bias=False,
        )

        # ==================================================
        # OFF -> Excitatory
        # ==================================================

        self.off_exc = layer.Linear(
            n_input,
            n_exc,
            bias=False,
        )

        with torch.no_grad():
            self.on_exc.weight.uniform_(0.0, 0.1)
            self.off_exc.weight.uniform_(0.0, 0.1)

        # ==================================================
        # Excitatory LIF population
        # ==================================================

        self.exc_neurons = SimpleNeuron(
            threshold=10.0,
        )

        # ==================================================
        # Excitatory -> inhibitory fixed one to one connection
        # ==================================================

        self.exc_inh = layer.Linear(
            n_exc,
            n_exc,
            bias=False,
        )

        with torch.no_grad():

            # Remove random initialization
            self.exc_inh.weight.zero_()

            # Strong diagonal one-to-one connections
            self.exc_inh.weight.fill_diagonal_(
                exc_inh_weight
            )

        # Fixed weights
        self.exc_inh.weight.requires_grad_(False)

        # ==================================================
        # Inhibitory LIF population
        # ==================================================

        self.inh_neurons = SimpleNeuron(
            threshold=10.0,
        )


        # ==================================================
        # Inhibitory -> excitatory: fixed lateral inhibition
        # ==================================================

        self.inh_exc = layer.Linear(
            n_exc,
            n_exc,
            bias=False,
        )

        with torch.no_grad():

            # Every inhibitory neuron inhibits
            # every excitatory neuron
            self.inh_exc.weight.fill_(-inh_exc_weight)

            # Except its corresponding excitatory neuron
            self.inh_exc.weight.fill_diagonal_(0.0)

        self.inh_exc.weight.requires_grad_(False)

        self.prev_inh_spikes = None

        # ==================================================
        # STDP ON -> E
        # ==================================================

        self.stdp_on = learning.STDPLearner(
            step_mode="s",
            synapse=self.on_exc,
            sn=self.exc_neurons,
            tau_pre=tau_pre,
            tau_post=tau_post,
            f_pre=lambda w: w,
            f_post=lambda w: w,
        )

        # ==================================================
        # STDP OFF -> E
        # ==================================================

        self.stdp_off = learning.STDPLearner(
            step_mode="s",
            synapse=self.off_exc,
            sn=self.exc_neurons,
            tau_pre=tau_pre,
            tau_post=tau_post,
            f_pre=lambda w: w,
            f_post=lambda w: w,
        )

    def forward(self, x_on, x_off):

        # ==================================================
        # Feedforward input
        # ==================================================

        current_on = self.on_exc(x_on)
        current_off = self.off_exc(x_off)

        exc_current = (
            current_on
            + current_off
        )

        # ==================================================
        # Previous inhibitory spikes -> negative current
        # ==================================================

        if self.prev_inh_spikes is not None:

            inhibitory_current = self.inh_exc(
                self.prev_inh_spikes
            )

            exc_current = (
                exc_current
                + inhibitory_current
            )

        # ==================================================
        # Excitatory neurons
        # ==================================================

        exc_spikes = self.exc_neurons(
            exc_current
        )

        # ==================================================
        # Excitatory -> inhibitory
        # ==================================================

        inh_current = self.exc_inh(
            exc_spikes
        )

        inh_spikes = self.inh_neurons(
            inh_current
        )

        # ==================================================
        # Store for next timestep
        # ==================================================

        self.prev_inh_spikes = inh_spikes.detach()

        return exc_spikes, inh_spikes

    def reset_state(self):

        functional.reset_net(self)

        self.stdp_on.reset()
        self.stdp_off.reset()

        self.prev_inh_spikes = None
