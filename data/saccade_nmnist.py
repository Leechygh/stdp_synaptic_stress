"""
N-MNIST preprocessing utilities.

Extracts one recorded saccade from each event sample and converts it into
binary ON/OFF spike frames with shape [time, polarity, height, width].
"""

import numpy as np
import torch

class NMNISTSaccadeToFrames:
    def __init__(
        self,
        saccade=0,
        saccade_duration_us=105_000,
        dt_us=1_000,
        polarity=None,
    ):
        """
        saccade:
            0, 1, or 2

        saccade_duration_us:
            approximately 105 ms

        dt_us:
            simulation timestep, e.g. 1000 us = 1 ms

        polarity:
            None -> keep ON and OFF
            0    -> OFF only
            1    -> ON only
        """

        self.saccade = saccade
        self.saccade_duration_us = saccade_duration_us
        self.dt_us = dt_us
        self.polarity = polarity

        self.T = saccade_duration_us // dt_us

    def __call__(self, events):

        x = events["x"]
        y = events["y"]
        t = events["t"]
        p = events["p"]

        # --------------------------------------------------
        # Select one saccade
        # --------------------------------------------------

        t_start = self.saccade * self.saccade_duration_us
        t_end = t_start + self.saccade_duration_us

        mask = (t >= t_start) & (t < t_end)

        x = x[mask]
        y = y[mask]
        t = t[mask]
        p = p[mask]

        # Make timestamps relative to start of saccade
        t = t - t_start

        # --------------------------------------------------
        # Convert timestamp -> simulation timestep
        # --------------------------------------------------

        t_bin = t // self.dt_us

        # --------------------------------------------------
        # Keep both polarities
        # --------------------------------------------------

        if self.polarity is None:

            frames = np.zeros(
                (self.T, 2, 34, 34),
                dtype=np.float32,
            )

            # binary spikes
            frames[
                t_bin,
                p.astype(np.int64),
                y.astype(np.int64),
                x.astype(np.int64),
            ] = 1.0

        # --------------------------------------------------
        # Or keep only one polarity
        # --------------------------------------------------

        else:

            polarity_mask = p == self.polarity

            frames = np.zeros(
                (self.T, 1, 34, 34),
                dtype=np.float32,
            )

            frames[
                t_bin[polarity_mask],
                0,
                y[polarity_mask].astype(np.int64),
                x[polarity_mask].astype(np.int64),
            ] = 1.0

        return torch.from_numpy(frames)

class SaccadeNMNIST(torch.utils.data.Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        events, label = self.dataset[index]

        x = self.transform(events)

        return x, label
