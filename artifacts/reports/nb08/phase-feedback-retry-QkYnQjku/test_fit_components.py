import unittest

import torch

from fit_components import CLOCK, INPUTS, combine, network


class ComponentExportTests(unittest.TestCase):
    def test_standard_actor_executes_the_sum_on_new_feedback_states(self):
        torch.manual_seed(786)
        axes = [0, 4, 5, 6, 10, 11]
        clock = network(len(CLOCK), 84, 12)
        feedback = network(len(INPUTS), 44, len(axes))
        mean, scale = torch.randn(len(INPUTS)), torch.rand(len(INPUTS))+.05
        x = torch.randn(27, 135)
        with torch.no_grad():
            expected = clock(x[:, CLOCK])
            expected[:, axes] += feedback((x[:, INPUTS]-mean)/scale)
            torch.testing.assert_close(combine(clock, feedback, mean, scale, axes).net(x), expected)
