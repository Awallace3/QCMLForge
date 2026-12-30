"""Parameter initialization for deterministic model comparisons."""

import torch


def set_weights_to_value(model, value=0.9):
    """Fill all model parameters in place, including biases and frozen parameters,
    without gradients.
    """
    with torch.no_grad():  # Disable gradient tracking
        for param in model.parameters():
            param.fill_(value)  # Set all elements to the given value
