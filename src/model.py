"""Load the trained model and its normalization statistics for CPU inference."""

import torch

from har.models import build
from har.train import Trained


def load_classifier(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build("CNN", c_in=4)
    model.load_state_dict(checkpoint["state_dict"])
    return Trained(model, "INV", checkpoint["mean"], checkpoint["std"], "cpu")
