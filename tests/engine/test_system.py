"""Tests for the Lightning training wrapper."""

from unittest.mock import patch

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR

from clarity.engine.system import System


def make_system():
    """Build a scalar identity model with a trainable weight."""
    model = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.ones_(model.weight)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    return System(model, optimizer, torch.nn.MSELoss(), train_loader=[])


def test_training_and_validation_loss():
    """Check the batch loss and the metric logged for each phase."""
    system = make_system()
    batch = torch.tensor([[1.0], [3.0]]), torch.tensor([[2.0], [0.0]])

    with patch.object(system, "log") as log:
        loss = system.training_step(batch, 0)
        torch.testing.assert_close(loss, torch.tensor(5.0))
        log.assert_called_once_with("loss", loss, logger=True)

        log.reset_mock()
        system.validation_step(batch, 0)
        log.assert_called_once_with("val_loss", loss, on_epoch=True, prog_bar=True)


def test_configure_optimizers_without_scheduler():
    """Return the optimizer directly when no schedule is set."""
    system = make_system()
    assert system.configure_optimizers() is system.optimizer


def test_plateau_scheduler_monitors_validation_loss():
    """Use the same validation metric that the training wrapper logs."""
    system = make_system()
    scheduler = ReduceLROnPlateau(system.optimizer)
    system.scheduler = scheduler

    optimizers, schedulers = system.configure_optimizers()

    assert optimizers == [system.optimizer]
    assert schedulers == [{"scheduler": scheduler, "monitor": "val_loss"}]


def test_scheduler_dictionaries():
    """Preserve custom monitors and translate legacy batch intervals."""
    system = make_system()
    plateau = ReduceLROnPlateau(system.optimizer)
    step = StepLR(system.optimizer, step_size=10)
    system.scheduler = [
        {"scheduler": plateau, "interval": "epoch", "monitor": "custom_loss"},
        {"scheduler": step, "interval": "batch"},
    ]

    _, schedulers = system.configure_optimizers()

    assert schedulers[0]["monitor"] == "custom_loss"
    assert schedulers[1] == {
        "scheduler": step,
        "interval": "step",
        "monitor": "val_loss",
        "frequency": 1,
    }
