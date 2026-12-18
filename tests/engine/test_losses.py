"""Tests for the speech enhancement losses."""

import pytest
import torch

from clarity.engine.losses import SISNRLoss, SNRLoss, STOILevelLoss, STOILoss


@pytest.mark.parametrize("loss", [SISNRLoss(), SNRLoss()])
def test_signal_losses_reject_mismatched_shapes(loss):
    """Reject a broadcastable reference with the wrong batch size."""
    with pytest.raises(RuntimeError, match="Dimension mismatch"):
        loss(torch.ones(2, 4), torch.ones(1, 4))


def test_sisnr_is_invariant_to_gain_and_offset():
    """Check that centering and projection remove offset and gain."""
    estimate = torch.tensor([[1.0, -1.0, 0.0, 0.0]])
    reference = torch.tensor([[1.0, 0.0, -1.0, 0.0]])
    loss = SISNRLoss()
    torch.testing.assert_close(
        loss(2 * estimate + 3, reference), loss(estimate, reference)
    )


def test_snr_averages_decibels_across_batch():
    """Compare perfect and silent estimates against their mean loss in dB."""
    reference = torch.ones(2, 4)
    estimate = torch.stack([torch.ones(4), torch.zeros(4)])
    # The two error-to-signal power ratios are 0.01 and 1.01.
    expected = (10 * torch.log10(torch.tensor([0.01, 1.01]))).mean()
    torch.testing.assert_close(SNRLoss(tao=0.01)(estimate, reference), expected)


def test_stoi_level_penalty_for_halving_amplitude():
    """Isolate the loudness penalty for a known change in gain."""
    reference = torch.randn(1, 16000, generator=torch.Generator().manual_seed(0))
    estimate = reference / 2
    stoi = STOILoss(sr=16000)(estimate, reference)
    with_level = STOILevelLoss(sr=16000, alpha=0.5)(estimate, reference)

    level_difference = 20 * torch.log10(torch.tensor(2.0))
    torch.testing.assert_close(with_level - stoi, 0.5 * level_difference.square())
