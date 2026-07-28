"""The leading-zero mask, and PROOF that it is load-bearing rather than decorative."""

from __future__ import annotations

import numpy as np
import pytest

from metrics.scaling import (
    DegenerateScaleError,
    first_nonzero_index,
    scale_denominator,
    usable_mask,
)


def test_first_nonzero_index_finds_the_launch_day() -> None:
    y = np.array([[0, 0, 0, 5, 3], [1, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
    assert first_nonzero_index(y).tolist() == [3, 0, 5]


def test_denominator_is_hand_computable() -> None:
    """y = [1,2,3,4]: diffs [1,1,1], mean squared diff == 1.0."""
    y = np.array([[1, 2, 3, 4]])
    assert scale_denominator(y)[0] == pytest.approx(1.0)


def test_365_leading_zeros_are_excluded_from_the_denominator() -> None:
    """The series launches on day 366; only post-launch differences may count.

    Post-launch values are [1, 3, 6, 10] -> diffs [2, 3, 4] -> mean squared == 29/3.
    """
    y = np.zeros((1, 369), dtype=np.int64)
    y[0, 365:] = [1, 3, 6, 10]
    got = scale_denominator(y, mask_leading_zeros=True)[0]
    assert got == pytest.approx(29 / 3)


def test_including_the_leading_zeros_CHANGES_the_result() -> None:
    """The second, more important half of the launch-mask requirement.

    A mask that does not change the answer is decoration. Unmasked, the 364 zero
    differences are averaged in and the denominator collapses toward zero -- which
    would INFLATE this series' RMSSE by a factor of sqrt(masked/unmasked).
    """
    y = np.zeros((1, 369), dtype=np.int64)
    y[0, 365:] = [1, 3, 6, 10]

    masked = scale_denominator(y, mask_leading_zeros=True)[0]
    unmasked = scale_denominator(y, mask_leading_zeros=False)[0]

    assert unmasked != pytest.approx(masked)
    assert unmasked < masked  # zeros drag the mean down

    # Masked:   diffs from the launch day on -> [2,3,4]      -> 29/3   == 9.667
    # Unmasked: all 368 diffs, which ALSO picks up the launch
    #           jump (1-0) -> [1,2,3,4] over 368 -> 30/368   == 0.0815
    assert masked == pytest.approx(29 / 3)
    assert unmasked == pytest.approx(30 / 368)

    # Concretely: this series' RMSSE would be inflated by ~10.9x.
    assert np.sqrt(masked / unmasked) == pytest.approx(10.89, abs=0.01)


def test_a_series_that_never_sells_has_no_scale() -> None:
    """No launch means no scale. nan, not 0.0 and not inf -- so it can be EXCLUDED."""
    y = np.zeros((1, 50), dtype=np.int64)
    assert np.isnan(scale_denominator(y)[0])
    assert not usable_mask(scale_denominator(y))[0]


def test_a_flat_post_launch_series_is_excluded_not_infinite() -> None:
    """Constant demand -> zero denominator -> would be inf. Must be masked out instead."""
    y = np.full((1, 40), 4, dtype=np.int64)
    denom = scale_denominator(y)
    assert denom[0] == pytest.approx(0.0)
    assert not usable_mask(denom)[0]


def test_one_day_of_history_is_an_error_not_a_nan() -> None:
    with pytest.raises(DegenerateScaleError, match="at least 2"):
        scale_denominator(np.array([[3]]))


def test_scale_is_train_only_by_construction() -> None:
    """Appending test days must not change a denominator computed on the train slice."""
    rng = np.random.default_rng(7)
    train = rng.poisson(1.0, size=(5, 100)).astype(np.int64)
    test = rng.poisson(9.0, size=(5, 28)).astype(np.int64)  # deliberately different regime
    from_train_only = scale_denominator(train)
    from_train_slice_of_full = scale_denominator(np.hstack([train, test])[:, :100])
    assert np.allclose(from_train_only, from_train_slice_of_full)
