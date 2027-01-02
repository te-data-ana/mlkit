"""Validation and resolution of reproducible random seeds."""

import argparse


def validate_seed(seed: int) -> int:
    """Validate a seed accepted by NumPy and scikit-learn.

    Args:
        seed: Integer seed in the inclusive range 0 to 2**32 - 1.

    Returns:
        The validated seed.

    Raises:
        ValueError: If the seed is not an integer in the accepted range.
    """
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("Random seed must be an integer between 0 and 4294967295.")
    return seed


def resolve_seed(root: int, override: int | None = None) -> int:
    """Use a component override when provided, otherwise use the root seed.

    Args:
        root: Root seed, validated even when an override is supplied.
        override: Optional seed for the component.

    Returns:
        The validated override or root seed.

    Raises:
        ValueError: If either supplied seed is invalid.
    """
    validate_seed(root)
    return validate_seed(override) if override is not None else root


def parse_seed(value: str) -> int:
    """Parse a command-line seed.

    Args:
        value: String representation of an integer seed.

    Returns:
        The validated seed.

    Raises:
        argparse.ArgumentTypeError: If the value is not a valid seed.
    """
    try:
        return validate_seed(int(value))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Random seed must be an integer between 0 and 4294967295."
        ) from exc


def parse_seed_override(value: str) -> int | None:
    """Parse a component seed or the literal ``inherit``.

    Args:
        value: String representation of a seed or ``inherit``.

    Returns:
        The validated seed, or None to inherit the root seed.

    Raises:
        argparse.ArgumentTypeError: If the value is not a valid seed or
            ``inherit``.
    """
    return None if value == "inherit" else parse_seed(value)
