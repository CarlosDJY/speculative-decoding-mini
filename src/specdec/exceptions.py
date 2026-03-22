class SpecDecError(Exception):
    """Base exception for the project."""


class TokenizerMismatchError(SpecDecError):
    """Raised when draft and target tokenizers are incompatible."""


class InvalidProbabilityError(SpecDecError):
    """Raised when a probability distribution is invalid for decoding."""
