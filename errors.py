"""Custom exceptions for the bearing fault detection project.

Course: AAI/CPE/EE 551 - Bearing Fault Detection and Diagnosis
Author: Shreyas Rajeev

Every project-specific error derives from ``BearingProjectError`` so the notebook can catch all application errors with one ``except`` clause, while the built-in base classes (``ValueError``, ``RuntimeError``) keep the errors compatible with code that expects standard Python exceptions.
"""


class BearingProjectError(Exception):
    """Base class for every error raised by this project."""


class DataLoadError(BearingProjectError, ValueError):
    """Raised when a recording or manifest cannot be read or is malformed."""


class InvalidSignalError(BearingProjectError, ValueError):
    """Raised when a vibration signal or its metadata fails validation."""


class InvalidSettingError(BearingProjectError, ValueError):
    """Raised when an analysis or model setting is outside its valid range."""


class NotFittedError(BearingProjectError, RuntimeError):
    """Raised when predictions are requested from a model before fitting."""


class MissingClassError(BearingProjectError, ValueError):
    """Raised when training data lacks a class that a model task requires."""


if __name__ == "__main__":
    # Print the exception hierarchy as a quick reference for developers.
    for error_class in (DataLoadError, InvalidSignalError, InvalidSettingError,
                        NotFittedError, MissingClassError):
        parents = ", ".join(base.__name__ for base in error_class.__bases__)
        print(f"{error_class.__name__}({parents})")
