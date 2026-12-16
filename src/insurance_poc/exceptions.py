"""Errors whose messages may be shown to the local customer."""


class ApplicationError(Exception):
    """A controlled application failure."""


class DatasetError(ApplicationError):
    """Invalid or unreadable policy source."""


class IngestionError(ApplicationError):
    """Incomplete policy index."""


class ProviderError(ApplicationError):
    """Provider initialization or invocation failure."""


class OwnershipError(ApplicationError):
    """The local profile is already occupied."""
