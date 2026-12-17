from app.models.schemas import ModelUsage


class ModelError(Exception):
    """Base exception for model failures."""

    retryable = False


class ModelTimeoutError(ModelError):
    """A model request exceeded its timeout."""

    retryable = True


class ModelRateLimitError(ModelError):
    """A provider rejected a request due to rate limits."""

    retryable = True


class ModelConnectionError(ModelError):
    """The provider could not be reached."""

    retryable = True


class ModelUnavailableError(ModelError):
    """The provider is temporarily unavailable."""

    retryable = True


class ModelAuthenticationError(ModelError):
    """The API credentials are invalid."""

    retryable = False


class ModelRequestError(ModelError):
    """The model request is invalid or unsupported."""

    retryable = False


class IncompleteModelResponseError(ModelError):
    """The model stopped without completing its output."""

    retryable = False
class ModelStructuredOutputError(ModelError):
    """Model failed to produce valid structured output."""

    retryable = False

    def __init__(
        self,
        message: str,
        usage: ModelUsage | None = None,
        attempts: int = 0,
    ):
        super().__init__(message)
        self.usage = usage
        self.attempts = attempts
