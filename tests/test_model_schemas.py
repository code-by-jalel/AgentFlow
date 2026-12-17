import pytest
from pydantic import ValidationError

from app.models.schemas import Message, ModelRequest


def test_valid_model_request():
    request= ModelRequest(
        messages=[
            Message(
                role="user",
                content="Explain FastApi"
            )
        ]
    )
    assert request.temperature==0.0
    assert request.max_tokens == 1024
    assert request.timeout == 30.0
    
def test_invalid_temperature():
    with pytest.raises(ValidationError):
        ModelRequest(
            messages=[Message(role="user",content="Hello")],
            temperature=5.0
        )
def test_empty_message_rejected():
    with pytest.raises(ValidationError):
        ModelRequest(messages=[])
def test_invalid_role():
    with pytest.raises(ValidationError):
        ModelRequest(messages=[Message(role="mother",content="Hello")])