from typing import Any, Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system","user","assistant","tool"]
    content:str
class ModelRequest(BaseModel):
    messages:list[Message] = Field(min_length=1)
    temperature:float = Field(default=0.0,ge=0,le=2)
    max_tokens :int = Field(default=1024,gt=0)
    timeout: float = Field(default=30.0,gt=0)
    response_schema: dict[str,Any]|None=None
class ModelUsage(BaseModel):
    input_tokens: int|None = Field(default=None,ge=0)
    output_tokens: int|None = Field(default=None,ge=0)
    
class ModelResponse(BaseModel):
    content:str
    model:str
    usage:ModelUsage
    finish_reason: str|None=None