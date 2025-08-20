from pydantic import BaseModel
from typing import List, Optional, Literal

class Function(BaseModel):
    name: str
    arguments: str

class ToolCall(BaseModel):
    id: str
    type: str = "function"
    function: Function

class ToolResult(BaseModel):
    tool_call_id: str
    content: str

class LLMOutputDelta(BaseModel):
    role: Optional[Literal['assistant']] = None
    reasoning_content: Optional[str] = None
    content: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None

class ChoiceDelta(BaseModel):
    delta: LLMOutputDelta
    finish_reason: Optional[Literal["stop", "tool_calls"]] = None

class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class LLMOutputChunk(BaseModel):
    id: str
    choices: List[ChoiceDelta]
    created: int
    model: str
    object: str = "chat.completion.chunk"
    usage: Optional[Usage] = None

class StreamEvent(BaseModel):
    id: str
    role: Literal["assistant", "tool"]
    llm_output: Optional[LLMOutputChunk] = None
    tool_result: Optional[ToolResult] = None