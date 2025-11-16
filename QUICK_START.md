# Quick Start: Building Mini-Pydantic-AI

Ready to learn by building? This guide gets you started in 15 minutes.

---

## Prerequisites

- Python 3.10 or higher
- Basic understanding of Python (type hints, async/await, decorators)
- OpenAI API key (for testing against real LLMs)

---

## Setup

### 1. Create Project Directory

```bash
mkdir mini-pydantic-ai
cd mini-pydantic-ai
```

### 2. Set Up Python Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install pydantic openai pytest
```

### 3. Create Project Structure

```bash
mkdir -p src/mini_pydantic_ai tests docs/adrs examples
touch src/mini_pydantic_ai/__init__.py
touch README.md
```

Your structure should look like:
```
mini-pydantic-ai/
├── src/
│   └── mini_pydantic_ai/
│       └── __init__.py
├── tests/
├── docs/
│   └── adrs/
├── examples/
├── README.md
└── venv/
```

---

## Phase 1: Build Your First Components

### Step 1: Message System (30 minutes)

Create `src/mini_pydantic_ai/messages.py`:

```python
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Literal, Union
import uuid


def now_utc() -> datetime:
    """Get current UTC timestamp"""
    return datetime.now(timezone.utc)


def generate_tool_call_id() -> str:
    """Generate unique ID for tool calls"""
    return f"call_{uuid.uuid4().hex[:16]}"


# Request Parts (sent TO the model)

@dataclass
class SystemPromptPart:
    """System prompt from developer"""
    content: str
    part_kind: Literal['system-prompt'] = 'system-prompt'


@dataclass
class UserPromptPart:
    """User message"""
    content: str
    part_kind: Literal['user-prompt'] = 'user-prompt'


@dataclass
class ToolReturnPart:
    """Result from tool execution"""
    tool_name: str
    content: str
    tool_call_id: str
    part_kind: Literal['tool-return'] = 'tool-return'


@dataclass
class RetryPromptPart:
    """Retry message after validation error"""
    content: str
    part_kind: Literal['retry-prompt'] = 'retry-prompt'


# Response Parts (received FROM the model)

@dataclass
class TextPart:
    """Text response from model"""
    content: str
    part_kind: Literal['text'] = 'text'


@dataclass
class ToolCallPart:
    """Tool call from model"""
    tool_name: str
    args: dict
    tool_call_id: str
    part_kind: Literal['tool-call'] = 'tool-call'


# Message Containers

RequestPart = Union[SystemPromptPart, UserPromptPart, ToolReturnPart, RetryPromptPart]
ResponsePart = Union[TextPart, ToolCallPart]


@dataclass
class ModelRequest:
    """Request to the model"""
    parts: list[RequestPart]
    kind: Literal['request'] = 'request'


@dataclass
class ModelResponse:
    """Response from the model"""
    parts: list[ResponsePart]
    timestamp: datetime
    kind: Literal['response'] = 'response'


ModelMessage = Union[ModelRequest, ModelResponse]
```

**Test it**:

Create `tests/test_messages.py`:

```python
from mini_pydantic_ai.messages import (
    SystemPromptPart,
    UserPromptPart,
    ModelRequest,
    ModelResponse,
    TextPart,
)


def test_create_request():
    """Test creating a model request"""
    request = ModelRequest(parts=[
        SystemPromptPart(content="You are helpful"),
        UserPromptPart(content="Hello"),
    ])

    assert len(request.parts) == 2
    assert request.kind == 'request'


def test_create_response():
    """Test creating a model response"""
    from datetime import datetime, timezone

    response = ModelResponse(
        parts=[TextPart(content="Hello!")],
        timestamp=datetime.now(timezone.utc),
    )

    assert len(response.parts) == 1
    assert response.kind == 'response'
```

Run tests:
```bash
pytest tests/test_messages.py -v
```

**✅ Checkpoint**: You've built a type-safe message system!

---

### Step 2: Model Interface (45 minutes)

Create `src/mini_pydantic_ai/models/__init__.py`:

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
from ..messages import ModelMessage, ModelResponse


@dataclass
class ModelSettings:
    """Settings for model requests"""
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None


@dataclass
class ToolDefinition:
    """Schema for a tool"""
    name: str
    description: str
    parameters_json_schema: dict


class Model(ABC):
    """Abstract base class for all models"""

    @abstractmethod
    async def request(
        self,
        messages: list[ModelMessage],
        tools: list[ToolDefinition],
        settings: Optional[ModelSettings] = None,
    ) -> ModelResponse:
        """Make a request to the model"""
        raise NotImplementedError
```

Create `src/mini_pydantic_ai/models/openai.py`:

```python
import json
from datetime import datetime, timezone
from typing import Optional

import openai

from . import Model, ModelSettings, ToolDefinition
from ..messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    UserPromptPart,
    ToolReturnPart,
    TextPart,
    ToolCallPart,
)


class OpenAIModel(Model):
    """OpenAI model implementation"""

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name
        self.client = openai.AsyncOpenAI()

    async def request(
        self,
        messages: list[ModelMessage],
        tools: list[ToolDefinition],
        settings: Optional[ModelSettings] = None,
    ) -> ModelResponse:
        """Make request to OpenAI"""
        # Convert messages
        openai_messages = self._convert_messages(messages)

        # Convert tools
        openai_tools = self._convert_tools(tools)

        # Make request
        kwargs = {"model": self.model_name, "messages": openai_messages}

        if openai_tools:
            kwargs["tools"] = openai_tools

        if settings:
            if settings.temperature is not None:
                kwargs["temperature"] = settings.temperature
            if settings.max_tokens is not None:
                kwargs["max_tokens"] = settings.max_tokens
            if settings.top_p is not None:
                kwargs["top_p"] = settings.top_p

        response = await self.client.chat.completions.create(**kwargs)

        # Convert response
        return self._convert_response(response)

    def _convert_messages(self, messages: list[ModelMessage]) -> list[dict]:
        """Convert our messages to OpenAI format"""
        result = []

        for msg in messages:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if isinstance(part, SystemPromptPart):
                        result.append({"role": "system", "content": part.content})
                    elif isinstance(part, UserPromptPart):
                        result.append({"role": "user", "content": part.content})
                    elif isinstance(part, ToolReturnPart):
                        result.append({
                            "role": "tool",
                            "tool_call_id": part.tool_call_id,
                            "content": part.content,
                        })

            elif isinstance(msg, ModelResponse):
                # Convert response back to assistant message
                message = {"role": "assistant"}

                # Collect text content
                text_content = ""
                tool_calls = []

                for part in msg.parts:
                    if isinstance(part, TextPart):
                        text_content += part.content
                    elif isinstance(part, ToolCallPart):
                        tool_calls.append({
                            "id": part.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": part.tool_name,
                                "arguments": json.dumps(part.args),
                            }
                        })

                if text_content:
                    message["content"] = text_content

                if tool_calls:
                    message["tool_calls"] = tool_calls

                result.append(message)

        return result

    def _convert_tools(self, tools: list[ToolDefinition]) -> list[dict]:
        """Convert our tools to OpenAI format"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters_json_schema,
                }
            }
            for tool in tools
        ]

    def _convert_response(self, response) -> ModelResponse:
        """Convert OpenAI response to our format"""
        parts = []

        choice = response.choices[0]
        message = choice.message

        # Text content
        if message.content:
            parts.append(TextPart(content=message.content))

        # Tool calls
        if message.tool_calls:
            for tc in message.tool_calls:
                parts.append(ToolCallPart(
                    tool_name=tc.function.name,
                    args=json.loads(tc.function.arguments),
                    tool_call_id=tc.id,
                ))

        return ModelResponse(
            parts=parts,
            timestamp=datetime.now(timezone.utc),
        )
```

**Test it**:

Create `tests/test_models.py`:

```python
import pytest
from mini_pydantic_ai.models.openai import OpenAIModel
from mini_pydantic_ai.messages import (
    ModelRequest,
    SystemPromptPart,
    UserPromptPart,
)


@pytest.mark.asyncio
async def test_openai_model():
    """Test OpenAI model (requires API key)"""
    model = OpenAIModel("gpt-4o-mini")

    messages = [
        ModelRequest(parts=[
            SystemPromptPart(content="You are a helpful assistant"),
            UserPromptPart(content="Say 'Hello, World!'"),
        ])
    ]

    response = await model.request(messages, tools=[])

    assert len(response.parts) > 0
    assert any("hello" in part.content.lower() for part in response.parts if hasattr(part, 'content'))
```

Run test (needs OpenAI API key):
```bash
export OPENAI_API_KEY="sk-..."
pytest tests/test_models.py -v
```

**✅ Checkpoint**: You can now talk to OpenAI!

---

### Step 3: Simple Agent (1 hour)

Create `src/mini_pydantic_ai/agent.py`:

```python
import asyncio
from dataclasses import dataclass, field
from typing import Optional, Generic, TypeVar

from .models import Model, ModelSettings, ToolDefinition
from .messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    UserPromptPart,
    TextPart,
)

OutputDataT = TypeVar('OutputDataT')


@dataclass
class Result(Generic[OutputDataT]):
    """Result from agent run"""
    output: OutputDataT
    messages: list[ModelMessage]


@dataclass
class Agent(Generic[OutputDataT]):
    """Simple agent"""
    model: Model
    output_type: type[OutputDataT] = str
    instructions: str = ""
    model_settings: Optional[ModelSettings] = None
    max_retries: int = 3

    _messages: list[ModelMessage] = field(default_factory=list, init=False)

    def run_sync(
        self,
        user_prompt: str,
    ) -> Result[OutputDataT]:
        """Run agent synchronously"""
        return asyncio.run(self.run(user_prompt))

    async def run(
        self,
        user_prompt: str,
    ) -> Result[OutputDataT]:
        """Run agent asynchronously"""
        # Reset messages
        self._messages = []

        # Add system prompt if provided
        parts = []
        if self.instructions:
            parts.append(SystemPromptPart(content=self.instructions))

        # Add user prompt
        parts.append(UserPromptPart(content=user_prompt))

        self._messages.append(ModelRequest(parts=parts))

        # Simple conversation loop (no tools yet)
        for _ in range(self.max_retries):
            # Make request
            response = await self.model.request(
                messages=self._messages,
                tools=[],  # No tools yet
                settings=self.model_settings,
            )

            # Add to history
            self._messages.append(response)

            # Extract text output
            for part in response.parts:
                if isinstance(part, TextPart):
                    return Result(
                        output=part.content,
                        messages=self._messages,
                    )

        raise Exception("No text response received")
```

**Test it**:

Create `examples/01_simple_chat.py`:

```python
import asyncio
from mini_pydantic_ai.agent import Agent
from mini_pydantic_ai.models.openai import OpenAIModel


async def main():
    # Create agent
    agent = Agent(
        model=OpenAIModel("gpt-4o-mini"),
        instructions="You are a helpful assistant. Be concise.",
    )

    # Run agent
    result = agent.run_sync("What is 2+2?")

    print("Agent response:", result.output)
    print(f"\nMessage history ({len(result.messages)} messages):")
    for i, msg in enumerate(result.messages):
        print(f"  {i+1}. {msg.kind}: {len(msg.parts)} parts")


if __name__ == "__main__":
    asyncio.run(main())
```

Run it:
```bash
python examples/01_simple_chat.py
```

**✅ Checkpoint**: You have a working agent!

---

## What You've Built

In 2 hours, you've built:

1. ✅ **Message System**: Type-safe messages with discriminated unions
2. ✅ **Model Interface**: Abstract base class for LLM providers
3. ✅ **OpenAI Integration**: Full OpenAI API integration
4. ✅ **Simple Agent**: Basic agent with conversation loop

**Code Stats**:
- ~400 lines of code
- Fully type-safe
- Working agent framework

---

## Next Steps

Now you're ready to continue with the full learning guide:

### Phase 2: Add Tool Calling
- Tool definition and schema generation
- Tool execution
- Dependency injection with RunContext

### Phase 3: Structured Output
- Output validation with Pydantic
- Retry on validation errors
- Custom result validators

### Phase 4: Graph Execution
- State machine with explicit nodes
- UserPromptNode, ModelRequestNode, CallToolsNode
- Better error handling

### Phase 5: Streaming
- Async generators for streaming
- Event-based architecture
- Partial validation

### Phase 6: Production Features
- TestModel for deterministic testing
- Usage tracking (tokens, cost)
- Retry logic and error handling

---

## Resources

- **Full Learning Guide**: [MINI_PYDANTIC_AI_LEARNING_GUIDE.md](MINI_PYDANTIC_AI_LEARNING_GUIDE.md)
- **Historical Timeline**: [HISTORICAL_TIMELINE.md](HISTORICAL_TIMELINE.md)
- **Pydantic-AI Docs**: https://ai.pydantic.dev/
- **OpenAI API Docs**: https://platform.openai.com/docs/

---

## Common Issues

### ImportError: No module named 'mini_pydantic_ai'

Make sure you're running from the project root and have installed in development mode:

```bash
pip install -e .
```

Or add to your `PYTHONPATH`:

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"
```

### OpenAI API Key Not Found

Set your API key:

```bash
export OPENAI_API_KEY="sk-..."
```

Or create a `.env` file:

```
OPENAI_API_KEY=sk-...
```

And load it in your code:

```python
from dotenv import load_dotenv
load_dotenv()
```

### Type Checking Errors

Install type stubs:

```bash
pip install types-openai types-dataclasses
```

---

**Happy Learning! 🚀**

You're now ready to dive deep into building a production-grade GenAI agent framework from scratch.
