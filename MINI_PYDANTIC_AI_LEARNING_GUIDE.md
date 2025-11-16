# Mini-Pydantic-AI: Comprehensive Learning Framework
## Building a GenAI Agent Framework from Scratch

**Last Updated**: 2025-01-16
**Based on**: pydantic-ai v0.0.x (~52,000 LOC)
**Target**: mini-pydantic-ai (~5,000-8,000 LOC)
**Learning Approach**: Reasoning-based, Historically-grounded, Phase-by-phase

---

## Table of Contents
1. [Quick Reference](#quick-reference)
2. [Architecture Overview](#architecture-overview)
3. [Component Design Details](#component-design-details)
4. [Phased Implementation Timeline](#phased-implementation-timeline)
5. [Architecture Decision Records](#architecture-decision-records)
6. [Learning Checkpoints](#learning-checkpoints)
7. [References](#references)

---

## Quick Reference

### What's in Pydantic-AI
- **Total Code**: ~52,000 lines of Python
- **Main Packages**: 3 (pydantic_ai_slim, pydantic_graph, pydantic_evals)
- **Core Components**: 8 (Agent, Messages, Models, Tools, Graph, Output, Result, Toolsets)
- **LLM Providers**: 18+ (OpenAI, Anthropic, Google, Bedrock, Mistral, etc.)
- **Message Types**: 15+ (SystemPrompt, UserPrompt, ToolCall, ToolReturn, Text, etc.)

### What Your Mini Version Should Have
- **Target Size**: 5,000-8,000 lines of Python
- **Core Components**: 6 (Agent, Messages, Model, Tools, Runner, Output)
- **LLM Providers**: 1-2 (OpenAI + optional TestModel)
- **Message Types**: 6 (SystemPrompt, UserPrompt, ToolCall, ToolReturn, Text, ModelRequest/Response)
- **Output Modes**: 2 (Text, Structured via tool)
- **Execution**: Sync only (no streaming initially)

---

## Architecture Overview

### Pydantic-AI Data Flow

```
User Request
    ↓
Agent Configuration
  ├─ System Prompts (static + dynamic)
  ├─ Tools (functions decorated with @agent.tool)
  ├─ Output Schema (Pydantic model or str)
  └─ Dependencies (database, API clients, etc.)
    ↓
Execution Graph (3-node state machine)
    ↓
┌─────────────────────────────────────────┐
│ UserPromptNode                          │
│ ├─ Build system prompts                │
│ ├─ Add user prompt parts                │
│ ├─ Create ModelRequest message          │
│ └─ Update message history                │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ ModelRequestNode                         │
│ ├─ Prepare tool schemas                 │
│ ├─ Process message history              │
│ ├─ Make LLM API request                 │
│ └─ Receive ModelResponse                │
└─────────────────────────────────────────┘
    ↓
┌─────────────────────────────────────────┐
│ CallToolsNode                            │
│ ├─ Extract parts from response          │
│ │  ├─ TextPart                          │
│ │  ├─ ToolCallPart                      │
│ │  └─ ThinkingPart (for reasoning)      │
│ ├─ Execute tool calls                   │
│ │  ├─ Validate arguments (Pydantic)     │
│ │  ├─ Execute function                  │
│ │  └─ Add ToolReturnPart to history     │
│ ├─ Validate output                      │
│ │  ├─ If output tool → FinalResult      │
│ │  ├─ If text → validate & return       │
│ │  └─ If invalid → RetryPromptPart      │
│ └─ Decide next step                     │
│    ├─ End (final result)                │
│    └─ Loop back to ModelRequestNode     │
└─────────────────────────────────────────┘
    ↓
Result[OutputDataT]
  ├─ output: OutputDataT (validated)
  ├─ messages: list[ModelMessage] (full history)
  └─ usage: RequestUsage (tokens, cost)
```

### Message History Evolution

```python
# Turn 1: Initial request
[
  ModelRequest(parts=[
    SystemPromptPart(content="You are a helpful assistant"),
    UserPromptPart(content="What's 2+2?")
  ])
]

# Turn 2: Model responds with text
[
  ModelRequest(...),
  ModelResponse(parts=[
    TextPart(content="The answer is 4.")
  ])
]

# Turn 3: User asks to use calculator
[
  ModelRequest(...),
  ModelResponse(...),
  ModelRequest(parts=[
    UserPromptPart(content="Actually, use the calculator tool")
  ])
]

# Turn 4: Model calls tool
[
  ModelRequest(...),
  ModelResponse(...),
  ModelRequest(...),
  ModelResponse(parts=[
    ToolCallPart(tool_name="calculator", args={"a": 2, "b": 2, "op": "add"})
  ])
]

# Turn 5: Tool returns result
[
  ModelRequest(...),
  ModelResponse(...),
  ModelRequest(...),
  ModelResponse(...),
  ModelRequest(parts=[
    ToolReturnPart(tool_name="calculator", content="4")
  ])
]

# Turn 6: Model responds with final answer
[
  ModelRequest(...),
  ModelResponse(...),
  ModelRequest(...),
  ModelResponse(...),
  ModelRequest(...),
  ModelResponse(parts=[
    TextPart(content="Using the calculator, I can confirm that 2+2 = 4.")
  ])
]
```

---

## Component Design Details

### 1. MESSAGE SYSTEM (500-800 lines)

**Purpose**: Define vendor-agnostic message format for LLM interactions

**Reference**: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/messages.py` (1,842 LOC)

#### Message Types (Simplified)

```python
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Union

# Request Parts (sent TO the model)
@dataclass
class SystemPromptPart:
    content: str
    part_kind: Literal['system-prompt'] = 'system-prompt'

@dataclass
class UserPromptPart:
    content: str
    part_kind: Literal['user-prompt'] = 'user-prompt'

@dataclass
class ToolReturnPart:
    tool_name: str
    content: str
    tool_call_id: str
    part_kind: Literal['tool-return'] = 'tool-return'

@dataclass
class RetryPromptPart:
    content: str
    part_kind: Literal['retry-prompt'] = 'retry-prompt'

# Response Parts (received FROM the model)
@dataclass
class TextPart:
    content: str
    part_kind: Literal['text'] = 'text'

@dataclass
class ToolCallPart:
    tool_name: str
    args: dict
    tool_call_id: str
    part_kind: Literal['tool-call'] = 'tool-call'

# Message Containers
@dataclass
class ModelRequest:
    parts: list[Union[SystemPromptPart, UserPromptPart, ToolReturnPart, RetryPromptPart]]
    kind: Literal['request'] = 'request'

@dataclass
class ModelResponse:
    parts: list[Union[TextPart, ToolCallPart]]
    timestamp: datetime
    kind: Literal['response'] = 'response'

ModelMessage = Union[ModelRequest, ModelResponse]
```

**Simplified Implementation Notes**:
- Skip multimodal content (images, video, audio, documents) for MVP
- Skip streaming delta types (TextPartDelta, ToolCallPartDelta)
- Skip caching hints (CachePoint)
- Use simple dicts for tool args instead of full JSON schema

**Key Functions**:
```python
def generate_tool_call_id() -> str:
    """Generate unique ID for tool call (for matching calls to returns)"""
    return f"call_{uuid.uuid4().hex[:16]}"
```

---

### 2. MODEL INTERFACE (300-500 lines)

**Purpose**: Abstract LLM provider API into unified interface

**Reference**: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/models/__init__.py` (1,015 LOC)

#### Model Abstract Base Class

```python
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelSettings:
    """Model request parameters"""
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None

@dataclass
class ToolDefinition:
    """Schema for a tool that can be called by the model"""
    name: str
    description: str
    parameters_json_schema: dict

class Model(ABC):
    """Abstract base class for all model providers"""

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

#### OpenAI Implementation (Minimal)

**Reference**: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/models/openai.py` (2,335 LOC)

```python
import openai
from typing import Optional

class OpenAIModel(Model):
    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name
        self.client = openai.AsyncOpenAI()

    async def request(
        self,
        messages: list[ModelMessage],
        tools: list[ToolDefinition],
        settings: Optional[ModelSettings] = None,
    ) -> ModelResponse:
        # Convert our messages to OpenAI format
        openai_messages = self._convert_messages(messages)

        # Convert tools to OpenAI format
        openai_tools = self._convert_tools(tools)

        # Make request
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=openai_messages,
            tools=openai_tools if openai_tools else None,
            temperature=settings.temperature if settings else None,
            max_tokens=settings.max_tokens if settings else None,
        )

        # Convert response back to our format
        return self._convert_response(response)

    def _convert_messages(self, messages: list[ModelMessage]) -> list[dict]:
        """Convert our message format to OpenAI format"""
        # Implementation details...

    def _convert_tools(self, tools: list[ToolDefinition]) -> list[dict]:
        """Convert our tool format to OpenAI format"""
        # Implementation details...

    def _convert_response(self, response) -> ModelResponse:
        """Convert OpenAI response to our format"""
        # Implementation details...
```

**Simplified Implementation Notes**:
- Skip streaming support initially
- Skip retry logic (add in Phase 3)
- Skip usage tracking (add in Phase 2)
- Skip instrumentation/observability

---

### 3. TOOL SYSTEM (400-600 lines)

**Purpose**: Allow LLMs to call Python functions

**Reference**:
- `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/tools.py` (561 LOC)
- `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/_tool_manager.py` (304 LOC)

#### Tool Definition

```python
from typing import Callable, Any, TypeVar, Generic
from dataclasses import dataclass
from pydantic import BaseModel, create_model
import inspect

AgentDepsT = TypeVar('AgentDepsT')

@dataclass
class RunContext(Generic[AgentDepsT]):
    """Context passed to tool functions"""
    deps: AgentDepsT
    messages: list[ModelMessage]

class Tool:
    """Wrapper for a tool function"""

    def __init__(
        self,
        function: Callable,
        name: str | None = None,
        description: str | None = None,
    ):
        self.function = function
        self.name = name or function.__name__
        self.description = description or (function.__doc__ or "").strip()

        # Generate JSON schema from function signature
        self.json_schema = self._generate_schema()

    def _generate_schema(self) -> dict:
        """Generate JSON schema from function signature using Pydantic"""
        sig = inspect.signature(self.function)

        # Build Pydantic model from parameters
        fields = {}
        for param_name, param in sig.parameters.items():
            if param_name == 'ctx':  # Skip RunContext
                continue

            # Get type annotation
            annotation = param.annotation
            if annotation == inspect.Parameter.empty:
                annotation = Any

            # Add to fields
            fields[param_name] = (annotation, ...)

        # Create Pydantic model
        model = create_model('ToolParams', **fields)

        # Get JSON schema
        return model.model_json_schema()

    async def execute(
        self,
        ctx: RunContext,
        args: dict,
    ) -> Any:
        """Execute the tool function"""
        # Validate args with Pydantic
        sig = inspect.signature(self.function)

        # Prepare kwargs
        kwargs = {}
        for param_name, param in sig.parameters.items():
            if param_name == 'ctx':
                kwargs['ctx'] = ctx
            elif param_name in args:
                kwargs[param_name] = args[param_name]

        # Call function (handle sync/async)
        if inspect.iscoroutinefunction(self.function):
            return await self.function(**kwargs)
        else:
            return self.function(**kwargs)
```

#### Tool Decorator

```python
class Agent:
    def __init__(self):
        self.tools: list[Tool] = []

    def tool(
        self,
        function: Callable | None = None,
        *,
        name: str | None = None,
        description: str | None = None,
    ):
        """Decorator to register a tool"""
        def decorator(func: Callable) -> Callable:
            tool = Tool(func, name=name, description=description)
            self.tools.append(tool)
            return func

        if function is None:
            return decorator
        else:
            return decorator(function)
```

**Usage Example**:
```python
from dataclasses import dataclass

@dataclass
class MyDeps:
    api_key: str

agent = Agent()

@agent.tool
async def get_weather(ctx: RunContext[MyDeps], city: str) -> str:
    """Get the current weather for a city"""
    # Use ctx.deps.api_key to call weather API
    return f"The weather in {city} is sunny"
```

**Simplified Implementation Notes**:
- Skip tool preparation functions (add in Phase 4)
- Skip retry logic for tool execution
- Skip deferred/approval-required tools
- Use simple JSON schema generation (no custom transformers)

---

### 4. AGENT SYSTEM (600-1,000 lines)

**Purpose**: Main orchestrator for agent conversations

**Reference**: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/agent/__init__.py` (1,630 LOC)

#### Agent Class

```python
from typing import Generic, TypeVar, Optional
from dataclasses import dataclass, field

AgentDepsT = TypeVar('AgentDepsT')
OutputDataT = TypeVar('OutputDataT')

@dataclass
class Agent(Generic[AgentDepsT, OutputDataT]):
    """Main agent class"""

    model: Model
    deps_type: type[AgentDepsT] = type(None)
    output_type: type[OutputDataT] = str

    instructions: str = ""
    tools: list[Tool] = field(default_factory=list)

    max_retries: int = 3

    def run_sync(
        self,
        user_prompt: str,
        deps: Optional[AgentDepsT] = None,
    ) -> Result[OutputDataT]:
        """Run the agent synchronously"""
        import asyncio
        return asyncio.run(self.run(user_prompt, deps))

    async def run(
        self,
        user_prompt: str,
        deps: Optional[AgentDepsT] = None,
    ) -> Result[OutputDataT]:
        """Run the agent asynchronously"""
        # Build initial message history
        messages: list[ModelMessage] = []

        # Add system prompt
        if self.instructions:
            messages.append(ModelRequest(parts=[
                SystemPromptPart(content=self.instructions)
            ]))

        # Add user prompt
        messages.append(ModelRequest(parts=[
            UserPromptPart(content=user_prompt)
        ]))

        # Run conversation loop
        retries = 0
        while True:
            # Make model request
            response = await self.model.request(
                messages=messages,
                tools=self._get_tool_definitions(),
            )

            # Add response to history
            messages.append(response)

            # Process response
            result = await self._process_response(
                response,
                deps,
                messages,
            )

            if result.is_final:
                return Result(
                    output=result.output,
                    messages=messages,
                )

            # Add tool returns to messages
            messages.append(ModelRequest(parts=result.tool_returns))

            # Check retries
            retries += 1
            if retries > self.max_retries:
                raise Exception("Max retries exceeded")

    def _get_tool_definitions(self) -> list[ToolDefinition]:
        """Get tool definitions for model"""
        definitions = []

        # Add user tools
        for tool in self.tools:
            definitions.append(ToolDefinition(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.json_schema,
            ))

        # Add output tool (if structured output)
        if self.output_type != str:
            definitions.append(self._get_output_tool_definition())

        return definitions

    def _get_output_tool_definition(self) -> ToolDefinition:
        """Create tool definition for structured output"""
        # Use Pydantic to generate JSON schema
        schema = self.output_type.model_json_schema()

        return ToolDefinition(
            name="final_result",
            description="Call this tool to provide the final structured result",
            parameters_json_schema=schema,
        )

    async def _process_response(
        self,
        response: ModelResponse,
        deps: Optional[AgentDepsT],
        messages: list[ModelMessage],
    ) -> ProcessResult:
        """Process model response and execute tools"""
        tool_returns = []
        final_output = None

        for part in response.parts:
            if isinstance(part, TextPart):
                # Text response
                if self.output_type == str:
                    final_output = part.content

            elif isinstance(part, ToolCallPart):
                # Tool call
                if part.tool_name == "final_result":
                    # This is the output tool
                    final_output = self.output_type(**part.args)
                else:
                    # Execute user tool
                    tool = self._get_tool(part.tool_name)
                    ctx = RunContext(deps=deps, messages=messages)

                    result = await tool.execute(ctx, part.args)

                    tool_returns.append(ToolReturnPart(
                        tool_name=part.tool_name,
                        content=str(result),
                        tool_call_id=part.tool_call_id,
                    ))

        return ProcessResult(
            is_final=final_output is not None,
            output=final_output,
            tool_returns=tool_returns,
        )

    def _get_tool(self, name: str) -> Tool:
        """Get tool by name"""
        for tool in self.tools:
            if tool.name == name:
                return tool
        raise ValueError(f"Tool {name} not found")

@dataclass
class ProcessResult:
    is_final: bool
    output: Any
    tool_returns: list[ToolReturnPart]

@dataclass
class Result(Generic[OutputDataT]):
    output: OutputDataT
    messages: list[ModelMessage]
```

**Simplified Implementation Notes**:
- Skip streaming (add in Phase 5)
- Skip dynamic system prompts (add in Phase 3)
- Skip result validators (add in Phase 3)
- Skip instrumentation/tracing
- Simple conversation loop (no graph execution initially)

---

### 5. GRAPH EXECUTION ENGINE (800-1,200 lines)

**Purpose**: State machine execution for complex agent workflows

**Reference**:
- `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/_agent_graph.py` (1,576 LOC)
- `/home/user/pydantic-ai/pydantic_graph/pydantic_graph/graph.py` (944 LOC)

#### Graph State & Nodes

```python
from dataclasses import dataclass
from typing import Union

@dataclass
class GraphAgentState:
    """State maintained across graph execution"""
    message_history: list[ModelMessage]
    retries: int = 0
    run_step: int = 0

@dataclass
class UserPromptNode:
    """First node: Prepare user prompt"""

    user_prompt: str
    instructions: str

    async def run(self, state: GraphAgentState, deps: GraphAgentDeps) -> ModelRequestNode:
        # Build ModelRequest with system prompt + user prompt
        parts = []

        if self.instructions:
            parts.append(SystemPromptPart(content=self.instructions))

        parts.append(UserPromptPart(content=self.user_prompt))

        state.message_history.append(ModelRequest(parts=parts))
        state.run_step += 1

        return ModelRequestNode()

@dataclass
class ModelRequestNode:
    """Second node: Make LLM request"""

    async def run(self, state: GraphAgentState, deps: GraphAgentDeps) -> CallToolsNode:
        # Get tools
        tools = deps.tool_manager.get_tool_definitions()

        # Make request
        response = await deps.model.request(
            messages=state.message_history,
            tools=tools,
            settings=deps.model_settings,
        )

        # Add to history
        state.message_history.append(response)
        state.run_step += 1

        return CallToolsNode()

@dataclass
class CallToolsNode:
    """Third node: Execute tools and validate output"""

    async def run(
        self,
        state: GraphAgentState,
        deps: GraphAgentDeps,
    ) -> Union[ModelRequestNode, End]:
        # Get last response
        response = state.message_history[-1]
        assert isinstance(response, ModelResponse)

        tool_returns = []
        final_result = None

        # Process each part
        for part in response.parts:
            if isinstance(part, TextPart):
                # Check if this is final output
                if deps.output_type == str:
                    final_result = part.content

            elif isinstance(part, ToolCallPart):
                if part.tool_name == "final_result":
                    # Validate with Pydantic
                    final_result = deps.output_type(**part.args)
                else:
                    # Execute tool
                    result = await deps.tool_manager.execute_tool(
                        tool_name=part.tool_name,
                        args=part.args,
                        ctx=RunContext(deps=deps.user_deps, messages=state.message_history),
                    )

                    tool_returns.append(ToolReturnPart(
                        tool_name=part.tool_name,
                        content=str(result),
                        tool_call_id=part.tool_call_id,
                    ))

        if final_result is not None:
            return End(FinalResult(
                output=final_result,
                messages=state.message_history,
            ))

        # Add tool returns to history
        if tool_returns:
            state.message_history.append(ModelRequest(parts=tool_returns))
            state.run_step += 1

        # Continue conversation
        return ModelRequestNode()

@dataclass
class End:
    """Terminal node"""
    result: FinalResult
```

**Simplified Implementation Notes**:
- Skip deferred tool execution (add in Phase 6)
- Skip history processors (add in Phase 4)
- Skip end strategy (early vs exhaustive)
- Simple linear execution (no parallel tool calls initially)

---

### 6. OUTPUT VALIDATION (300-500 lines)

**Purpose**: Validate and retry structured outputs

**Reference**: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/_output.py` (1,037 LOC)

#### Output Schema

```python
from pydantic import BaseModel, ValidationError
from typing import Generic, TypeVar

OutputDataT = TypeVar('OutputDataT')

class OutputSchema(Generic[OutputDataT]):
    """Schema for validating output"""

    def __init__(self, output_type: type[OutputDataT]):
        self.output_type = output_type

    def validate(self, data: Any) -> OutputDataT:
        """Validate output data"""
        if self.output_type == str:
            return str(data)

        # Pydantic model
        if isinstance(self.output_type, type) and issubclass(self.output_type, BaseModel):
            return self.output_type.model_validate(data)

        raise ValueError(f"Unsupported output type: {self.output_type}")

    def get_tool_schema(self) -> dict:
        """Get JSON schema for output tool"""
        if self.output_type == str:
            return {"type": "string"}

        return self.output_type.model_json_schema()
```

**Simplified Implementation Notes**:
- Skip custom result validators (add in Phase 3)
- Skip prompted output mode (text-based extraction)
- Skip native output mode (provider-specific structured output)
- Use only tool-based structured output

---

## Phased Implementation Timeline

### Phase 1: Foundation (Est. 4 commits, ~1,500 lines)

**Historical Context**: Based on early agent frameworks (LangChain 2022, AutoGPT 2023)

| Commit | Feature | ADR | Pydantic-AI Ref | Lines | Learning Focus |
|--------|---------|-----|-----------------|-------|----------------|
| 1.1 | Project setup + Message types | ADR-001 | messages.py:1-200 | 400 | Dataclass-based message system |
| 1.2 | Model interface + OpenAI impl | ADR-002 | models/__init__.py, models/openai.py | 500 | Abstract base class pattern |
| 1.3 | Simple Agent (text only) | ADR-003 | agent/__init__.py:90-250 | 400 | Generic types, sync/async |
| 1.4 | Basic conversation loop | ADR-004 | agent/__init__.py:250-400 | 200 | Message history management |

**Checkpoint 1**: Run a simple text-based conversation

**Example**:
```python
from mini_pydantic_ai import Agent, OpenAIModel

agent = Agent(
    model=OpenAIModel("gpt-4o"),
    instructions="You are a helpful assistant"
)

result = agent.run_sync("What is 2+2?")
print(result.output)  # "2+2 equals 4."
```

---

### Phase 2: Tool Calling (Est. 4 commits, ~1,500 lines)

**Historical Context**: Function calling introduced by OpenAI (June 2023)

| Commit | Feature | ADR | Pydantic-AI Ref | Lines | Learning Focus |
|--------|---------|-----|-----------------|-------|----------------|
| 2.1 | Tool definition & schema generation | ADR-005 | tools.py:1-200 | 350 | Pydantic schema from type hints |
| 2.2 | Tool decorator & registration | ADR-006 | tools.py:200-400 | 250 | Decorator pattern, function inspection |
| 2.3 | Tool execution in conversation | ADR-007 | _tool_manager.py | 450 | Async execution, error handling |
| 2.4 | RunContext & dependency injection | ADR-008 | tools.py:50-150 | 450 | Generic context passing |

**Checkpoint 2**: Agent can call tools

**Example**:
```python
agent = Agent(model=OpenAIModel("gpt-4o"))

@agent.tool
def calculator(a: int, b: int, op: str) -> int:
    """Perform calculation on two numbers"""
    if op == "add":
        return a + b
    elif op == "multiply":
        return a * b

result = agent.run_sync("What is 5 times 7?")
# Agent calls calculator(5, 7, "multiply") → 35
# Agent responds: "5 times 7 is 35"
```

---

### Phase 3: Structured Output (Est. 3 commits, ~1,000 lines)

**Historical Context**: Structured output support (Instructor library 2023, OpenAI native 2024)

| Commit | Feature | ADR | Pydantic-AI Ref | Lines | Learning Focus |
|--------|---------|-----|-----------------|-------|----------------|
| 3.1 | Output tool generation | ADR-009 | _output.py:1-300 | 350 | Tool-based structured output |
| 3.2 | Output validation & retries | ADR-010 | _output.py:300-600 | 400 | ValidationError handling |
| 3.3 | Result validators | ADR-011 | _output.py:600-900 | 250 | Custom validation logic |

**Checkpoint 3**: Agent returns validated Pydantic models

**Example**:
```python
from pydantic import BaseModel

class WeatherResponse(BaseModel):
    temperature: int
    condition: str
    humidity: int

agent = Agent(
    model=OpenAIModel("gpt-4o"),
    output_type=WeatherResponse,
)

result = agent.run_sync("What's the weather in SF?")
print(result.output.temperature)  # 65
print(result.output.condition)    # "sunny"
```

---

### Phase 4: Graph Execution (Est. 4 commits, ~1,500 lines)

**Historical Context**: LangGraph (2024), agentic workflows

| Commit | Feature | ADR | Pydantic-AI Ref | Lines | Learning Focus |
|--------|---------|-----|-----------------|-------|----------------|
| 4.1 | Graph state & nodes | ADR-012 | _agent_graph.py:1-200 | 400 | State machine pattern |
| 4.2 | UserPromptNode | ADR-013 | _agent_graph.py:180-300 | 300 | Dynamic system prompts |
| 4.3 | ModelRequestNode | ADR-014 | _agent_graph.py:400-600 | 400 | Request preparation |
| 4.4 | CallToolsNode | ADR-015 | _agent_graph.py:600-1000 | 400 | Tool orchestration |

**Checkpoint 4**: Refactor agent to use graph execution

**Example**:
```python
# Same API, different internal implementation
result = agent.run_sync("What's 2+2?")
# Now uses: UserPromptNode → ModelRequestNode → CallToolsNode → End
```

---

### Phase 5: Streaming (Est. 3 commits, ~1,200 lines)

**Historical Context**: Streaming responses for better UX (2023+)

| Commit | Feature | ADR | Pydantic-AI Ref | Lines | Learning Focus |
|--------|---------|-----|-----------------|-------|----------------|
| 5.1 | Streaming in OpenAI model | ADR-016 | models/openai.py:500-800 | 400 | Async generators |
| 5.2 | AgentStream & events | ADR-017 | result.py:400-700 | 500 | Event stream pattern |
| 5.3 | Partial validation | ADR-018 | _output.py:700-1000 | 300 | Incremental parsing |

**Checkpoint 5**: Stream agent responses

**Example**:
```python
async with agent.run_stream("Tell me a story") as stream:
    async for event in stream:
        if isinstance(event, TextPart):
            print(event.content, end="", flush=True)
```

---

### Phase 6: Advanced Features (Est. 3 commits, ~1,000 lines)

| Commit | Feature | ADR | Pydantic-AI Ref | Lines | Learning Focus |
|--------|---------|-----|-----------------|-------|----------------|
| 6.1 | TestModel for testing | ADR-019 | models/test.py | 400 | Deterministic testing |
| 6.2 | Usage tracking | ADR-020 | usage.py | 300 | Token counting, cost calc |
| 6.3 | Retry & error handling | ADR-021 | retries.py | 300 | Exponential backoff |

**Checkpoint 6**: Production-ready features

---

## Architecture Decision Records

### ADR-001: Message System Design

**Status**: Accepted
**Date**: Phase 1.1
**Pydantic-AI Reference**: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/messages.py`

#### Context
We need a way to represent conversations between users, the agent, and the LLM in a vendor-agnostic format.

#### Decision
Use dataclasses with discriminated unions for message parts:

```python
@dataclass
class SystemPromptPart:
    content: str
    part_kind: Literal['system-prompt'] = 'system-prompt'

@dataclass
class UserPromptPart:
    content: str
    part_kind: Literal['user-prompt'] = 'user-prompt'

# ... etc

ModelMessage = Union[ModelRequest, ModelResponse]
```

#### Rationale

**Why This Approach?**
1. **Type Safety**: Discriminated unions enable exhaustive pattern matching
2. **Vendor Agnostic**: Each provider translates to/from this format
3. **Extensible**: Easy to add new part types (FilePart, ThinkingPart, etc.)
4. **Serializable**: Dataclasses → JSON for persistence/debugging

**Alternatives Considered**
- **Alternative A: String-based messages** (like simple chatbot)
  - ❌ Lost structure, hard to handle tool calls
- **Alternative B: Provider-specific messages** (use OpenAI format directly)
  - ❌ Vendor lock-in, hard to switch providers

#### Pydantic-AI Comparison

**What Pydantic-AI Does**:
- 15+ message part types including multimodal (ImageUrl, VideoUrl, AudioUrl, DocumentUrl)
- Streaming delta types (TextPartDelta, ToolCallPartDelta)
- Caching hints (CachePoint for Anthropic prompt caching)
- Rich metadata (timestamps, dynamic refs, vendor-specific data)

**What We're Doing Differently**:
- 6 core part types (text only, no multimodal)
- No streaming deltas (add in Phase 5)
- No caching (advanced feature)
- Simpler metadata (only essentials)

#### Historical Evolution
- **Early chatbots (2020)**: Simple string messages
- **GPT-3.5 (2022)**: role + content format
- **Function calling (2023)**: Added tool messages
- **Multimodal (2024)**: Images, video, audio, documents
- **Pydantic-AI (2024)**: Unified vendor-agnostic format

#### Trade-offs

**Benefits**:
- ✅ Clear separation of request vs response parts
- ✅ Easy to inspect conversation history
- ✅ Type-safe pattern matching with `part_kind`

**Limitations**:
- ❌ Conversion overhead between formats
- ❌ May not support all provider-specific features

#### Learning Outcomes
After implementing this, you should understand:
1. Why discriminated unions are useful for variant types
2. How to convert between message formats
3. The structure of LLM conversations

#### References
- Pydantic-AI: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/messages.py:1-200`
- OpenAI API: https://platform.openai.com/docs/api-reference/chat
- Anthropic API: https://docs.anthropic.com/en/api/messages

#### Exercises
1. **Extend**: Add `FilePart` to support image URLs
2. **Debug**: We've introduced a bug where tool_call_id is missing. Find and fix it.
3. **Compare**: Read Pydantic-AI's `messages.py` and identify 5 features we're skipping

---

### ADR-002: Model Interface Design

**Status**: Accepted
**Date**: Phase 1.2
**Pydantic-AI Reference**: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/models/__init__.py`

#### Context
We need to support multiple LLM providers (OpenAI, Anthropic, Google, etc.) without coupling our agent code to any specific API.

#### Decision
Define an abstract `Model` base class with a single `request()` method:

```python
class Model(ABC):
    @abstractmethod
    async def request(
        self,
        messages: list[ModelMessage],
        tools: list[ToolDefinition],
        settings: Optional[ModelSettings] = None,
    ) -> ModelResponse:
        raise NotImplementedError
```

Each provider implements this interface and handles:
1. Converting our messages → provider format
2. Converting our tools → provider format
3. Making API request
4. Converting response → our format

#### Rationale

**Why This Approach?**
1. **Adapter Pattern**: Each provider is an adapter to our common interface
2. **Single Responsibility**: Provider classes only handle API communication
3. **Easy Testing**: Can swap in `TestModel` for deterministic tests
4. **Provider Independence**: Can switch providers without changing agent code

**Alternatives Considered**
- **Alternative A: Use LangChain's model abstraction**
  - ❌ Heavy dependency, opinionated design
- **Alternative B: Direct API calls in agent**
  - ❌ Tight coupling, hard to test

#### Pydantic-AI Comparison

**What Pydantic-AI Does**:
- 18+ provider implementations
- Streaming support with `request_stream()`
- Instrumentation with OpenTelemetry
- Model string parsing (`"openai:gpt-4o"` → OpenAIModel)
- Usage tracking (tokens, cost)
- Retry logic built into models

**What We're Doing Differently**:
- 1-2 providers (OpenAI + TestModel)
- No streaming initially
- No instrumentation
- Direct model instantiation
- No usage tracking yet
- No retry logic yet

#### Code Example

```python
# Our implementation
class OpenAIModel(Model):
    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name
        self.client = openai.AsyncOpenAI()

    async def request(self, messages, tools, settings):
        # Convert messages
        openai_messages = self._convert_messages(messages)

        # Convert tools
        openai_tools = self._convert_tools(tools)

        # Make request
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=openai_messages,
            tools=openai_tools if openai_tools else None,
            **self._settings_to_kwargs(settings),
        )

        # Convert response
        return self._convert_response(response)

    def _convert_messages(self, messages: list[ModelMessage]) -> list[dict]:
        """Convert our message format to OpenAI's"""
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
                # Convert response to assistant message
                content = ""
                tool_calls = []
                for part in msg.parts:
                    if isinstance(part, TextPart):
                        content += part.content
                    elif isinstance(part, ToolCallPart):
                        tool_calls.append({
                            "id": part.tool_call_id,
                            "type": "function",
                            "function": {
                                "name": part.tool_name,
                                "arguments": json.dumps(part.args),
                            }
                        })

                message = {"role": "assistant"}
                if content:
                    message["content"] = content
                if tool_calls:
                    message["tool_calls"] = tool_calls

                result.append(message)

        return result

    def _convert_tools(self, tools: list[ToolDefinition]) -> list[dict]:
        """Convert our tool format to OpenAI's"""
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

#### Historical Evolution
- **Early (2020-2022)**: Direct API calls, no abstraction
- **LangChain (2022)**: Heavy abstraction with LLM base class
- **Instructor (2023)**: Lightweight wrapper for structured output
- **LiteLLM (2023)**: Unified API across providers
- **Pydantic-AI (2024)**: Type-safe, Pydantic-based abstraction

#### Trade-offs

**Benefits**:
- ✅ Easy to add new providers
- ✅ Easy to test (mock/stub models)
- ✅ Provider-agnostic agent code

**Limitations**:
- ❌ May not expose all provider-specific features
- ❌ Conversion overhead

#### Learning Outcomes
1. Understand the Adapter pattern
2. Learn OpenAI's API structure
3. Practice async/await in Python
4. Understand message format conversions

#### References
- Pydantic-AI: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/models/openai.py`
- OpenAI API: https://platform.openai.com/docs/api-reference/chat/create
- GoF Design Patterns: Adapter pattern

#### Exercises
1. **Implement**: Add support for Anthropic's API
2. **Debug**: The tool_calls aren't being parsed correctly. Find the issue.
3. **Extend**: Add retry logic for rate limit errors (status code 429)

---

### ADR-003: Tool System with Dependency Injection

**Status**: Accepted
**Date**: Phase 2
**Pydantic-AI Reference**: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/tools.py`

#### Context
Agents need to call Python functions (tools) to retrieve data or perform actions. Tools often need access to external dependencies (databases, API clients, etc.) that vary per agent run.

#### Decision
Use generic `RunContext[AgentDepsT]` for dependency injection:

```python
@dataclass
class RunContext(Generic[AgentDepsT]):
    deps: AgentDepsT
    messages: list[ModelMessage]

@agent.tool
async def get_user_info(ctx: RunContext[MyDeps], user_id: int) -> dict:
    # Access dependencies via ctx.deps
    return await ctx.deps.database.get_user(user_id)
```

Tool functions:
- Can have `ctx: RunContext[DepsT]` as first parameter
- Other parameters become tool schema (sent to LLM)
- Return value is converted to string and sent back to LLM

#### Rationale

**Why This Approach?**
1. **Type Safety**: Generic `RunContext` preserves dependency types
2. **Testability**: Easy to inject mock dependencies
3. **Flexibility**: Each run can have different dependencies
4. **Clear Separation**: Tool parameters vs. dependencies

**Alternatives Considered**
- **Alternative A: Global state/singletons**
  - ❌ Hard to test, not thread-safe
- **Alternative B: Pass dependencies as tool parameters**
  - ❌ Exposes implementation details to LLM

#### Pydantic-AI Comparison

**What Pydantic-AI Does**:
- Full Pydantic validation of tool arguments
- Automatic JSON schema generation from type hints
- Support for sync/async tools
- Tool preparation functions (modify tools per-run)
- Retry logic for tool execution
- Deferred/approval-required tools
- Complex toolset system (combined, filtered, prefixed, etc.)

**What We're Doing Differently**:
- Simple Pydantic validation
- Basic schema generation
- Sync/async support
- No preparation functions initially
- No retry logic initially
- No toolset system initially

#### Code Example

```python
from dataclasses import dataclass
from typing import TypeVar

AgentDepsT = TypeVar('AgentDepsT')

@dataclass
class RunContext(Generic[AgentDepsT]):
    deps: AgentDepsT
    messages: list[ModelMessage]

# Usage
@dataclass
class DatabaseDeps:
    db_conn: DatabaseConnection
    api_key: str

agent = Agent(model=OpenAIModel("gpt-4o"))

@agent.tool
async def query_database(
    ctx: RunContext[DatabaseDeps],
    query: str,
    limit: int = 10,
) -> list[dict]:
    """Execute a database query and return results"""
    return await ctx.deps.db_conn.execute(query, limit=limit)

# Running with dependencies
deps = DatabaseDeps(
    db_conn=DatabaseConnection("postgres://..."),
    api_key="sk-..."
)

result = await agent.run("How many users do we have?", deps=deps)
# Agent calls query_database(query="SELECT COUNT(*) FROM users")
```

#### Historical Evolution
- **Early agents (2022)**: No dependency injection, global state
- **LangChain (2023)**: Callbacks and config for dependencies
- **AutoGPT (2023)**: Plugin system with dependencies
- **Pydantic-AI (2024)**: Type-safe `RunContext` with generics

#### Trade-offs

**Benefits**:
- ✅ Type-safe dependency access
- ✅ Easy to test with mock dependencies
- ✅ No global state

**Limitations**:
- ❌ Requires understanding of Python generics
- ❌ More boilerplate than global state

#### Learning Outcomes
1. Understand dependency injection pattern
2. Learn Python generics and TypeVar
3. Practice Pydantic schema generation
4. Understand function introspection with `inspect`

#### References
- Pydantic-AI: `/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/tools.py`
- FastAPI: Similar dependency injection pattern
- Martin Fowler: Dependency Injection pattern

#### Exercises
1. **Implement**: Add validation for tool arguments using Pydantic
2. **Extend**: Support tools that don't take `RunContext` (plain functions)
3. **Debug**: Tool calls are failing with "missing context". Find the issue.

---

## Learning Checkpoints

### Phase 1 Checkpoint: Message System

#### Self-Assessment Quiz

**Conceptual Understanding**:
1. **Question**: Why do we use discriminated unions for message parts?
   - **Answer**: To enable type-safe pattern matching and clear distinction between different message types at runtime
   - **Reference**: ADR-001

2. **Question**: What's the difference between `ModelRequest` and `ModelResponse`?
   - **Answer**: `ModelRequest` contains parts sent TO the model (system/user/tool return), `ModelResponse` contains parts FROM the model (text/tool call)
   - **Reference**: messages.py design

3. **Question**: Why do we use dataclasses instead of Pydantic models for messages?
   - **Answer**: Simpler, lighter weight, no validation needed (internal data structure). Pydantic used for external data (tool args, output)

#### Hands-On Exercises

**Exercise 1: Add FilePart Support**
- **Task**: Extend message system to support image URLs
- **Difficulty**: ⭐⭐☆☆☆
- **Estimated Time**: 30 minutes
- **Learning Goal**: Practice extending message types

**Starter Code**:
```python
@dataclass
class ImageUrl:
    url: str
    media_type: str = "image/jpeg"

@dataclass
class FilePart:
    # Your implementation here
    pass
```

**Hints**:
- Look at how Pydantic-AI implements `FilePart` in `messages.py:450-550`
- Need to handle both URL and inline data
- Consider adding to `UserPromptPart` content

**Exercise 2: Message History Debugger**
- **Task**: Write a function that pretty-prints message history
- **Difficulty**: ⭐⭐☆☆☆
- **Code**:
```python
def print_message_history(messages: list[ModelMessage]) -> None:
    """Print message history in readable format"""
    # Your implementation
    pass
```

**Expected Output**:
```
Turn 1: USER
  What is 2+2?

Turn 2: ASSISTANT
  The answer is 4.

Turn 3: USER
  Use the calculator tool

Turn 4: ASSISTANT (tool call)
  calculator(a=2, b=2, op="add")

Turn 5: TOOL RETURN
  calculator → 4

Turn 6: ASSISTANT
  Using the calculator, I can confirm 2+2 = 4.
```

#### Comparative Analysis

| Aspect | Mini-Pydantic-AI | Real Pydantic-AI | Why Different? |
|--------|------------------|------------------|----------------|
| Lines of code | ~400 | 1,842 | We skip multimodal, streaming deltas, caching |
| Message parts | 6 | 15+ | Only text, no images/video/audio/documents |
| Metadata | Minimal | Rich | No timestamps, dynamic refs, vendor metadata |
| Serialization | JSON | Pydantic | Simpler, less validation |

#### Performance Benchmark
Run `pytest tests/test_messages.py -v --benchmark` and observe:
- **Expectation**: Fast message creation (~1μs per message)
- **Bottleneck**: JSON serialization if needed
- **Pydantic-AI's Solution**: Lazy evaluation, minimal copies

#### Next Steps
Before moving to Phase 2, ensure you can:
- [ ] Explain the message flow in a multi-turn conversation
- [ ] Add a new message part type
- [ ] Convert between our format and OpenAI format
- [ ] Debug message history issues

---

### Phase 2 Checkpoint: Tool Calling

#### Self-Assessment Quiz

**Conceptual Understanding**:
1. **Question**: How does the agent know what tools are available?
   - **Answer**: Tool definitions (name, description, JSON schema) are sent to the LLM in each request
   - **Reference**: ADR-006

2. **Question**: Why do we generate JSON schema from type hints?
   - **Answer**: LLM needs to know parameter types to call tools correctly. Type hints → Pydantic model → JSON schema
   - **Reference**: Tool system design

3. **Question**: What happens if the LLM provides invalid tool arguments?
   - **Answer**: Pydantic validation fails, error is sent back to LLM as RetryPromptPart for self-correction
   - **Reference**: Tool execution flow

#### Hands-On Exercises

**Exercise 1: Implement Calculator Tool**
- **Task**: Create a working calculator tool
- **Difficulty**: ⭐⭐☆☆☆
- **Code**:
```python
agent = Agent(model=OpenAIModel("gpt-4o"))

@agent.tool
def calculator(a: float, b: float, op: str) -> float:
    """Perform arithmetic operation on two numbers

    Args:
        a: First number
        b: Second number
        op: Operation (add, subtract, multiply, divide)
    """
    # Your implementation
    pass

# Test
result = agent.run_sync("What is 15 times 7?")
assert "105" in result.output
```

**Exercise 2: Weather Agent with Dependencies**
- **Task**: Build an agent that fetches weather data
- **Difficulty**: ⭐⭐⭐☆☆
- **Code**:
```python
from dataclasses import dataclass
import httpx

@dataclass
class WeatherDeps:
    api_key: str
    http_client: httpx.AsyncClient

agent = Agent(model=OpenAIModel("gpt-4o"))

@agent.tool
async def get_weather(ctx: RunContext[WeatherDeps], city: str) -> dict:
    """Get current weather for a city"""
    # Use ctx.deps.api_key and ctx.deps.http_client
    # Your implementation
    pass

# Test
deps = WeatherDeps(api_key="...", http_client=httpx.AsyncClient())
result = await agent.run("What's the weather in Paris?", deps=deps)
```

**Exercise 3: Debug Tool Execution**
- **Task**: Fix the broken tool execution
- **Difficulty**: ⭐⭐⭐☆☆
- **Bug**: Tools aren't being called even though the agent wants to call them
- **Code**:
```python
# This code has a bug - find and fix it
agent = Agent(model=OpenAIModel("gpt-4o"))

@agent.tool
def get_time() -> str:
    """Get current time"""
    return datetime.now().isoformat()

# This should call get_time() but doesn't
result = agent.run_sync("What time is it?")
```

**Hints**:
- Check tool registration
- Verify tool schema generation
- Inspect message history

#### Comparative Analysis

| Aspect | Mini-Pydantic-AI | Real Pydantic-AI | Why Different? |
|--------|------------------|------------------|----------------|
| Tool execution | Sequential | Parallel + sequential | Simpler for MVP |
| Error handling | Basic retry | Advanced (max retries, backoff) | Phase 6 feature |
| Toolsets | Single list | Combined, filtered, prefixed, etc. | Advanced feature |
| Validation | Pydantic | Pydantic + custom | MVP sufficient |

#### Next Steps
Before moving to Phase 3, ensure you can:
- [ ] Create tools with various parameter types
- [ ] Use RunContext for dependency injection
- [ ] Debug tool execution failures
- [ ] Understand JSON schema generation

---

## References

### Pydantic-AI Source Code

**Core Framework** (`/home/user/pydantic-ai/pydantic_ai_slim/pydantic_ai/`):
- `messages.py` (1,842 LOC) - Message system
- `agent/__init__.py` (1,630 LOC) - Agent class
- `agent/abstract.py` (1,376 LOC) - Agent interface
- `_agent_graph.py` (1,576 LOC) - Graph execution
- `tools.py` (561 LOC) - Tool system
- `_tool_manager.py` (304 LOC) - Tool execution
- `_output.py` (1,037 LOC) - Output validation
- `result.py` (976 LOC) - Result handling
- `models/__init__.py` (1,015 LOC) - Model interface
- `models/openai.py` (2,335 LOC) - OpenAI implementation

**Graph Engine** (`/home/user/pydantic-ai/pydantic_graph/`):
- `graph.py` (944 LOC) - Graph definition
- `nodes.py` (218 LOC) - Node base classes

**Evaluation** (`/home/user/pydantic-ai/pydantic_evals/`):
- Dataset and evaluator system

### External Resources

**Documentation**:
- Pydantic-AI Docs: https://ai.pydantic.dev/
- Pydantic Core: https://docs.pydantic.dev/

**API References**:
- OpenAI API: https://platform.openai.com/docs/api-reference
- Anthropic API: https://docs.anthropic.com/en/api/messages
- Google Gemini API: https://ai.google.dev/api/python/google/generativeai

**Design Patterns**:
- Gang of Four: Adapter, Strategy, Observer patterns
- Dependency Injection: Martin Fowler's articles

**Academic Papers**:
- "ReAct: Synergizing Reasoning and Acting in Language Models" (2023)
- "Function Calling and Tool Use in LLMs" (OpenAI Research)

### Git History

**Key Commits**:
- Graph-based execution refactoring
- Anthropic prompt caching (#3363)
- AgentRun iteration API (#3354)
- Multi-provider support expansion

---

## File Organization for Mini-Pydantic-AI

```
mini-pydantic-ai/
├── README.md                    # Project overview
├── LEARNING_GUIDE.md            # This document
├── HISTORICAL_TIMELINE.md       # Maps commits to evolution
│
├── docs/
│   ├── adrs/                    # Architecture Decision Records
│   │   ├── ADR-001-message-system.md
│   │   ├── ADR-002-model-interface.md
│   │   └── ...
│   │
│   ├── comparisons/             # Mini vs Real
│   │   ├── message-comparison.md
│   │   ├── agent-comparison.md
│   │   └── ...
│   │
│   ├── diagrams/                # Visual architecture
│   │   ├── data-flow.svg
│   │   ├── graph-execution.svg
│   │   └── ...
│   │
│   ├── checkpoints/             # Learning checkpoints
│   │   ├── phase1-checkpoint.md
│   │   ├── phase2-checkpoint.md
│   │   └── ...
│   │
│   └── references/              # External resources
│       ├── pydantic-ai-refs.md
│       ├── openai-api.md
│       └── papers.md
│
├── src/
│   ├── mini_pydantic_ai/
│   │   ├── __init__.py
│   │   ├── messages.py          # Phase 1.1 (400 lines)
│   │   ├── models/
│   │   │   ├── __init__.py      # Phase 1.2 (200 lines)
│   │   │   ├── openai.py        # Phase 1.2 (300 lines)
│   │   │   └── test.py          # Phase 6.1 (400 lines)
│   │   ├── tools.py             # Phase 2 (600 lines)
│   │   ├── agent.py             # Phase 1.3-1.4 (600 lines)
│   │   ├── output.py            # Phase 3 (500 lines)
│   │   ├── graph.py             # Phase 4 (1200 lines)
│   │   ├── result.py            # Phase 3 (300 lines)
│   │   └── usage.py             # Phase 6.2 (300 lines)
│   │
│   └── examples/
│       ├── 01_simple_chat.py
│       ├── 02_calculator.py
│       ├── 03_weather_agent.py
│       ├── 04_structured_output.py
│       └── 05_streaming.py
│
├── tests/
│   ├── test_messages.py
│   ├── test_models.py
│   ├── test_tools.py
│   ├── test_agent.py
│   └── test_integration.py
│
├── exercises/
│   ├── phase1/
│   │   ├── exercise1_add_file_part.py
│   │   └── exercise2_message_debugger.py
│   ├── phase2/
│   │   ├── exercise1_calculator.py
│   │   └── exercise2_weather_agent.py
│   └── ...
│
└── tools/
    ├── visualizer/              # Message history visualizer
    ├── debugger/                # Step-through debugger
    └── benchmarks/              # Performance comparisons
```

---

## Success Criteria

After completing this learning project, you will:

1. **Understand GenAI Agent Architecture**:
   - Message-based conversation systems
   - Tool calling and function execution
   - Structured output validation
   - State machine execution patterns

2. **Master Key Python Patterns**:
   - Generic types and TypeVars
   - Async/await programming
   - Decorator patterns
   - Dependency injection
   - Abstract base classes

3. **Learn Pydantic Deeply**:
   - Schema generation from type hints
   - Validation and error handling
   - JSON schema conversion
   - Model composition

4. **Understand LLM APIs**:
   - Message formats (OpenAI, Anthropic, etc.)
   - Tool/function calling protocols
   - Streaming responses
   - Token usage and costs

5. **Build Production Systems**:
   - Error handling and retries
   - Testing strategies
   - Type safety
   - Observability

---

## Next Steps

Ready to start building? Follow these steps:

1. **Read the guide**: Understand the architecture and phased approach
2. **Set up environment**: Python 3.10+, install dependencies
3. **Start with Phase 1**: Implement message system and basic agent
4. **Use ADRs**: Document your design decisions
5. **Complete checkpoints**: Verify understanding after each phase
6. **Compare with Pydantic-AI**: Read the real implementation
7. **Extend**: Add features beyond the MVP

**Let's build! 🚀**
