from agent.serving.runner import AgentRunner
from mlflow.genai.agent_server import invoke, stream
from typing import AsyncGenerator
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)


# an empty runner slot
_runner: AgentRunner | None = None


def configure(runner: AgentRunner) -> None:
    global _runner  # fill the slot with a global
    _runner = runner

def _get_runner() -> AgentRunner:
    if _runner is None:
        raise RuntimeError("AgentRunner is not configured.")
    return _runner

@invoke()
async def invoke_handler(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    return await _get_runner().run(request)

@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    async for e in _get_runner().run_stream(request):
        yield e