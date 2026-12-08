
## TESTS
- from `backend\`: `uv run pytest` (for all tests), `uv run tests/unit` or `uv run tests/integration` for unit or integration tests.

## HANDLES TO CUSTOMIZE
  - The LLM provider: src/agent/adapters/lmm.y
  - The agent graph topology (currently a simple ReAct): src/agent/core/grah.py
  - The tools: 
    - The business logics: src/agent/finance/
    - The tools that use those logics: src/agent/tools/tools.py

## FIXED (MORE OR LESS) COMPONENTS
  - The translation layer between LangGraph and MLflow ResponsesAgent: `src/agent/serving/translate_stateful.py`
  - The MLflow serving architecture: the rest in `src/agent/serving/`


## ARCHITECTURE
Draft sketches of the serving layers. `handlers.py` and `start_server.py` are planned and do not exist yet. Update these as the code evolves.

### View 1: layers and dependency direction
```
  Client (UI, curl, Databricks)
        │  POST {"input": [...], "stream": true|false}
        ▼
┌──────────────────────────────────────────────────────────┐
│ serving/                       needs mlflow (optional)   │
│                                                          │
│  start_server.py ── AgentServer ("ResponsesAgent")       │
│        │              builds the agent ONCE at startup   │
│        ▼                                                 │
│  handlers.py        @invoke  ─┐    @stream ─┐             │
│  (inbound adapter)            │             │             │
│        ▼                      ▼             ▼             │
│  runner.py (AgentRunner)   run()      run_stream()       │
│  (orchestrator)              └── folds ◄── yields events │
│        │                                                 │
│        ▼  uses                                           │
│  translate_stateful.py                                   │
│  (adapter / anti-corruption layer)                       │
│    request_to_graph_input · get_thread_id                │
│    process_agent_astream_events                          │
└───────────────────────────┬──────────────────────────────┘
                            │ depends on (never the reverse)
                            ▼
┌──────────────────────────────────────────────────────────┐
│ core/graph.py   init_agent() → CompiledStateGraph        │
│ (knows nothing about MLflow or HTTP)                     │
└───────────────────────────┬──────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────┐
│ adapters/llm.py   outbound adapter → Azure OpenAI        │
│ tools/, finance/  tools the graph calls                  │
└──────────────────────────────────────────────────────────┘
```

### View 2: one request, step by step
```
ResponsesAgentRequest
        │
        ▼
 translate: request_to_graph_input ──► {"messages": [HumanMessage]}
 translate: get_thread_id          ──► thread_id (conversation_id)
        │
        ▼
 runner: agent.astream(input, thread_id, stream_mode=["updates","messages"])
        │
        ▼   LangGraph chunks
        │   ("messages", (AIMessageChunk, meta))   ← token pieces
        │   ("updates",  {node: {"messages": [...]}})  ← finished messages
        ▼
 translate: process_agent_astream_events
        │   messages chunk ──► response.output_text.delta
        │   updates        ──► response.output_item.done
        ▼
 ResponsesAgentStreamEvent  ───────┬────────────────────────┐
                                   │                        │
                       run_stream() │            run() collects only
                       yields every │            the output_item.done
                       event (SSE)  │            items
                                   ▼                        ▼
                         @stream handler              @invoke handler
                         "stream": true               "stream": false
                                   │                        │
                                   ▼                        ▼
                          event-by-event reply     ResponsesAgentResponse
                                                   (output=[items])
```

## TODO:

- [ ] Document the two ARCHITECTURE views above properly: View 1 (layers and dependencies) as a C4 model diagram (Container or Component level), and View 2 (one request, streaming vs non-streaming) as a UML sequence diagram. Use a text-based tool so the diagrams live in git (Mermaid in this README, or PlantUML). Keep updating both as the server code is added.
- [ ] Add `@lru_cache` to `get_llm()` in `src/agent/adapters/llm.py` so the Azure client is built once and reused. Do this once `get_llm()` is called from more than one place. Remember `get_llm.cache_clear()` in tests that change env vars.
- [ ] Surface agent output in tests without `print`: use standard `logging` (e.g. log the full conversation in the `ask()` helper in `tests/integration/test_graph.py`) and enable `log_cli = true` / `log_cli_level = "INFO"` under `[tool.pytest.ini_options]` in `pyproject.toml`. Alternatives: LangSmith tracing (`LANGSMITH_TRACING=true`), or the VS Code debugger for a single test.
- [ ] Study pytest fixtures (`@pytest.fixture`, `conftest.py`, scopes, `yield` teardown, `--setup-show`). Benefits:
  - Reusable setup: define once (e.g. the `agent` fixture), inject into any test by parameter name.
  - Less duplication: shared setup lives in one place, tests stay short.
  - Isolation: function scope gives each test fresh state (e.g. its own `InMemorySaver`).
  - Lazy and conditional: setup only runs when a test requests it, so skipped tests never pay for it (e.g. the lazy graph import).
  - Cleanup: `yield` fixtures run teardown even when the test fails.
  - Composable: fixtures can depend on other fixtures (e.g. `monkeypatch`).
  - Shareable: put them in `conftest.py` to use across files without imports.
- [ ] Study the I/O data schemas behind the serving translation layer (`src/agent/serving/translate_stateful.py`):
  - MLflow ResponsesAgent
    - [ ] `ResponsesAgentRequest`: `input` item shapes (message vs `function_call` / `function_call_output`; `content` as str vs list of parts), `context` (`conversation_id`, `user_id`), `custom_inputs`, `tools`. Confirm how `get_thread_id` and `request_to_graph_input` should read them.
    - [ ] `ResponsesAgentResponse`: `output` items, `custom_outputs`.
    - [ ] `ResponsesAgentStreamEvent`: `response.output_text.delta` vs `response.output_item.done`; which fields each carries (`delta`, `item`, `item_id`).
    - [ ] Does the delta `item_id` match the final `output_item.done` item id? (Databricks docs say they should share one.) Check with `model_dump()` in `scripts/demo_runner.py`.
    - [ ] Read the source of the helpers we rely on in `mlflow.types.responses`: `output_to_responses_items_stream`, `create_text_delta`, `to_chat_completions_input`. See how they map LangChain messages, tool calls and ids.
  - LangGraph
    - [ ] `astream` with `stream_mode=["updates", "messages"]`: the `(mode, payload)` tuple shapes, and what `updates` contains per node (`{node: {"messages": [...]}}`, `None` updates, `__interrupt__` entries for human-in-the-loop).
    - [ ] `messages` mode: `(AIMessageChunk, metadata)`. Do token deltas still appear when graph nodes use sync `.invoke` vs `ainvoke`? Chunk `content` as str vs list of parts, and tool-call chunks.
    - [ ] State and checkpointer: how `messages: Annotated[list, operator.add]` plus a `thread_id` checkpointer accumulate history, and why only the latest user message is sent (stateful) vs. the whole history (stateless).
    - [ ] Other `stream_mode` values (`values`, `custom`, `checkpoints`) and `subgraphs=True` (3-tuples would break `async for mode, payload`).
  - [ ] Write a short mapping table (LangGraph message/chunk -> Responses item/event) here once the above is understood.
