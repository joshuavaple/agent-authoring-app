from mlflow.genai.agent_server import AgentServer
from agent.core.graph import init_agent
from agent.serving import handler
from agent.serving.runner import AgentRunner


handler.configure(AgentRunner(init_agent()))

agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=True)

app = agent_server.app

def main() -> None:
    agent_server.run(app_import_string="agent.serving.start_server:app")


if __name__ == "__main__":
    main()