import os
import sys

from agent.core import Agent, MockLLM
from agent.providers import OpenAICompatibleLLM
from agent.tools import default_registry

SYSTEM_PROMPT = (
    "You are a helpful AI agent. When you need a tool, respond with a line "
    "in the exact format: Action: tool_name(argument). Otherwise, answer directly."
)


def main() -> int:
    if os.environ.get("LLM_API_KEY"):
        llm = OpenAICompatibleLLM.from_env()
        print(f"py-agent ready (model: {llm.model}). Type 'exit' to quit.")
    else:
        llm = MockLLM()
        print("py-agent ready (MockLLM — set LLM_API_KEY for a live model). Type 'exit' to quit.")

    bot = Agent(llm=llm, system_prompt=SYSTEM_PROMPT, tools=default_registry())

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return 0

        reply = bot.step(user_input)
        print(f"Agent: {reply}")


if __name__ == "__main__":
    sys.exit(main())
