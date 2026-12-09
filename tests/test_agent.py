from agent import Agent, MockLLM, default_registry


def test_agent_records_conversation_history():
    bot = Agent(llm=MockLLM(), system_prompt="Test prompt")

    first = bot.step("Hello")
    second = bot.step("How are you?")

    assert "Hello" in first
    assert "How are you?" in second
    assert len(bot.history) == 5
    assert bot.history[0].role == "system"
    assert bot.history[-1].role == "assistant"


def test_tool_registry_calculator_and_errors():
    registry = default_registry()
    assert registry.run("calculator", "2 + 3 * 4") == "14"
    assert "unknown tool" in registry.run("missing", "")
    assert registry.run("clock", "").endswith("+00:00")


def test_agent_react_loop_executes_tool():
    bot = Agent(llm=MockLLM(), tools=default_registry())
    reply = bot.step("calc: (10 + 5) * 2")

    assert reply == "Final Answer: 30"
    roles = [m.role for m in bot.history]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert bot.history[3].content == "Observation: 30"
