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


def test_openai_compatible_llm_payload_and_response():
    from agent import Message, OpenAICompatibleLLM

    captured = {}

    def fake_transport(url, headers, payload):
        captured["url"] = url
        captured["headers"] = headers
        captured["payload"] = payload
        return {"choices": [{"message": {"content": "42"}}]}

    llm = OpenAICompatibleLLM(
        api_key="test-key",
        model="demo-model",
        base_url="https://example.test/v1/chat/completions",
        transport=fake_transport,
    )
    reply = llm.generate([
        Message(role="user", content="What is 6 * 7?"),
        Message(role="tool", content="Observation: 42"),
    ])

    assert reply == "42"
    assert captured["headers"]["Authorization"] == "Bearer test-key"
    assert captured["payload"]["model"] == "demo-model"
    assert captured["payload"]["messages"][1]["role"] == "user"


def test_openai_compatible_llm_requires_api_key(monkeypatch):
    import pytest
    from agent import OpenAICompatibleLLM

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        OpenAICompatibleLLM.from_env()


def test_agent_saves_and_loads_session(tmp_path):
    session_file = tmp_path / "chat.json"

    bot1 = Agent(llm=MockLLM(), system_prompt="Remember me")
    bot1.step("First message")
    bot1.save(session_file)

    bot2 = Agent(llm=MockLLM(), system_prompt="Different prompt")
    assert bot2.load(session_file) is True
    assert bot2.history == bot1.history
    assert len(bot2.history) == 3


def test_load_missing_session_returns_false(tmp_path):
    bot = Agent(llm=MockLLM())
    assert bot.load(tmp_path / "does_not_exist.json") is False
