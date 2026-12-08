from agent import Agent, MockLLM


def test_agent_records_conversation_history():
    bot = Agent(llm=MockLLM(), system_prompt="Test prompt")

    first = bot.step("Hello")
    second = bot.step("How are you?")

    assert "Hello" in first
    assert "How are you?" in second
    assert len(bot.history) == 5  # 1 system + 2 user + 2 assistant
    assert bot.history[0].role == "system"
    assert bot.history[-1].role == "assistant"
