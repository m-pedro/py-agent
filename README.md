# py-agent

A modular Python AI agent built step-by-step from scratch.

## Progress

- [x] **Step 1:** Core `Agent` loop, `Message` history, `MockLLM` backend, and unit tests
- [x] **Step 2:** Tool registry & ReAct execution loop
- [x] **Step 3:** Live LLM API provider integration
- [ ] **Step 4:** Interactive CLI & persistent memory

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest
python -m pytest -v
