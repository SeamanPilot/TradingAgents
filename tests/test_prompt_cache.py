"""Repeated prompt text is sent so that Anthropic can cache it, and nowhere else.

A cache hit needs the same bytes from the start of the request, so these check
the requests the client would send rather than the prompts the agents build.
"""

import json
from types import SimpleNamespace

import pytest
from anthropic.types import Message
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from cli.display import format_cached
from cli.stats_handler import StatsCallbackHandler
from tradingagents.agents import (
    create_aggressive_debator,
    create_bear_researcher,
    create_bull_researcher,
    create_conservative_debator,
    create_neutral_debator,
    create_trader,
)
from tradingagents.agents.analysts.market_analyst import TOOLS
from tradingagents.agents.analysts.turn import WRAP_UP, take_turn
from tradingagents.agents.prompt_cache import CACHE_CONTROL, shared_prefix_prompt
from tradingagents.llm_clients.anthropic_client import NormalizedChatAnthropic

DEBATERS = [create_bull_researcher, create_bear_researcher, create_aggressive_debator,
            create_conservative_debator, create_neutral_debator]


@pytest.fixture
def sent(monkeypatch):
    """The request payloads, answered with a tool call wherever tools are offered."""
    payloads = []

    def create(self, payload):
        payloads.append(json.loads(json.dumps(payload)))
        content = [{"type": "text", "text": "reply"}]
        if payload.get("tools"):
            content.append({"type": "tool_use", "id": f"toolu_{len(payloads)}",
                            "name": payload["tools"][0]["name"], "input": {}})
        message = Message.model_validate({
            "id": "msg", "type": "message", "role": "assistant", "model": "claude-sonnet-5",
            "content": content, "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })
        return SimpleNamespace(parse=lambda: message, headers={})

    monkeypatch.setattr(NormalizedChatAnthropic, "_create", create)
    return payloads


def _llm(base_url="https://api.anthropic.com/"):
    return NormalizedChatAnthropic(model="claude-sonnet-5", api_key="x", base_url=base_url)


def _state():
    return {
        "company_of_interest": "NVDA", "trade_date": "2026-12-30", "asset_type": "stock",
        "market_report": "MARKET", "sentiment_report": "SENTIMENT", "news_report": "NEWS",
        "fundamentals_report": "FUNDAMENTALS", "investment_plan": "PLAN",
        "trader_investment_plan": "TRADE",
        "investment_debate_state": {"history": "", "count": 0},
        "risk_debate_state": {"history": "", "count": 0},
    }


@pytest.mark.unit
def test_every_debater_opens_with_the_same_cached_reports(sent):
    state = _state()
    for create in DEBATERS:
        state |= create(_llm())(state)

    assert len(sent) == 5
    firsts = [p["messages"][0]["content"][0] for p in sent]
    assert all(block == firsts[0] for block in firsts)
    assert firsts[0]["cache_control"] == CACHE_CONTROL
    for report in ("MARKET", "SENTIMENT", "NEWS", "FUNDAMENTALS"):
        assert report in firsts[0]["text"]
    # Nothing may stand ahead of the block that differs between the calls.
    assert not any(p.get("system") or p.get("tools") for p in sent)
    # What changes from call to call is not written to the cache.
    assert all("cache_control" not in p["messages"][0]["content"][1] for p in sent)
    assert not any("cache_control" in p for p in sent)


@pytest.mark.unit
def test_an_analyst_turn_resends_the_previous_turn_unchanged(sent):
    prompt = ChatPromptTemplate.from_messages([("system", "brief"), MessagesPlaceholder("messages")])
    messages = [HumanMessage("NVDA")]
    for _ in range(3):
        reply, _ = take_turn(prompt, _llm(), TOOLS, messages)
        call = reply.tool_calls[0]
        messages = [*messages, reply, {"role": "tool", "content": "data", "tool_call_id": call["id"]}]

    assert all(p["cache_control"] == CACHE_CONTROL for p in sent)
    for before, after in zip(sent, sent[1:], strict=False):
        assert after["tools"] == before["tools"]
        assert after["system"] == before["system"]
        assert after["messages"][:len(before["messages"])] == before["messages"]


@pytest.mark.unit
def test_calls_nothing_repeats_are_not_cached(sent):
    """A cache write costs more than plain input, so a one-off call goes without."""
    prompt = ChatPromptTemplate.from_messages([("system", "{tool_names}"), MessagesPlaceholder("messages")])
    take_turn(prompt, _llm(), TOOLS, [HumanMessage("NVDA"), HumanMessage(WRAP_UP)])
    create_trader(_llm())(_state())
    assert sent
    assert "cache_control" not in json.dumps(sent)


@pytest.mark.unit
def test_a_gateway_is_sent_no_cache_fields(sent):
    llm = _llm("https://gateway.example.com")
    prompt = ChatPromptTemplate.from_messages([("system", "brief"), MessagesPlaceholder("messages")])
    take_turn(prompt, llm, TOOLS, [HumanMessage("NVDA")])
    create_bull_researcher(llm)(_state())
    assert len(sent) == 2
    assert "cache_control" not in json.dumps(sent)


@pytest.mark.unit
def test_other_providers_get_the_same_text_as_one_string():
    cached = shared_prefix_prompt(_llm(), "reports ", "task")
    plain = shared_prefix_prompt(SimpleNamespace(), "reports ", "task")
    assert plain == "reports task" == "".join(b["text"] for b in cached[0]["content"])


@pytest.mark.unit
def test_the_run_reports_how_much_input_came_from_the_cache():
    stats = StatsCallbackHandler()
    for details in ({"cache_read": 1500}, {}):
        message = AIMessage("x", usage_metadata={
            "input_tokens": 2000, "output_tokens": 10, "total_tokens": 2010,
            "input_token_details": details})
        stats.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]]))
    assert stats.get_stats()["tokens_cached"] == 1500
    assert format_cached(1500) == " (1.5k cached)"
    assert format_cached(0) == ""
