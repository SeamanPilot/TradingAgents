"""The Ollama client asks for a window and refuses cut prompts and replies."""

from io import BytesIO
from json import dumps
from types import SimpleNamespace

import pytest
import requests
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from tradingagents.agents.structured import bind_structured, invoke_structured_or_freetext
from tradingagents.llm_clients import create_llm_client
from tradingagents.llm_clients.factory import build_llm_kwargs
from tradingagents.llm_clients.ollama_client import (
    OllamaContextError,
    OllamaError,
    is_cloud_model,
    native_url,
)

pytestmark = pytest.mark.unit


class Verdict(BaseModel):
    rating: str


@tool
def get_price(ticker: str) -> str:
    """The price of a ticker."""
    return ticker


def _done(reason="stop", **extra):
    return {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": reason,
            "prompt_eval_count": 120, "eval_count": 30, **extra}


def _says(text, **message):
    return {"message": {"role": "assistant", "content": text, **message}, "done": False}


@pytest.fixture
def server(monkeypatch):
    """A stand-in Ollama: replies with ``reply`` (status, lines) and records requests."""
    fake = SimpleNamespace(seen=[], reply=(200, [_says("fine"), _done()]), url="http://ollama.test:11434/v1")

    def post(url, json, **kwargs):
        fake.seen.append((url.removeprefix("http://ollama.test:11434"), json))
        response = requests.Response()
        response.status_code = fake.reply[0]
        response.raw = BytesIO("".join(dumps(part) + "\n" for part in fake.reply[1]).encode())
        return response

    monkeypatch.setattr(requests, "post", post)
    return fake


def _llm(server, model="gemma4:26b", **kwargs):
    return create_llm_client(provider="ollama", model=model, base_url=server.url, **kwargs).get_llm()


def test_every_request_sets_the_window_and_forbids_cutting(server):
    reply = _llm(server, num_ctx=32768, temperature=0.1).invoke("hello")

    path, body = server.seen[0]
    assert path == "/api/chat"
    assert body["truncate"] is False and body["shift"] is False
    assert body["options"] == {"num_ctx": 32768, "temperature": 0.1}
    assert reply.content == "fine"
    assert reply.usage_metadata["input_tokens"] == 120


def test_the_window_has_a_default_and_a_cloud_model_keeps_its_own(server):
    _llm(server).invoke("hello")
    _llm(server, model="glm-5.4:cloud").invoke("hello")

    assert server.seen[0][1]["options"]["num_ctx"] == 65536
    assert "num_ctx" not in server.seen[1][1]["options"]
    assert server.seen[1][1]["truncate"] is False


@pytest.mark.parametrize("error", [
    "request (70000 tokens) exceeds the available context size (65536 tokens), try increasing it",
    {"code": 400, "message": "the prompt is longer than the context length currently available to the model"},
])
def test_a_refused_prompt_stops_the_run_and_says_what_to_change(server, error):
    server.reply = (400, [{"error": error}])
    with pytest.raises(OllamaContextError, match="TRADINGAGENTS_OLLAMA_NUM_CTX"):
        _llm(server).invoke("hello")


def test_a_refusal_partway_through_the_stream_is_raised(server):
    server.reply = (200, [_says("some"), {"error": "exceeds the available context size"}])
    with pytest.raises(OllamaContextError):
        _llm(server).invoke("hello")


def test_a_reply_cut_by_a_full_window_is_refused_but_a_chosen_cap_is_not(server):
    server.reply = (200, [_says("half a rep"), _done("length")])
    with pytest.raises(OllamaContextError, match="cut off"):
        _llm(server).invoke("hello")
    with pytest.raises(OllamaContextError, match="cut off"):
        _llm(server, max_tokens=500).invoke("hello")

    assert _llm(server, max_tokens=30).invoke("hello").content == "half a rep"
    assert server.seen[-1][1]["options"]["num_predict"] == 30


def test_a_connection_lost_before_the_end_is_an_error(server):
    server.reply = (200, [_says("half a rep")])
    with pytest.raises(OllamaError, match="partway"):
        _llm(server).invoke("hello")


def test_other_errors_keep_ollamas_words(server):
    server.reply = (404, [{"error": "model 'gemma4:26b' not found"}])
    with pytest.raises(OllamaError, match="not found"):
        _llm(server).invoke("hello")


def test_a_server_that_is_not_running_is_named(monkeypatch):
    def refuse(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(requests, "post", refuse)
    llm = create_llm_client(provider="ollama", model="m", base_url="http://127.0.0.1:9/v1").get_llm()
    with pytest.raises(OllamaError, match="127.0.0.1:9.*running"):
        llm.invoke("hello")


def test_tool_calls_go_both_ways(server):
    call = {"function": {"name": "get_price", "arguments": {"ticker": "NVDA"}}}
    server.reply = (200, [_says("", tool_calls=[call]), _done()])
    llm = _llm(server).bind_tools([get_price])

    asked = llm.invoke("price?")
    assert asked.tool_calls[0]["name"] == "get_price"
    assert asked.tool_calls[0]["args"] == {"ticker": "NVDA"}
    llm.invoke([HumanMessage("price?"), AIMessage("", tool_calls=asked.tool_calls),
                ToolMessage("150", tool_call_id=asked.tool_calls[0]["id"], name="get_price")])

    body = server.seen[-1][1]
    assert body["tools"][0]["function"]["name"] == "get_price"
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"ticker": "NVDA"}
    assert body["messages"][2]["role"] == "tool" and body["messages"][2]["content"] == "150"


def test_structured_output_is_held_to_the_schema(server):
    server.reply = (200, [_says('{"rating": "Hold"}'), _done()])
    assert _llm(server).with_structured_output(Verdict).invoke("rate").rating == "Hold"
    assert "rating" in server.seen[0][1]["format"]["properties"]


def test_the_free_text_retry_does_not_hide_a_prompt_that_is_too_long(server):
    server.reply = (400, [{"error": "exceeds the available context size"}])
    llm = _llm(server)
    with pytest.raises(OllamaContextError):
        invoke_structured_or_freetext(bind_structured(llm, Verdict, "Trader"), llm, "rate",
                                      lambda v: v.rating, "Trader")


def test_config_reaches_the_client_and_a_bad_window_is_refused():
    assert build_llm_kwargs({"llm_provider": "ollama", "ollama_num_ctx": "98304"}) == {"num_ctx": 98304}
    assert "num_ctx" not in build_llm_kwargs({"llm_provider": "openai", "ollama_num_ctx": 98304})
    with pytest.raises(ValueError, match="ollama_num_ctx"):
        build_llm_kwargs({"llm_provider": "ollama", "ollama_num_ctx": 0})


def test_addresses_and_cloud_names():
    assert native_url("http://host:11434/v1/") == native_url("http://host:11434") == "http://host:11434"
    assert is_cloud_model("glm-5.4:cloud") and is_cloud_model("gpt-oss:120b-cloud")
    assert not is_cloud_model("gemma4:26b")
