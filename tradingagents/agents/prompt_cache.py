"""Prompt caching for the calls that send the same text more than once in a run.

Only two places repeat a long prefix: an analyst's tool loop, which resends its
whole history every turn, and the five debaters, who all read the same reports.
Every other agent makes one call, where a cache write costs more than plain input
and is never read back, so caching is asked for here rather than on the client.
"""

from typing import Any

CACHE_CONTROL = {"type": "ephemeral"}


def _caches(llm: Any) -> bool:
    return getattr(llm, "caches_prompts", False) is True


def bind_tools_cached(llm: Any, tools) -> Any:
    """``llm`` with ``tools``, each turn reading back what the turn before it sent."""
    bound = llm.bind_tools(tools)
    return bound.bind(cache_control=CACHE_CONTROL) if _caches(llm) else bound


def shared_prefix_prompt(llm: Any, shared: str, rest: str) -> Any:
    """A prompt opening with ``shared``, which the other agents reading it can reuse.

    The model reads the same text either way; a client that caches gets the
    boundary marked, and any other gets one plain string.
    """
    if not _caches(llm):
        return shared + rest
    return [{
        "role": "user",
        "content": [
            {"type": "text", "text": shared, "cache_control": CACHE_CONTROL},
            {"type": "text", "text": rest},
        ],
    }]
