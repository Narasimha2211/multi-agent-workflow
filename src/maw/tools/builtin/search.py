from __future__ import annotations

import httpx
from pydantic import BaseModel, Field, SecretStr, ValidationError

from maw.schemas.base import StrictModel
from maw.schemas.enums import RiskLevel
from maw.tools.base import ToolContext, ToolError, ToolSpec

TAVILY_URL = "https://api.tavily.com/search"


class WebSearchInput(StrictModel):
    query: str = Field(min_length=1, max_length=400, description="What to search for.")


class SearchResult(StrictModel):
    title: str
    url: str
    snippet: str


class WebSearchOutput(StrictModel):
    results: tuple[SearchResult, ...]


class _TavilyResult(BaseModel):
    """Lenient on purpose: the provider may add fields."""

    title: str
    url: str
    content: str


class _TavilyResponse(BaseModel):
    results: list[_TavilyResult]


class WebSearch:
    spec = ToolSpec(
        name="web_search",
        description=(
            "Search the public web and return up to 5 results with titles, URLs, and short snippets. Use "
            "it to find current facts and sources. Snippets are incomplete, so open important pages with "
            "http_fetch."
        ),
        input_model=WebSearchInput,
        output_model=WebSearchOutput,
        risk=RiskLevel.SAFE,
        timeout_s=20.0,
        max_attempts=3,
    )

    def __init__(self, api_key: SecretStr, *, transport: httpx.BaseTransport | None = None) -> None:
        self._api_key = api_key
        self._transport = transport

    def run(self, args: WebSearchInput, context: ToolContext) -> WebSearchOutput:
        try:
            with httpx.Client(transport=self._transport, timeout=15.0) as client:
                response = client.post(
                    TAVILY_URL,
                    json={"query": args.query, "max_results": 5},
                    headers={"authorization": f"Bearer {self._api_key.get_secret_value()}"},
                )
        except httpx.HTTPError as exc:
            raise ToolError(f"search failed: {type(exc).__name__}", retryable=True) from exc
        if response.status_code != 200:
            retryable = response.status_code == 429 or response.status_code >= 500
            raise ToolError(f"search returned {response.status_code}", retryable=retryable)
        try:
            parsed = _TavilyResponse.model_validate_json(response.content)
        except ValidationError as exc:
            raise ToolError("search returned an unexpected response") from exc
        return WebSearchOutput(
            results=tuple(
                SearchResult(title=r.title, url=r.url, snippet=r.content[:1_000]) for r in parsed.results[:5]
            )
        )
