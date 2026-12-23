from __future__ import annotations

import json
from html.parser import HTMLParser

import httpx
from pydantic import Field, field_validator

from maw.schemas.base import StrictModel
from maw.schemas.enums import RiskLevel
from maw.tools.base import ToolContext, ToolError, ToolSpec
from maw.tools.net import SafeHttpClient

MAX_FETCH_BYTES = 1_000_000
MAX_TEXT_CHARS = 20_000
MAX_RESPONSE_BYTES = 10_000
_TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml+xml")


class HttpFetchInput(StrictModel):
    url: str = Field(min_length=1, max_length=2_000, description="Full http or https URL.")


class HttpFetchOutput(StrictModel):
    url: str  # after redirects
    text: str
    truncated: bool


class HttpFetch:
    spec = ToolSpec(
        name="http_fetch",
        description=(
            "Fetch a public web page or text resource and return its readable text. Use it to read a page "
            "found with web_search or named by the user. It cannot log in, run JavaScript, or read PDFs and "
            "images. Long pages are cut off, and 'truncated' says so."
        ),
        input_model=HttpFetchInput,
        output_model=HttpFetchOutput,
        risk=RiskLevel.SAFE,
        timeout_s=45.0,
        max_attempts=3,
    )

    def __init__(self, client: SafeHttpClient) -> None:
        self._client = client

    def run(self, args: HttpFetchInput, context: ToolContext) -> HttpFetchOutput:
        try:
            response = self._client.request("GET", args.url, max_bytes=MAX_FETCH_BYTES)
        except httpx.HTTPError as exc:
            raise ToolError(f"request failed: {type(exc).__name__}", retryable=True) from exc
        if response.status >= 400:
            retryable = response.status in (408, 429) or response.status >= 500
            raise ToolError(f"the server returned {response.status}", retryable=retryable)
        if response.content_type and not response.content_type.startswith(_TEXT_TYPES):
            raise ToolError(f"unsupported content type: {response.content_type}")
        text = response.text
        if "html" in response.content_type:
            text = html_to_text(text)
        return HttpFetchOutput(
            url=response.url,
            text=text[:MAX_TEXT_CHARS],
            truncated=response.truncated or len(text) > MAX_TEXT_CHARS,
        )


class HttpPostInput(StrictModel):
    url: str = Field(min_length=1, max_length=2_000, description="Full http or https URL.")
    json_body: str = Field(max_length=50_000, description="The request body, as a JSON document.")

    @field_validator("json_body")
    @classmethod
    def _check_json(cls, value: str) -> str:
        json.loads(value)
        return value


class HttpPostOutput(StrictModel):
    status: int
    body: str


class HttpPost:
    spec = ToolSpec(
        name="http_post",
        description=(
            "Send a JSON document to a public URL with HTTP POST, for example to a webhook. Use it only when "
            "the task asks for something to be sent. Returns the status and the start of the response, "
            "including for error statuses. It cannot add custom headers or credentials."
        ),
        input_model=HttpPostInput,
        output_model=HttpPostOutput,
        risk=RiskLevel.RISKY,
        timeout_s=30.0,
    )

    def __init__(self, client: SafeHttpClient) -> None:
        self._client = client

    def run(self, args: HttpPostInput, context: ToolContext) -> HttpPostOutput:
        headers = {
            "content-type": "application/json",
            "idempotency-key": f"{context.run_id}:{context.execution_id}",
        }
        try:
            response = self._client.request(
                "POST",
                args.url,
                max_bytes=MAX_RESPONSE_BYTES,
                content=args.json_body.encode(),
                headers=headers,
            )
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise ToolError("could not connect; nothing was sent") from exc
        except httpx.HTTPError as exc:
            raise ToolError(f"no response ({type(exc).__name__})", outcome_unknown=True) from exc
        return HttpPostOutput(status=response.status, body=response.text)


class _TextExtractor(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "template", "svg"})
    _BLOCK = frozenset(
        {"p", "div", "br", "li", "tr", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "title"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping: str | None = None
        self._depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self._skipping is None and tag in self._SKIP:
            self._skipping = tag
        self._depth += tag == self._skipping
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == self._skipping:
            self._depth -= 1
            if self._depth == 0:
                self._skipping = None
        if tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skipping is None:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)
