from __future__ import annotations

import ipaddress
from collections.abc import Callable

import httpx
import pytest

from maw.tools.base import ToolContext, ToolError
from maw.tools.builtin.http import HttpFetch, HttpFetchInput, HttpPost, HttpPostInput, html_to_text
from maw.tools.net import MAX_REDIRECTS, BlockedURLError, SafeHttpClient, is_public

PUBLIC = "93.184.216.34"
CONTEXT = ToolContext(run_id="r", workspace_id="w", execution_id="e")
DNS = {
    "public.test": [PUBLIC],
    "v6.test": ["2606:2800:220:1:248:1893:25c8:1946"],
    "internal.test": ["10.0.0.5"],
    "mixed.test": [PUBLIC, "127.0.0.1"],
}

type Handler = Callable[[httpx.Request], httpx.Response]


def resolver(host: str) -> list[str]:
    try:
        return [str(ipaddress.ip_address(host))]
    except ValueError:
        return DNS.get(host, [])


def client(handler: Handler | None = None) -> tuple[SafeHttpClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request) if handler else httpx.Response(200, text="ok")

    return SafeHttpClient(resolver=resolver, transport=httpx.MockTransport(handle)), seen


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",  # cloud metadata
        "100.64.0.1",
        "0.0.0.0",  # noqa: S104
        "224.0.0.1",
        "::1",
        "::",
        "fe80::1",
        "fc00::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "64:ff9b::7f00:1",  # NAT64 of 127.0.0.1
        "64:ff9b::a9fe:a9fe",  # NAT64 of 169.254.169.254
        "2002:7f00:1::",  # 6to4 of 127.0.0.1
        "2001:0:4136:e378:8000:63bf:3fff:fdd2",  # Teredo
    ],
)
def test_non_public_addresses(address: str) -> None:
    assert not is_public(ipaddress.ip_address(address))


@pytest.mark.parametrize("address", [PUBLIC, "8.8.8.8", "2606:4700::1111", "64:ff9b::808:808"])
def test_public_addresses(address: str) -> None:
    assert is_public(ipaddress.ip_address(address))


@pytest.mark.parametrize(
    "url",
    [
        "http://internal.test/",
        "http://mixed.test/",  # one private address is enough
        "http://unknown.test/",
        "http://127.0.0.1/",
        "http://[::1]/",
        "http://169.254.169.254/latest/meta-data/",
        "http://public.test:6379/",
        "https://public.test:80/",
        "http://user:pass@public.test/",
        "ftp://public.test/",
        "file:///etc/passwd",
        "gopher://public.test/",
        "/relative",
        "http://",
    ],
)
def test_blocked_urls_are_never_requested(url: str) -> None:
    http, seen = client()
    with pytest.raises(BlockedURLError):
        http.request("GET", url, max_bytes=100)
    assert seen == []


@pytest.mark.parametrize(
    ("url", "address"), [("https://public.test/a?b=1", PUBLIC), ("https://v6.test/a?b=1", DNS["v6.test"][0])]
)
def test_connects_to_the_checked_address_with_the_real_host_name(url: str, address: str) -> None:
    http, seen = client()
    response = http.request("GET", url, max_bytes=100)
    (request,) = seen
    name = httpx.URL(url).host
    assert request.url.host == address  # no second DNS lookup, so rebinding cannot happen
    assert request.headers["host"] == name
    assert request.extensions["sni_hostname"] == name  # TLS verifies the real name
    assert request.url.raw_path == b"/a?b=1"
    assert (response.url, response.text) == (url, "ok")


def test_redirects_are_checked_again() -> None:
    http, seen = client(lambda _: httpx.Response(302, headers={"location": "http://internal.test/"}))
    with pytest.raises(BlockedURLError, match=r"internal\.test"):
        http.request("GET", "http://public.test/", max_bytes=100)
    assert len(seen) == 1


def test_redirects_are_followed_up_to_a_limit() -> None:
    def once(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/new":
            return httpx.Response(200, text="moved")
        return httpx.Response(301, headers={"location": "/new"})

    response = client(once)[0].request("GET", "http://public.test/old", max_bytes=100)
    assert (response.url, response.text) == ("http://public.test/new", "moved")

    http, seen = client(lambda _: httpx.Response(302, headers={"location": "/"}))
    with pytest.raises(BlockedURLError, match="redirects"):
        http.request("GET", "http://public.test/", max_bytes=100)
    assert len(seen) == MAX_REDIRECTS + 1


def test_body_is_cut_at_the_size_limit() -> None:
    http, _ = client(lambda _: httpx.Response(200, content=b"x" * 1_000))
    response = http.request("GET", "http://public.test/", max_bytes=10)
    assert (response.body, response.truncated) == (b"x" * 10, True)


def test_slow_body_hits_the_total_deadline() -> None:
    ticks = iter([0.0, 5.0, 11.0])
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=iter([b"a", b"b", b"c"])))
    http = SafeHttpClient(resolver=resolver, transport=transport, timeout_s=10, clock=lambda: next(ticks))
    with pytest.raises(httpx.ReadTimeout):
        http.request("GET", "http://public.test/", max_bytes=100)


# --- http_fetch ---


def fetch(handler: Handler) -> object:
    return HttpFetch(client(handler)[0]).run(HttpFetchInput(url="http://public.test/"), CONTEXT)


def test_fetch_extracts_text_from_html() -> None:
    html = "<title>T</title><style>x{}</style><p>One &amp; <b>two</b></p><script>evil()</script><p>Three</p>"
    result = fetch(lambda _: httpx.Response(200, html=html))
    assert getattr(result, "text", None) == "T\nOne & two\nThree"


def test_html_with_nested_skipped_tags() -> None:
    assert html_to_text("<svg><svg></svg>hidden</svg>shown<br/>next") == "shown\nnext"


@pytest.mark.parametrize(
    ("response", "retryable"),
    [
        (httpx.Response(404), False),
        (httpx.Response(429), True),
        (httpx.Response(503), True),
        (httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}), False),
    ],
)
def test_fetch_errors(response: httpx.Response, retryable: bool) -> None:
    with pytest.raises(ToolError) as error:
        fetch(lambda _: response)
    assert error.value.retryable is retryable


# --- http_post ---


def post(handler: Handler) -> tuple[object, list[httpx.Request]]:
    http, seen = client(handler)
    args = HttpPostInput(url="http://public.test/hook", json_body='{"a": 1}')
    return HttpPost(http).run(args, CONTEXT), seen


def test_post_sends_json_with_an_idempotency_key_and_ignores_redirects() -> None:
    result, seen = post(lambda _: httpx.Response(307, headers={"location": "http://public.test/other"}))
    (request,) = seen
    assert request.content == b'{"a": 1}'
    assert request.headers["idempotency-key"] == "r:e"
    assert getattr(result, "status", None) == 307


@pytest.mark.parametrize(
    ("error", "unknown"),
    [
        (httpx.ConnectError("x"), False),
        (httpx.ReadTimeout("x"), True),
        (httpx.RemoteProtocolError("x"), True),
    ],
)
def test_post_knows_whether_anything_was_sent(error: httpx.HTTPError, unknown: bool) -> None:
    def fail(_: httpx.Request) -> httpx.Response:
        raise error

    with pytest.raises(ToolError) as caught:
        post(fail)
    assert caught.value.outcome_unknown is unknown


def test_post_body_must_be_json() -> None:
    with pytest.raises(ValueError, match="json_body"):
        HttpPostInput(url="http://public.test/", json_body="{oops")
