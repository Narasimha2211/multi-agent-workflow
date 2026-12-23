"""HTTP for URLs chosen by a model. Blocks requests to private networks (SSRF)."""

from __future__ import annotations

import contextlib
import ipaddress
import socket
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from urllib.parse import urljoin

import httpx

from maw.tools.base import ToolError

ALLOWED_PORTS = {"http": (80,), "https": (443,)}
MAX_REDIRECTS = 3
_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")

type IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
type Resolver = Callable[[str], list[str]]


class BlockedURLError(ToolError):
    """The URL is not allowed. Never retried."""


@dataclass(frozen=True, slots=True)
class HttpResponse:
    url: str
    status: int
    content_type: str
    body: bytes
    truncated: bool
    encoding: str

    @property
    def text(self) -> str:
        return self.body.decode(self.encoding, errors="replace")


def resolve(host: str) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise ToolError(f"could not resolve {host}", retryable=isinstance(exc, OSError)) from exc
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


def is_public(address: IPAddress) -> bool:
    """Whether an address is on the public internet, looking inside IPv6 forms that wrap an IPv4 address."""
    if isinstance(address, ipaddress.IPv6Address):
        wrapped = address.ipv4_mapped or address.sixtofour
        if wrapped is None and address in _NAT64:  # Python calls these global, whatever they wrap
            wrapped = ipaddress.IPv4Address(int(address) & 0xFFFFFFFF)
        if wrapped is not None:
            return is_public(wrapped)
        if address.teredo is not None:
            return False
    return address.is_global and not address.is_multicast


class SafeHttpClient:
    """Each hop is resolved once, every address is checked, and the connection goes to the checked address.

    Connecting by IP matters: resolving again at connect time would let a hostile DNS server answer with a
    public address first and a private one second.
    """

    def __init__(
        self,
        *,
        resolver: Resolver = resolve,
        transport: httpx.BaseTransport | None = None,
        timeout_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._resolver = resolver
        self._transport = transport
        self._timeout_s = timeout_s
        self._clock = clock

    def request(
        self,
        method: str,
        url: str,
        *,
        max_bytes: int,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        """GET follows a few redirects and checks each one. Other methods return the redirect unfollowed."""
        deadline = self._clock() + self._timeout_s
        # trust_env=False: a proxy from the environment would make the address check meaningless.
        with httpx.Client(transport=self._transport, trust_env=False, timeout=self._timeout_s) as client:
            for _ in range(MAX_REDIRECTS + 1):
                request = self._build(client, method, url, content, headers)
                with contextlib.closing(client.send(request, stream=True)) as response:
                    location = response.headers.get("location")
                    if method == "GET" and response.is_redirect and location:
                        url = urljoin(url, location)
                        continue
                    body, truncated = self._read(response, max_bytes, deadline)
                    return HttpResponse(
                        url=url,
                        status=response.status_code,
                        content_type=response.headers.get("content-type", "").split(";")[0].strip().lower(),
                        body=body,
                        truncated=truncated,
                        encoding=response.encoding or "utf-8",
                    )
        raise BlockedURLError(f"more than {MAX_REDIRECTS} redirects")

    def _build(
        self,
        client: httpx.Client,
        method: str,
        url: str,
        content: bytes | None,
        headers: Mapping[str, str] | None,
    ) -> httpx.Request:
        parsed, address = self._check(url)
        # TLS still verifies the certificate against the real host name.
        return client.build_request(
            method,
            parsed.copy_with(host=str(address)),
            content=content,
            headers={"user-agent": "maw/0.1", **(headers or {}), "host": parsed.host},
            extensions={"sni_hostname": parsed.host},
        )

    def _check(self, url: str) -> tuple[httpx.URL, IPAddress]:
        try:
            parsed = httpx.URL(url)
        except httpx.InvalidURL as exc:
            raise BlockedURLError(f"invalid URL: {exc}") from exc
        if parsed.scheme not in ALLOWED_PORTS or not parsed.host:
            raise BlockedURLError("only http and https URLs are allowed")
        if parsed.userinfo:
            raise BlockedURLError("URLs must not contain credentials")
        if parsed.port is not None and parsed.port not in ALLOWED_PORTS[parsed.scheme]:
            raise BlockedURLError(f"port {parsed.port} is not allowed")
        addresses = [ipaddress.ip_address(address) for address in self._resolver(parsed.host)]
        # One private address is enough to refuse: there is no good reason for a public host to have it.
        if not addresses or not all(is_public(address) for address in addresses):
            raise BlockedURLError(f"{parsed.host} is not a public address")
        return parsed, addresses[0]

    def _read(self, response: httpx.Response, max_bytes: int, deadline: float) -> tuple[bytes, bool]:
        body = bytearray()
        for chunk in response.iter_bytes():
            body += chunk
            if len(body) > max_bytes:
                return bytes(body[:max_bytes]), True
            if self._clock() > deadline:  # httpx timeouts are per read, so a slow drip never triggers them
                raise httpx.ReadTimeout("response took too long")
        return bytes(body), False
