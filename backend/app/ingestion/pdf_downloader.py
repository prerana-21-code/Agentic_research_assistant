"""SSRF-safe, streaming open-access PDF downloader with IP connection pinning."""

import asyncio
from collections.abc import Awaitable, Callable
import hashlib
import ipaddress
import os
from pathlib import Path
import random
import socket
import typing
from urllib.parse import urljoin, urlparse

import fitz
import httpcore
import httpx
from pydantic import BaseModel
from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from app.collectors.base import parse_retry_after
from app.core.config import Settings, get_settings
from app.core.exceptions import UnsafeURLError
from app.core.logging import get_logger
from app.database.repositories import DocumentRepository
from app.database.session import get_session_factory

logger = get_logger(__name__)

ALLOWED_SCHEMES = {"http", "https"}
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
RETRYABLE_DOWNLOAD_STATUS_CODES = {429, 500, 502, 503, 504}
ACCESS_DENIED_STATUS_CODES = {401, 403}
STREAM_CHUNK_BYTES = 65_536


DNSResolver = Callable[[str, int], list[str]]


def sanitize_url_for_logging(raw_url: str) -> str:
    """Return scheme://host[:port]/path without query strings, fragments, or credentials."""
    try:
        parsed = urlparse(raw_url)
        host = parsed.hostname or ""
        port = f":{parsed.port}" if parsed.port else ""
        return f"{parsed.scheme}://{host}{port}{parsed.path}"
    except ValueError:
        return "<invalid-url>"


def validate_public_ip(raw_ip: str) -> str:
    """Validate that an IP address is strictly globally routable and public.

    Blocks loopback, private (RFC1918/ULA), link-local (including cloud metadata
    169.254.0.0/16), multicast, unspecified, reserved, CGNAT, and IPv4-mapped IPv6.
    """
    try:
        ip_obj = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    except ValueError as exc:
        raise UnsafeURLError(f"Invalid resolved IP address '{raw_ip}'.") from exc

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        validate_public_ip(str(ip_obj.ipv4_mapped))

    if (
        not ip_obj.is_global
        or ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        raise UnsafeURLError(
            f"Destination IP '{ip_obj}' is not a public routable address."
        )

    return str(ip_obj)


def default_dns_resolver(hostname: str, port: int) -> list[str]:
    """Resolve hostname to a deduplicated list of IP address strings."""
    try:
        addr_infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise UnsafeURLError(f"DNS resolution failed for host '{hostname}'.") from exc

    ips: list[str] = []
    for _family, _socktype, _proto, _canonname, sockaddr in addr_infos:
        ip_str = str(sockaddr[0])
        if ip_str not in ips:
            ips.append(ip_str)
    if not ips:
        raise UnsafeURLError(f"No IP addresses resolved for host '{hostname}'.")
    return ips


def resolve_and_pin_host(
    hostname: str,
    port: int,
    dns_resolver: DNSResolver = default_dns_resolver,
) -> tuple[str, bool]:
    """Validate an IP literal or resolve a hostname once and validate all returned IPs.

    Returns:
        Tuple of (pinned_public_ip, is_ip_literal).
    """
    stripped_host = hostname.split("%", 1)[0]
    try:
        ipaddress.ip_address(stripped_host)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False

    if is_ip_literal:
        return validate_public_ip(stripped_host), True

    resolved_ips = dns_resolver(hostname, port)
    validated_ips = [validate_public_ip(ip) for ip in resolved_ips]
    return validated_ips[0], False


class SSRFPinningNetworkBackend(httpcore.AnyIOBackend):
    """Public httpcore AnyIOBackend pinning TCP connections to validated public IPs."""

    def __init__(
        self,
        dns_resolver: DNSResolver = default_dns_resolver,
        ip_validator: Callable[[str], str] = validate_public_ip,
    ) -> None:
        super().__init__()
        self._dns_resolver = dns_resolver
        self._ip_validator = ip_validator

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: typing.Iterable[typing.Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        """Pin TCP connection to a single validated public IP address."""
        stripped = host.split("%", 1)[0]
        try:
            ipaddress.ip_address(stripped)
            is_ip_literal = True
        except ValueError:
            is_ip_literal = False

        if is_ip_literal:
            pinned_ip = self._ip_validator(stripped)
        else:
            resolved_ips = self._dns_resolver(host, port)
            validated_ips = [self._ip_validator(ip) for ip in resolved_ips]
            pinned_ip = validated_ips[0]

        return await super().connect_tcp(
            host=pinned_ip,
            port=port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


class _CoreResponseStream(httpx.AsyncByteStream):
    """Public httpx AsyncByteStream adapter over an httpcore response stream."""

    def __init__(self, core_response: httpcore.Response) -> None:
        self._core_response = core_response

    async def __aiter__(self) -> typing.AsyncIterator[bytes]:
        assert isinstance(self._core_response.stream, typing.AsyncIterable)
        async for chunk in self._core_response.stream:
            yield chunk

    async def aclose(self) -> None:
        await self._core_response.aclose()


def _map_httpcore_error(exc: Exception, request: httpx.Request) -> Exception:
    """Translate public httpcore exceptions into public httpx exceptions."""
    if isinstance(exc, httpcore.ConnectTimeout):
        return httpx.ConnectTimeout(str(exc), request=request)
    if isinstance(exc, httpcore.ReadTimeout):
        return httpx.ReadTimeout(str(exc), request=request)
    if isinstance(exc, httpcore.WriteTimeout):
        return httpx.WriteTimeout(str(exc), request=request)
    if isinstance(exc, httpcore.PoolTimeout):
        return httpx.PoolTimeout(str(exc), request=request)
    if isinstance(exc, httpcore.TimeoutException):
        return httpx.TimeoutException(str(exc), request=request)
    if isinstance(exc, httpcore.ConnectError):
        return httpx.ConnectError(str(exc), request=request)
    if isinstance(exc, httpcore.ReadError):
        return httpx.ReadError(str(exc), request=request)
    if isinstance(exc, httpcore.WriteError):
        return httpx.WriteError(str(exc), request=request)
    if isinstance(exc, httpcore.ProtocolError):
        return httpx.ProtocolError(str(exc), request=request)
    if isinstance(exc, httpcore.NetworkError):
        return httpx.NetworkError(str(exc), request=request)
    return exc


class SSRFPinningAsyncTransport(httpx.AsyncBaseTransport):
    """Public httpx transport backed by httpcore.AsyncConnectionPool with SSRF IP pinning."""

    def __init__(
        self,
        *,
        dns_resolver: DNSResolver = default_dns_resolver,
        ip_validator: Callable[[str], str] = validate_public_ip,
        verify: bool | typing.Any = True,
        max_connections: int = 10,
    ) -> None:
        ssl_context = httpx.create_ssl_context(verify=verify, trust_env=False)
        self._pool = httpcore.AsyncConnectionPool(
            ssl_context=ssl_context,
            max_connections=max_connections,
            max_keepalive_connections=0,
            network_backend=SSRFPinningNetworkBackend(
                dns_resolver=dns_resolver,
                ip_validator=ip_validator,
            ),
        )

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        assert isinstance(request.stream, httpx.AsyncByteStream)
        core_request = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme,
                host=request.url.raw_host,
                port=request.url.port,
                target=request.url.raw_path,
            ),
            headers=request.headers.raw,
            content=request.stream,
            extensions=request.extensions,
        )
        try:
            core_response = await self._pool.handle_async_request(core_request)
        except httpcore.HTTPError as exc:
            raise _map_httpcore_error(exc, request) from exc

        return httpx.Response(
            status_code=core_response.status,
            headers=core_response.headers,
            stream=_CoreResponseStream(core_response),
            extensions=core_response.extensions,
        )

    async def aclose(self) -> None:
        await self._pool.aclose()


class PDFDownloadResult(BaseModel):
    """Outcome metadata returned by PDFDownloader."""

    paper_id: int
    status: str  # downloaded | unavailable | skipped_closed_access | failed
    source_url: str | None = None
    local_pdf_path: Path | None = None
    relative_pdf_path: str | None = None
    pdf_sha256: str | None = None
    file_size_bytes: int | None = None
    reused_existing: bool = False
    error_message: str | None = None


class PDFDownloader:
    """Downloads legitimate open-access PDFs with SSRF, DNS-rebinding, size, and signature checks."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        dns_resolver: DNSResolver = default_dns_resolver,
        session_factory_provider: Callable[[], sessionmaker[Session]] = get_session_factory,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.settings = settings or get_settings()
        self._transport = transport
        self._dns_resolver = dns_resolver
        self._session_factory_provider = session_factory_provider
        self._sleep_fn = sleep_fn

    def _validate_and_pin_url(self, raw_url: str) -> tuple[str, str, str, str]:
        """Validate URL syntax/scheme/credentials and pin DNS to a validated public IP.

        Returns:
            Tuple of (logical_url, pinned_request_url, host_header, original_hostname).
        """
        cleaned_url = raw_url.strip()
        if not cleaned_url or any(ord(ch) <= 32 for ch in cleaned_url):
            raise UnsafeURLError("Blocked malformed URL containing whitespace or control characters.")

        parsed = urlparse(cleaned_url)
        scheme = parsed.scheme.lower()
        if scheme not in ALLOWED_SCHEMES:
            raise UnsafeURLError(
                f"Blocked unsupported URL scheme '{parsed.scheme}'; only http/https allowed."
            )
        if "\\" in parsed.netloc:
            raise UnsafeURLError("Blocked malformed URL netloc containing backslash.")
        if parsed.username is not None or parsed.password is not None:
            raise UnsafeURLError("Blocked URL containing embedded credentials.")

        hostname = parsed.hostname
        if not hostname:
            raise UnsafeURLError("Blocked URL missing a valid hostname.")

        try:
            port = parsed.port or (443 if scheme == "https" else 80)
        except ValueError as exc:
            raise UnsafeURLError("Blocked URL with invalid port.") from exc

        # Resolve DNS once (or validate IP literal) and pin to a single public IP.
        pinned_ip, is_ip_literal = resolve_and_pin_host(hostname, port, self._dns_resolver)

        pinned_ip_obj = ipaddress.ip_address(pinned_ip)
        pinned_host_fmt = f"[{pinned_ip}]" if pinned_ip_obj.version == 6 else pinned_ip
        default_port = 443 if scheme == "https" else 80
        netloc_pinned = (
            f"{pinned_host_fmt}:{port}" if port != default_port else pinned_host_fmt
        )
        host_header = (
            f"{hostname}:{port}"
            if (port != default_port and not (is_ip_literal and pinned_ip_obj.version == 6))
            else (f"[{hostname}]:{port}" if (is_ip_literal and pinned_ip_obj.version == 6 and port != default_port) else hostname)
        )
        if is_ip_literal and pinned_ip_obj.version == 6 and port == default_port:
            host_header = f"[{hostname}]"

        path = parsed.path or "/"
        query = f"?{parsed.query}" if parsed.query else ""
        pinned_url = f"{scheme}://{netloc_pinned}{path}{query}"
        return raw_url.strip(), pinned_url, host_header, hostname

    @staticmethod
    def _validate_pdf_file(path: Path) -> bool:
        """Verify file starts with %PDF- signature and opens cleanly via PyMuPDF."""
        if not path.is_file():
            return False
        try:
            with path.open("rb") as handle:
                header = handle.read(1024)
            if b"%PDF-" not in header.lstrip()[:16]:
                return False
            with fitz.open(path) as doc:
                _ = doc.page_count
            return True
        except Exception:
            return False

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(STREAM_CHUNK_BYTES):
                digest.update(chunk)
        return digest.hexdigest()

    def _build_client(self) -> httpx.AsyncClient:
        transport = self._transport or SSRFPinningAsyncTransport(
            dns_resolver=self._dns_resolver,
        )
        return httpx.AsyncClient(
            transport=transport,
            timeout=self.settings.pdf_download_timeout_seconds,
            follow_redirects=False,
            trust_env=False,
        )

    def _target_pdf_path(self, paper_id: int) -> Path:
        self.settings.raw_pdfs_dir.mkdir(parents=True, exist_ok=True)
        candidate = (self.settings.raw_pdfs_dir / f"paper_{paper_id}.pdf").resolve()
        if not candidate.is_relative_to(self.settings.raw_pdfs_dir.resolve()):
            raise ValueError("Resolved PDF target escaped raw_pdfs_dir.")
        return candidate

    async def _stream_single_attempt(
        self,
        client: httpx.AsyncClient,
        *,
        initial_url: str,
        part_path: Path,
    ) -> tuple[str, int, str]:
        """Execute one redirect-validated streaming download attempt to part_path.

        Returns:
            Tuple of (final_logical_url, file_size_bytes, sha256_hex).
        """
        current_url = initial_url
        max_redirects = self.settings.pdf_max_redirects
        max_bytes = self.settings.pdf_max_size_bytes

        for hop in range(max_redirects + 1):
            logical_url, pinned_url, host_header, sni_hostname = self._validate_and_pin_url(
                current_url
            )
            headers = {
                "Host": host_header,
                "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.1",
                "Connection": "close",
            }
            extensions = {"sni_hostname": sni_hostname}

            async with client.stream(
                "GET",
                pinned_url,
                headers=headers,
                extensions=extensions,
            ) as response:
                if response.status_code in REDIRECT_STATUS_CODES:
                    location = response.headers.get("Location")
                    if not location:
                        raise _NonRetryableDownloadError(
                            "Redirect response missing Location header.",
                            status="failed",
                        )
                    if hop >= max_redirects:
                        raise _NonRetryableDownloadError(
                            f"Exceeded maximum redirect limit ({max_redirects}).",
                            status="failed",
                        )
                    current_url = urljoin(logical_url, location.strip())
                    continue

                if response.status_code in ACCESS_DENIED_STATUS_CODES:
                    raise _NonRetryableDownloadError(
                        f"Access restricted (HTTP {response.status_code}); will not bypass authentication or paywalls.",
                        status="skipped_closed_access",
                    )

                if response.status_code in RETRYABLE_DOWNLOAD_STATUS_CODES:
                    retry_after = parse_retry_after(response.headers.get("Retry-After"))
                    raise _RetryableDownloadError(
                        f"Upstream returned HTTP {response.status_code}.",
                        retry_after=retry_after,
                    )

                if response.status_code >= 400:
                    raise _NonRetryableDownloadError(
                        f"PDF endpoint returned HTTP {response.status_code}.",
                        status="unavailable",
                    )

                content_length = response.headers.get("Content-Length")
                if content_length is not None:
                    try:
                        if int(content_length) > max_bytes:
                            raise _NonRetryableDownloadError(
                                f"PDF exceeds maximum allowed size ({self.settings.pdf_max_size_mb} MB).",
                                status="failed",
                            )
                    except ValueError:
                        pass

                digest = hashlib.sha256()
                total_bytes = 0
                header_buffer = bytearray()

                with part_path.open("wb") as handle:
                    async for chunk in response.aiter_bytes(STREAM_CHUNK_BYTES):
                        if not chunk:
                            continue
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            raise _NonRetryableDownloadError(
                                f"PDF stream exceeded maximum allowed size ({self.settings.pdf_max_size_mb} MB).",
                                status="failed",
                            )
                        if len(header_buffer) < 1024:
                            header_buffer.extend(chunk[: 1024 - len(header_buffer)])
                        handle.write(chunk)
                        digest.update(chunk)

                if total_bytes == 0 or b"%PDF-" not in bytes(header_buffer).lstrip()[:16]:
                    raise _NonRetryableDownloadError(
                        "Downloaded content is not a valid PDF (%PDF- signature missing).",
                        status="failed",
                    )

                return logical_url, total_bytes, digest.hexdigest()

        raise _NonRetryableDownloadError("Redirect loop aborted.", status="failed")

    async def download_from_candidates(
        self,
        paper_id: int,
        candidate_urls: list[str],
        *,
        force_redownload: bool = False,
    ) -> PDFDownloadResult:
        """Download an open-access PDF trying candidate URLs in priority order."""
        target_path = self._target_pdf_path(paper_id)
        relative_path = self.settings.to_relative_data_path(target_path)

        if not force_redownload and target_path.exists() and self._validate_pdf_file(target_path):
            return PDFDownloadResult(
                paper_id=paper_id,
                status="downloaded",
                local_pdf_path=target_path,
                relative_pdf_path=relative_path,
                pdf_sha256=self._compute_sha256(target_path),
                file_size_bytes=target_path.stat().st_size,
                reused_existing=True,
            )

        if not candidate_urls:
            return PDFDownloadResult(
                paper_id=paper_id,
                status="unavailable",
                error_message="No eligible open-access PDF URL available.",
            )

        part_path = target_path.with_suffix(".pdf.part")
        last_error: str | None = None
        saw_access_denied = False
        saw_failure = False

        async with self._build_client() as client:
            for raw_url in candidate_urls:
                safe_url = sanitize_url_for_logging(raw_url)
                attempt = 0
                while True:
                    try:
                        if part_path.exists():
                            part_path.unlink()

                        final_url, size_bytes, sha256_hex = await self._stream_single_attempt(
                            client,
                            initial_url=raw_url,
                            part_path=part_path,
                        )
                        if not self._validate_pdf_file(part_path):
                            raise _NonRetryableDownloadError(
                                "Downloaded file failed PyMuPDF integrity validation.",
                                status="failed",
                            )

                        os.replace(part_path, target_path)
                        logger.info(
                            "Downloaded PDF for paper_id=%d from %s (%d bytes)",
                            paper_id,
                            sanitize_url_for_logging(final_url),
                            size_bytes,
                        )
                        return PDFDownloadResult(
                            paper_id=paper_id,
                            status="downloaded",
                            source_url=final_url,
                            local_pdf_path=target_path,
                            relative_pdf_path=relative_path,
                            pdf_sha256=sha256_hex,
                            file_size_bytes=size_bytes,
                        )
                    except UnsafeURLError as exc:
                        saw_failure = True
                        last_error = exc.message
                        logger.warning(
                            "Blocked unsafe PDF URL for paper_id=%d (%s): %s",
                            paper_id,
                            safe_url,
                            exc.message,
                        )
                        break
                    except _NonRetryableDownloadError as exc:
                        last_error = exc.message
                        if exc.status == "skipped_closed_access":
                            saw_access_denied = True
                        elif exc.status == "failed":
                            saw_failure = True
                        logger.warning(
                            "PDF download rejected for paper_id=%d (%s): %s",
                            paper_id,
                            safe_url,
                            exc.message,
                        )
                        break
                    except (_RetryableDownloadError, httpx.TimeoutException, httpx.TransportError) as exc:
                        retry_after = (
                            exc.retry_after
                            if isinstance(exc, _RetryableDownloadError)
                            else None
                        )
                        if attempt >= self.settings.pdf_max_retries:
                            saw_failure = True
                            last_error = (
                                exc.message
                                if isinstance(exc, _RetryableDownloadError)
                                else f"Network error ({type(exc).__name__})"
                            )
                            logger.warning(
                                "PDF download exhausted retries for paper_id=%d (%s): %s",
                                paper_id,
                                safe_url,
                                last_error,
                            )
                            break

                        delay = (
                            retry_after
                            if retry_after is not None
                            else min(0.5 * (2**attempt) + random.uniform(0.0, 0.2), 10.0)
                        )
                        await self._sleep_fn(delay)
                        attempt += 1
                    finally:
                        if part_path.exists():
                            try:
                                part_path.unlink()
                            except OSError:
                                pass

        final_status = (
            "skipped_closed_access"
            if saw_access_denied and not saw_failure
            else ("failed" if saw_failure else "unavailable")
        )
        return PDFDownloadResult(
            paper_id=paper_id,
            status=final_status,
            error_message=last_error or "All candidate open-access PDF URLs failed.",
        )

    def _load_candidates(self, paper_id: int) -> list[str]:
        session_factory = self._session_factory_provider()
        with session_factory() as db:
            return DocumentRepository(db).get_candidate_pdf_urls(paper_id)

    async def download_for_paper(
        self,
        paper_id: int,
        *,
        force_redownload: bool = False,
    ) -> PDFDownloadResult:
        """Load candidate open-access URLs in a short-lived session and stream PDF."""
        candidate_urls = await run_in_threadpool(self._load_candidates, paper_id)
        return await self.download_from_candidates(
            paper_id,
            candidate_urls,
            force_redownload=force_redownload,
        )


class _RetryableDownloadError(Exception):
    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after


class _NonRetryableDownloadError(Exception):
    def __init__(self, message: str, *, status: str) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
