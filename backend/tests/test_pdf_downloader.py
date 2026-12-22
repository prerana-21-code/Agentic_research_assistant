"""Offline unit tests for SSRF-safe PDFDownloader, DNS pinning, streaming, and atomic writes."""

import asyncio
from pathlib import Path

import fitz
import httpx
import pytest
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import UnsafeURLError
from app.database.repositories import DocumentRepository, PaperRepository
from app.database.session import get_session_factory, init_db
from app.ingestion.pdf_downloader import (
    PDFDownloader,
    SSRFPinningNetworkBackend,
    sanitize_url_for_logging,
    validate_public_ip,
)


async def _no_sleep(_seconds: float) -> None:
    return None


def _build_valid_pdf_bytes(text: str = "Sample Open Access Research Paper") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _public_dns(hostname: str, _port: int) -> list[str]:
    if hostname in {"internal.local", "rebind.evil"}:
        return ["10.0.0.10"]
    return ["93.184.216.34"]


def test_successful_streaming_download_pinning_and_duplicate_skip(
    tmp_path: Path,
) -> None:
    """Downloader pins IP, preserves Host & SNI, writes atomically, and reuses valid PDF."""
    pdf_bytes = _build_valid_pdf_bytes("Attention Mechanisms in Hybrid RAG")
    seen_requests: list[tuple[str, str | None, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(
            (
                request.url.host,
                request.headers.get("Host"),
                request.extensions.get("sni_hostname"),
            )
        )
        return httpx.Response(200, content=pdf_bytes, headers={"Content-Type": "application/pdf"})

    settings = Settings(data_dir=tmp_path / "data", pdf_max_retries=0)
    downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(handler),
        dns_resolver=_public_dns,
        sleep_fn=_no_sleep,
    )

    res1 = asyncio.run(
        downloader.download_from_candidates(
            1, ["https://oa.example.org/papers/rag.pdf?token=secret"]
        )
    )
    assert res1.status == "downloaded"
    assert res1.reused_existing is False
    assert res1.relative_pdf_path == "raw/pdfs/paper_1.pdf"
    assert res1.file_size_bytes == len(pdf_bytes)
    assert res1.pdf_sha256 is not None and len(res1.pdf_sha256) == 64
    assert res1.local_pdf_path is not None and res1.local_pdf_path.exists()
    assert not res1.local_pdf_path.with_suffix(".pdf.part").exists()
    assert seen_requests == [("93.184.216.34", "oa.example.org", "oa.example.org")]

    # Second call reuses existing validated PDF without issuing an HTTP request.
    res2 = asyncio.run(
        downloader.download_from_candidates(1, ["https://oa.example.org/papers/rag.pdf"])
    )
    assert res2.status == "downloaded"
    assert res2.reused_existing is True
    assert len(seen_requests) == 1
    assert "token=secret" not in sanitize_url_for_logging(
        "https://oa.example.org/papers/rag.pdf?token=secret"
    )


def test_primary_failure_falls_back_to_paper_source_url(tmp_path: Path) -> None:
    """download_for_paper tries Paper.pdf_url first, then PaperSource.source_pdf_url."""
    db_url = f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}"
    init_db(database_url=db_url)
    session_factory = get_session_factory()

    with session_factory() as db:
        repo = PaperRepository(db)
        paper, _ = repo.create_or_get_paper(
            title="Fallback Test Paper",
            doi="10.1000/fallback",
            source="openalex",
            source_paper_id="W-FB-1",
            pdf_url="https://primary.example.org/missing.pdf",
            is_open_access=True,
        )
        repo.create_or_get_paper(
            title="Fallback Test Paper",
            doi="10.1000/fallback",
            source="semantic_scholar",
            source_paper_id="S-FB-1",
            pdf_url="https://mirror.example.org/working.pdf",
            is_open_access=True,
        )
        paper_id = paper.id

    pdf_bytes = _build_valid_pdf_bytes("Mirror PDF Content")
    requested_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_hosts.append(request.headers.get("Host", ""))
        if request.headers.get("Host") == "primary.example.org":
            return httpx.Response(404)
        return httpx.Response(200, content=pdf_bytes)

    settings = Settings(data_dir=tmp_path / "data", pdf_max_retries=0)
    downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(handler),
        dns_resolver=_public_dns,
        session_factory_provider=lambda: session_factory,
        sleep_fn=_no_sleep,
    )

    result = asyncio.run(downloader.download_for_paper(paper_id))
    assert result.status == "downloaded"
    assert result.source_url == "https://mirror.example.org/working.pdf"
    assert requested_hosts == ["primary.example.org", "mirror.example.org"]


def test_ssrf_blocks_invalid_schemes_credentials_and_non_public_ips(tmp_path: Path) -> None:
    """Blocks non-http(s) schemes, embedded credentials, loopback, private, link-local & CGNAT IPs."""
    for bad_ip in [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.5",
        "192.168.1.10",
        "169.254.169.254",
        "100.64.0.1",
        "::1",
        "::ffff:127.0.0.1",
        "0.0.0.0",
    ]:
        with pytest.raises(UnsafeURLError):
            validate_public_ip(bad_ip)

    called = {"count": 0}

    def should_not_be_called(_req: httpx.Request) -> httpx.Response:
        called["count"] += 1
        return httpx.Response(200)

    downloader = PDFDownloader(
        settings=Settings(data_dir=tmp_path / "data"),
        transport=httpx.MockTransport(should_not_be_called),
        dns_resolver=_public_dns,
        sleep_fn=_no_sleep,
    )

    unsafe_urls = [
        "file:///etc/passwd",
        "ftp://oa.example.org/paper.pdf",
        "https://user:pass@oa.example.org/paper.pdf",
        "http://127.0.0.1:8000/secret.pdf",
        "http://169.254.169.254/latest/meta-data",
        "https://internal.local/secret.pdf",
    ]
    for bad_url in unsafe_urls:
        res = asyncio.run(downloader.download_from_candidates(99, [bad_url]))
        assert res.status == "failed"

    assert called["count"] == 0


def test_redirect_validation_allows_safe_and_blocks_unsafe_or_excessive(
    tmp_path: Path,
) -> None:
    """Manual redirect loop validates every hop and blocks private redirect targets."""
    pdf_bytes = _build_valid_pdf_bytes("Redirected Paper")

    def safe_redirect_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start.pdf":
            return httpx.Response(302, headers={"Location": "/cdn/final.pdf"})
        return httpx.Response(200, content=pdf_bytes)

    settings = Settings(data_dir=tmp_path / "data", pdf_max_redirects=2, pdf_max_retries=0)
    ok_downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(safe_redirect_handler),
        dns_resolver=_public_dns,
        sleep_fn=_no_sleep,
    )
    res_ok = asyncio.run(
        ok_downloader.download_from_candidates(10, ["https://oa.example.org/start.pdf"])
    )
    assert res_ok.status == "downloaded"
    assert res_ok.source_url == "https://oa.example.org/cdn/final.pdf"

    # Unsafe redirect to AWS metadata / private IP must be blocked before fetching target.
    targets_hit: list[str] = []

    def evil_redirect_handler(request: httpx.Request) -> httpx.Response:
        targets_hit.append(request.url.host)
        return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest"})

    bad_downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(evil_redirect_handler),
        dns_resolver=_public_dns,
        sleep_fn=_no_sleep,
    )
    res_bad = asyncio.run(
        bad_downloader.download_from_candidates(11, ["https://oa.example.org/evil"])
    )
    assert res_bad.status == "failed"
    assert targets_hit == ["93.184.216.34"]  # 169.254.169.254 was never contacted

    # Redirect loop exceeding pdf_max_redirects
    def loop_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "/loop"})

    loop_downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(loop_handler),
        dns_resolver=_public_dns,
        sleep_fn=_no_sleep,
    )
    res_loop = asyncio.run(
        loop_downloader.download_from_candidates(12, ["https://oa.example.org/loop"])
    )
    assert res_loop.status == "failed"
    assert "redirect limit" in (res_loop.error_message or "").lower()


def test_dns_rebinding_single_resolution_and_backend_socket_pinning(
    tmp_path: Path, monkeypatch
) -> None:
    """DNS is resolved once per hop and httpcore backend pins TCP connections to validated IP."""
    pdf_bytes = _build_valid_pdf_bytes("Pinned Paper")
    dns_calls = {"count": 0}

    def rebinding_dns(hostname: str, _port: int) -> list[str]:
        dns_calls["count"] += 1
        # If a second uncontrolled lookup occurred, it would return loopback 127.0.0.1!
        if dns_calls["count"] == 1:
            return ["93.184.216.34"]
        return ["127.0.0.1"]

    downloader = PDFDownloader(
        settings=Settings(data_dir=tmp_path / "data", pdf_max_retries=0),
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=pdf_bytes)),
        dns_resolver=rebinding_dns,
        sleep_fn=_no_sleep,
    )
    res = asyncio.run(
        downloader.download_from_candidates(20, ["https://rebinding.example.org/paper.pdf"])
    )
    assert res.status == "downloaded"
    assert dns_calls["count"] == 1

    # Also verify SSRFPinningNetworkBackend.connect_tcp pins directly to validated IP literal.
    connected_hosts: list[str] = []

    async def fake_super_connect_tcp(self, host: str, port: int, **_kwargs):
        connected_hosts.append(host)
        return "mock-stream"

    import httpcore

    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", fake_super_connect_tcp)
    backend = SSRFPinningNetworkBackend(dns_resolver=lambda _h, _p: ["93.184.216.34"])

    stream = asyncio.run(backend.connect_tcp("oa.example.org", 443))
    assert stream == "mock-stream"
    assert connected_hosts == ["93.184.216.34"]

    with pytest.raises(UnsafeURLError):
        asyncio.run(backend.connect_tcp("127.0.0.1", 80))


def test_oversized_invalid_signature_retries_timeouts_and_closed_access(
    tmp_path: Path,
) -> None:
    """Rejects oversized/non-PDF responses atomically, handles retries/timeouts & 401/403."""
    settings = Settings(
        data_dir=tmp_path / "data",
        pdf_max_size_mb=1,
        pdf_max_retries=1,
    )

    # 1. Oversized stream (> 1 MB) without Content-Length
    oversized_downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, content=b"%PDF-1.4\n" + (b"A" * (1024 * 1024 + 64)))
        ),
        dns_resolver=_public_dns,
        sleep_fn=_no_sleep,
    )
    res_big = asyncio.run(
        oversized_downloader.download_from_candidates(30, ["https://oa.example.org/big.pdf"])
    )
    assert res_big.status == "failed"
    assert not (settings.raw_pdfs_dir / "paper_30.pdf").exists()
    assert not (settings.raw_pdfs_dir / "paper_30.pdf.part").exists()

    # 2. HTML paywall / non-PDF signature
    html_downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, content=b"<html><body>Login required</body></html>")
        ),
        dns_resolver=_public_dns,
        sleep_fn=_no_sleep,
    )
    res_html = asyncio.run(
        html_downloader.download_from_candidates(31, ["https://oa.example.org/login.html"])
    )
    assert res_html.status == "failed"
    assert "%PDF-" in (res_html.error_message or "")

    # 3. Retry on 429 then succeed
    attempts = {"count": 0}
    sleeps: list[float] = []
    valid_pdf = _build_valid_pdf_bytes("Retried PDF")

    async def rec_sleep(sec: float) -> None:
        sleeps.append(sec)

    def retry_handler(_r: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"Retry-After": "1.0"})
        return httpx.Response(200, content=valid_pdf)

    retry_downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(retry_handler),
        dns_resolver=_public_dns,
        sleep_fn=rec_sleep,
    )
    res_retry = asyncio.run(
        retry_downloader.download_from_candidates(32, ["https://oa.example.org/retry.pdf"])
    )
    assert res_retry.status == "downloaded"
    assert sleeps == [1.0]

    # 4. Timeout exhaustion
    def timeout_handler(_r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow server")

    timeout_downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(timeout_handler),
        dns_resolver=_public_dns,
        sleep_fn=_no_sleep,
    )
    res_to = asyncio.run(
        timeout_downloader.download_from_candidates(33, ["https://oa.example.org/timeout.pdf"])
    )
    assert res_to.status == "failed"

    # 5. HTTP 403 -> skipped_closed_access without retries
    denied_calls = {"count": 0}

    def denied_handler(_r: httpx.Request) -> httpx.Response:
        denied_calls["count"] += 1
        return httpx.Response(403)

    denied_downloader = PDFDownloader(
        settings=settings,
        transport=httpx.MockTransport(denied_handler),
        dns_resolver=_public_dns,
        sleep_fn=_no_sleep,
    )
    res_denied = asyncio.run(
        denied_downloader.download_from_candidates(34, ["https://oa.example.org/paywall.pdf"])
    )
    assert res_denied.status == "skipped_closed_access"
    assert denied_calls["count"] == 1



def test_ipv6_mixed_dns_and_url_smuggling_edge_cases(tmp_path: Path) -> None:
    """Validates IPv6 public/private/mapped rules, mixed DNS rejection, and URL smuggling."""
    assert validate_public_ip("2001:4860:4860::8888") == "2001:4860:4860::8888"

    for bad_ipv6 in [
        "fd00::1",
        "fe80::1",
        "ff02::1",
        "2001:db8::1",
        "::",
        "::ffff:10.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:93.184.216.34",
    ]:
        with pytest.raises(UnsafeURLError):
            validate_public_ip(bad_ipv6)

    # Mixed DNS response containing one public IP and one private IP must be rejected.
    downloader = PDFDownloader(
        settings=Settings(data_dir=tmp_path / "data"),
        transport=httpx.MockTransport(lambda _r: httpx.Response(200)),
        dns_resolver=lambda _h, _p: ["93.184.216.34", "10.0.0.1"],
        sleep_fn=_no_sleep,
    )
    mixed_res = asyncio.run(
        downloader.download_from_candidates(40, ["https://mixed.example.org/paper.pdf"])
    )
    assert mixed_res.status == "failed"
    assert "not a public routable address" in (mixed_res.error_message or "")

    # URL-encoded credentials, empty @, control chars, and backslashes must be blocked.
    for smuggled in [
        "https://user%40domain:p%40ss@oa.example.org/paper.pdf",
        "https://@oa.example.org/paper.pdf",
        "https://oa.example.org/paper.pdf\r\nHost: evil",
        "https://oa.example.org\\@127.0.0.1/paper.pdf",
    ]:
        res = asyncio.run(downloader.download_from_candidates(41, [smuggled]))
        assert res.status == "failed"

    sanitized = sanitize_url_for_logging("https://user:secret@oa.example.org/p?api_key=123#frag")
    assert sanitized == "https://oa.example.org/p"


def test_cross_host_port_redirects_rebinding_between_hops_and_proxy_env_ignored(
    tmp_path: Path, monkeypatch
) -> None:
    """Handles cross-host/port redirects, blocks DNS rebinding on hop 2, and ignores proxy env."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")

    pdf_bytes = _build_valid_pdf_bytes("Cross Host Port PDF")
    seen_hops: list[tuple[str, int | None, str | None, str | None]] = []

    def multi_host_dns(hostname: str, _port: int) -> list[str]:
        if hostname == "cdn.example.net":
            return ["93.184.216.35"]
        return ["93.184.216.34"]

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        seen_hops.append(
            (
                request.url.host,
                request.url.port,
                request.headers.get("Host"),
                request.extensions.get("sni_hostname"),
            )
        )
        if request.headers.get("Host") == "oa.example.org":
            return httpx.Response(
                302,
                headers={"Location": "https://cdn.example.net:8443/papers/final.pdf"},
            )
        return httpx.Response(200, content=pdf_bytes)

    downloader = PDFDownloader(
        settings=Settings(data_dir=tmp_path / "data", pdf_max_retries=0),
        transport=httpx.MockTransport(redirect_handler),
        dns_resolver=multi_host_dns,
        sleep_fn=_no_sleep,
    )
    async def _run_check():
        async with downloader._build_client() as built_client:
            assert built_client.trust_env is False
        return await downloader.download_from_candidates(
            42, ["https://oa.example.org/redirect"]
        )

    res = asyncio.run(_run_check())
    assert res.status == "downloaded"
    assert seen_hops == [
        ("93.184.216.34", None, "oa.example.org", "oa.example.org"),
        ("93.184.216.35", 8443, "cdn.example.net:8443", "cdn.example.net"),
    ]

    # DNS rebinding between redirect hops: hop 1 is public, hop 2 resolves to 127.0.0.1.
    hop_dns_calls = {"count": 0}
    hop_requests = {"count": 0}

    def rebind_between_hops_dns(_hostname: str, _port: int) -> list[str]:
        hop_dns_calls["count"] += 1
        if hop_dns_calls["count"] == 1:
            return ["93.184.216.34"]
        return ["127.0.0.1"]

    def hop1_redirect(_request: httpx.Request) -> httpx.Response:
        hop_requests["count"] += 1
        return httpx.Response(302, headers={"Location": "https://oa.example.org/hop2.pdf"})

    rebind_downloader = PDFDownloader(
        settings=Settings(data_dir=tmp_path / "data", pdf_max_retries=0),
        transport=httpx.MockTransport(hop1_redirect),
        dns_resolver=rebind_between_hops_dns,
        sleep_fn=_no_sleep,
    )
    rebind_res = asyncio.run(
        rebind_downloader.download_from_candidates(43, ["https://oa.example.org/hop1"])
    )
    assert rebind_res.status == "failed"
    assert hop_requests["count"] == 1  # Hop 2 blocked before connecting


def test_real_local_http_server_socket_pinning_host_and_no_keepalive_reuse(
    tmp_path: Path,
) -> None:
    """Verify real TCP socket behavior against a local server on 127.0.0.1."""
    from app.ingestion.pdf_downloader import SSRFPinningAsyncTransport

    pdf_bytes = _build_valid_pdf_bytes("Local TCP Server PDF")
    server_records: list[dict] = []

    async def run_local_server_test() -> None:
        async def handle_client(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            raw = await reader.readuntil(b"\r\n\r\n")
            lines = raw.decode("ascii", errors="replace").split("\r\n")
            host_header = next(
                (line.split(":", 1)[1].strip() for line in lines if line.lower().startswith("host:")),
                None,
            )
            peername = writer.get_extra_info("peername")
            server_records.append(
                {"peer_ip": peername[0], "peer_port": peername[1], "host": host_header}
            )
            response_head = (
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: application/pdf\r\n"
                f"Content-Length: {len(pdf_bytes)}\r\n"
                "Connection: close\r\n"
                "\r\n"
            ).encode("ascii")
            writer.write(response_head + pdf_bytes)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]

        try:
            # 1. Production PDFDownloader MUST refuse 127.0.0.1 before opening any socket.
            prod_downloader = PDFDownloader(
                settings=Settings(data_dir=tmp_path / "data_prod", pdf_max_retries=0),
                sleep_fn=_no_sleep,
            )
            blocked = await prod_downloader.download_from_candidates(
                50, [f"http://127.0.0.1:{port}/paper.pdf"]
            )
            assert blocked.status == "failed"
            assert server_records == []

            # 2. Controlled test of SSRFPinningAsyncTransport against real local TCP socket.
            transport = SSRFPinningAsyncTransport(
                dns_resolver=lambda _h, _p: ["127.0.0.1"],
                ip_validator=lambda ip: ip,
            )
            async with httpx.AsyncClient(
                transport=transport,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                r1 = await client.get(
                    f"http://127.0.0.1:{port}/paper.pdf",
                    headers={"Host": f"paperhost-a.example.test:{port}", "Connection": "close"},
                )
                r2 = await client.get(
                    f"http://127.0.0.1:{port}/paper.pdf",
                    headers={"Host": f"paperhost-b.example.test:{port}", "Connection": "close"},
                )
                assert r1.status_code == 200 and r1.content == pdf_bytes
                assert r2.status_code == 200 and r2.content == pdf_bytes
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run_local_server_test())
    assert len(server_records) == 2
    assert all(rec["peer_ip"] == "127.0.0.1" for rec in server_records)
    assert server_records[0]["host"].startswith("paperhost-a.example.test:")
    assert server_records[1]["host"].startswith("paperhost-b.example.test:")
    # Different client TCP source ports prove max_keepalive_connections=0 prevented pooling reuse.
    assert server_records[0]["peer_port"] != server_records[1]["peer_port"]


def test_httpcore_tls_sni_hostname_and_cert_check_verified(monkeypatch) -> None:
    """Verify httpcore AsyncConnectionPool passes original SNI & check_hostname=True with pinned IP."""
    import ssl

    import httpcore

    from app.ingestion.pdf_downloader import SSRFPinningAsyncTransport

    tcp_hosts: list[str] = []
    tls_calls: list[tuple[str | None, bool, ssl.VerifyMode]] = []

    class _SpyStream(httpcore.AsyncNetworkStream):
        def __init__(self) -> None:
            self._chunks = [
                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"
            ]

        async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
            if self._chunks:
                return self._chunks.pop(0)
            return b""

        async def write(self, buffer: bytes, timeout: float | None = None) -> None:
            return None

        async def aclose(self) -> None:
            return None

        async def start_tls(
            self,
            ssl_context: ssl.SSLContext,
            server_hostname: str | None = None,
            timeout: float | None = None,
        ) -> httpcore.AsyncNetworkStream:
            tls_calls.append(
                (server_hostname, ssl_context.check_hostname, ssl_context.verify_mode)
            )
            return self

        def get_extra_info(self, info: str):
            return None

    async def fake_connect_tcp(self, host: str, port: int, **_kwargs):
        tcp_hosts.append(host)
        return _SpyStream()

    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", fake_connect_tcp)

    transport = SSRFPinningAsyncTransport(dns_resolver=lambda _h, _p: ["93.184.216.34"])

    async def run() -> httpx.Response:
        async with httpx.AsyncClient(transport=transport, trust_env=False) as client:
            return await client.get(
                "https://93.184.216.34/paper.pdf",
                headers={"Host": "oa.example.org", "Connection": "close"},
                extensions={"sni_hostname": "oa.example.org"},
            )

    resp = asyncio.run(run())
    assert resp.status_code == 200
    assert tcp_hosts == ["93.184.216.34"]
    assert tls_calls == [("oa.example.org", True, ssl.CERT_REQUIRED)]
