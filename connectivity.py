#!/usr/bin/env python3
"""
AI API Connectivity Checker (no external deps)
- Python 3.10+
- Tests DNS, TCP/TLS, and unauthenticated HTTP GET against many popular AI endpoints.
- Fast & parallel using asyncio + TLS streams (standard library only).

Connectivity is considered OK if:
  - DNS resolves, TLS handshake succeeds, and ANY HTTP response is received
    (200/3xx/4xx such as 401/403/404/429 are all fine for connectivity).

You can safely run this without any API keys.
"""

import asyncio
import ssl
import socket
import time
from typing import NamedTuple, Optional, Tuple

# -------------------- Tunables --------------------
CONCURRENCY = 25          # max parallel checks
DNS_TIMEOUT = 3.0         # seconds
CONNECT_TIMEOUT = 4.0     # seconds (TCP+TLS)
HTTP_READ_TIMEOUT = 4.0   # seconds
TOTAL_TIMEOUT = 8.0       # per host overall guard
REQUEST_PATHS = {
    # Prefer small public paths; many APIs accept GET only for 401/403.
    # We'll default to "/robots.txt" or "/" or a lightweight API path likely to 401/403.
    "robots": "/robots.txt",
    "root": "/",
    "openai_models": "/v1/models",
    "gl_models": "/v1beta/models",
}

# Headers
USER_AGENT = "ai-connectivity-check/1.0 (+no-auth; stdlib)"

# -------------------- Targets --------------------
# Each entry: (provider, host, path)
TARGETS = [
    # OpenAI
    ("OpenAI (ChatGPT API)", "api.openai.com", REQUEST_PATHS["openai_models"]),

    # Anthropic
    ("Anthropic", "api.anthropic.com", REQUEST_PATHS["robots"]),

    # Google Generative Language (Gemini API)
    ("Google Generative Language", "generativelanguage.googleapis.com", REQUEST_PATHS["gl_models"]),
    # Vertex AI (regional + global)
    ("Google Vertex AI (global)", "aiplatform.googleapis.com", REQUEST_PATHS["robots"]),
    ("Google Vertex AI (us-central1)", "us-central1-aiplatform.googleapis.com", REQUEST_PATHS["robots"]),
    ("Google Vertex AI (us-east1)", "us-east1-aiplatform.googleapis.com", REQUEST_PATHS["robots"]),

    # AWS Bedrock (runtime regional endpoints)
    ("AWS Bedrock (us-east-1)", "bedrock-runtime.us-east-1.amazonaws.com", "/"),
    ("AWS Bedrock (us-west-2)", "bedrock-runtime.us-west-2.amazonaws.com", "/"),
    ("AWS Bedrock (eu-central-1)", "bedrock-runtime.eu-central-1.amazonaws.com", "/"),

    # Azure (Cognitive Services regional fronts often used with OpenAI/Cognitive)
    ("Azure Cognitive (eastus)", "eastus.api.cognitive.microsoft.com", REQUEST_PATHS["robots"]),
    ("Azure Cognitive (westus2)", "westus2.api.cognitive.microsoft.com", REQUEST_PATHS["robots"]),
    ("Azure Cognitive (centralus)", "centralus.api.cognitive.microsoft.com", REQUEST_PATHS["robots"]),

    # Mistral
    ("Mistral AI", "api.mistral.ai", REQUEST_PATHS["robots"]),

    # Cohere
    ("Cohere", "api.cohere.ai", REQUEST_PATHS["robots"]),

    # Groq
    ("Groq", "api.groq.com", REQUEST_PATHS["robots"]),

    # Perplexity (PPLX API)
    ("Perplexity", "api.perplexity.ai", REQUEST_PATHS["robots"]),

    # xAI
    ("x.ai", "api.x.ai", REQUEST_PATHS["robots"]),

    # Together
    ("Together", "api.together.xyz", REQUEST_PATHS["robots"]),

    # OpenRouter
    ("OpenRouter", "api.openrouter.ai", REQUEST_PATHS["robots"]),

    # Stability AI
    ("Stability AI", "api.stability.ai", REQUEST_PATHS["robots"]),

    # Replicate
    ("Replicate", "api.replicate.com", REQUEST_PATHS["robots"]),

    # Fireworks.ai
    ("Fireworks.ai", "api.fireworks.ai", REQUEST_PATHS["robots"]),

    # NVIDIA NIM (NVIDIA Cloud Functions)
    ("NVIDIA NIM (NVCF)", "api.nvcf.nvidia.com", REQUEST_PATHS["robots"]),

    # DeepInfra
    ("DeepInfra", "api.deepinfra.com", REQUEST_PATHS["robots"]),

    # Anyscale Endpoints
    ("Anyscale Endpoints", "api.endpoints.anyscale.com", REQUEST_PATHS["robots"]),

    # Nomic (Atlas / embeddings)
    ("Nomic Atlas", "api-atlas.nomic.ai", REQUEST_PATHS["robots"]),

    # Qwen / DashScope (Alibaba Cloud)
    ("Qwen (DashScope)", "dashscope.aliyuncs.com", REQUEST_PATHS["robots"]),

    # DeepSeek
    ("DeepSeek", "api.deepseek.com", REQUEST_PATHS["robots"]),

    # Aleph Alpha
    ("Aleph Alpha", "api.aleph-alpha.com", REQUEST_PATHS["robots"]),
]


# -------------------- Implementation --------------------
class Result(NamedTuple):
    provider: str
    host: str
    status: str
    http_code: Optional[int]
    detail: str
    dns_ms: Optional[int]
    tls_ms: Optional[int]
    http_ms: Optional[int]


async def resolve_host(host: str, timeout: float) -> Tuple[str, float]:
    start = time.perf_counter()
    loop = asyncio.get_running_loop()
    try:
        addrinfo = await asyncio.wait_for(
            loop.getaddrinfo(host, 443, type=socket.SOCK_STREAM),
            timeout=timeout
        )
        elapsed = (time.perf_counter() - start) * 1000.0
        # Pick first resolved address
        ip = addrinfo[0][4][0] if addrinfo else ""
        return ip, elapsed
    except Exception as e:
        raise TimeoutError(f"DNS failed: {e!r}")


async def http_get_over_tls(host: str, path: str, connect_timeout: float, read_timeout: float
                            ) -> Tuple[Optional[int], float, float]:
    """
    Returns (http_status_code, tls_ms, http_ms).
    Performs TLS handshake + minimal HTTP/1.1 GET and reads the first response line.
    """
    tls_start = time.perf_counter()
    ssl_ctx = ssl.create_default_context()
    # Enforce TLS v1.2+ (optional, comment out if older proxies in path)
    ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2

    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host=host, port=443, ssl=ssl_ctx, server_hostname=host),
            timeout=connect_timeout
        )
    except Exception as e:
        raise ConnectionError(f"TLS connect failed: {e!r}")

    tls_ms = (time.perf_counter() - tls_start) * 1000.0

    # Compose a tiny HTTP/1.1 GET
    req = (
        f"GET {path} HTTP/1.1\r\n"
        f"Host: {host}\r\n"
        f"User-Agent: {USER_AGENT}\r\n"
        f"Accept: */*\r\n"
        f"Connection: close\r\n"
        f"\r\n"
    ).encode("ascii", errors="ignore")

    http_start = time.perf_counter()
    try:
        writer.write(req)
        await writer.drain()

        # Read just the status line (and maybe headers buffer) with a timeout
        status_line = await asyncio.wait_for(reader.readline(), timeout=read_timeout)
        # Optionally drain headers quickly (non-blocking best-effort)
        try:
            await asyncio.wait_for(reader.readuntil(separator=b"\r\n\r\n"), timeout=1.0)
        except Exception:
            pass

        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass

        if not status_line:
            raise IOError("No HTTP response")

        # Parse "HTTP/1.1 200 OK"
        parts = status_line.decode("iso-8859-1", errors="ignore").split()
        code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None
        http_ms = (time.perf_counter() - http_start) * 1000.0
        return code, tls_ms, http_ms

    except Exception as e:
        try:
            writer.close()
            await writer.wait_closed()
        except Exception:
            pass
        raise IOError(f"HTTP read failed: {e!r}")


async def check_target(provider: str, host: str, path: str) -> Result:
    t0 = time.perf_counter()

    try:
        # Guard the whole operation with TOTAL_TIMEOUT
        return await asyncio.wait_for(_check_target(provider, host, path), timeout=TOTAL_TIMEOUT)
    except asyncio.TimeoutError:
        return Result(provider, host, "TIMEOUT", None, "Overall timeout", None, None, None)
    except Exception as e:
        # Catch-all (should rarely happen)
        return Result(provider, host, "ERROR", None, f"Unexpected: {e!r}", None, None, None)


async def _check_target(provider: str, host: str, path: str) -> Result:
    # 1) DNS
    try:
        _, dns_ms = await resolve_host(host, DNS_TIMEOUT)
    except Exception as e:
        return Result(provider, host, "DNS_FAIL", None, str(e), None, None, None)

    # 2) TLS + 3) HTTP
    try:
        code, tls_ms, http_ms = await http_get_over_tls(host, path, CONNECT_TIMEOUT, HTTP_READ_TIMEOUT)
    except ConnectionError as e:
        # TLS connect failed
        return Result(provider, host, "TLS_FAIL", None, str(e), int(dns_ms), None, None)
    except IOError as e:
        # HTTP read/parse failed after TLS ok
        return Result(provider, host, "HTTP_FAIL", None, str(e), int(dns_ms), None, None)

    # Decide connectivity status:
    # If we got any HTTP code (even 401/403/404/429), connectivity is OK.
    status_text = "OK"
    detail = f"HTTP {code}"

    return Result(provider, host, status_text, code, detail, int(dns_ms), int(tls_ms), int(http_ms))


def format_table(results: list[Result]) -> str:
    # Sort: failures first, then by provider
    def sort_key(r: Result):
        fail_rank = 0 if r.status != "OK" else 1
        return (fail_rank, r.provider.lower())

    results_sorted = sorted(results, key=sort_key)

    # Column widths
    col_provider = max(len("Provider"), *(len(r.provider) for r in results_sorted))
    col_host = max(len("Host"), *(len(r.host) for r in results_sorted))
    def safe(s): return "" if s is None else str(s)

    header = f"{'Provider'.ljust(col_provider)}  {'Host'.ljust(col_host)}  {'Status':<10}  {'HTTP':<6}  {'DNS ms':>7}  {'TLS ms':>7}  {'HTTP ms':>8}  Detail"
    sep = "-" * len(header)
    lines = [header, sep]
    for r in results_sorted:
        line = (
            f"{r.provider.ljust(col_provider)}  "
            f"{r.host.ljust(col_host)}  "
            f"{r.status:<10}  "
            f"{safe(r.http_code):<6}  "
            f"{safe(r.dns_ms):>7}  "
            f"{safe(r.tls_ms):>7}  "
            f"{safe(r.http_ms):>8}  "
            f"{r.detail}"
        )
        lines.append(line)
    return "\n".join(lines)


async def main():
    print("\nAI API Connectivity Checker (no auth)\n")
    print(f"Targets: {len(TARGETS)} | Concurrency: {CONCURRENCY} | Timeouts: DNS={DNS_TIMEOUT}s, TLS={CONNECT_TIMEOUT}s, HTTP={HTTP_READ_TIMEOUT}s\n")

    sem = asyncio.Semaphore(CONCURRENCY)

    async def sem_task(p, h, path):
        async with sem:
            return await check_target(p, h, path)

    tasks = [asyncio.create_task(sem_task(p, h, path)) for (p, h, path) in TARGETS]
    results = await asyncio.gather(*tasks)

    # Summary counts
    ok = sum(1 for r in results if r.status == "OK")
    fail = len(results) - ok

    print(format_table(results))
    print("\nSummary:")
    print(f"  OK:     {ok}")
    print(f"  Failed: {fail}")

    if fail:
        print("\nNotes:")
        print(" - DNS_FAIL: name did not resolve within timeout.")
        print(" - TLS_FAIL: TCP/TLS handshake failed (firewall, proxy, SSL inspection, SNI, or block).")
        print(" - HTTP_FAIL: TLS succeeded but server did not return a readable HTTP status line in time.")
        print(" - TIMEOUT: overall guard timer exceeded.")
        print(" - For OK targets, HTTP 401/403/404/429 still means network connectivity is fine.")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
