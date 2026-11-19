"""
Shared Pytest Fixtures and Configuration for MLLab 4-Tier E2E Test Suite.
"""
import asyncio
import json
import os
import socket
import sys
from pathlib import Path
from typing import AsyncGenerator, Callable, List, Dict, Any

# Windows sandbox environment compatibility for asyncio in-process transport
if sys.platform == "win32":
    class _DummySocket:
        def fileno(self): return -1
        def close(self): pass
        def send(self, b): return len(b)
        def recv(self, n): return b""
        def setblocking(self, b): pass

    try:
        import _overlapped
        import asyncio.proactor_events
        import asyncio.windows_events

        socket.socketpair = lambda *args, **kwargs: (_DummySocket(), _DummySocket())
        asyncio.proactor_events.BaseProactorEventLoop._loop_self_reading = lambda self, f=None: None

        def _custom_write_to_self(self):
            try:
                _overlapped.PostQueuedCompletionStatus(self._proactor._iocp, 0, 0, 0)
            except Exception:
                pass

        asyncio.proactor_events.BaseProactorEventLoop._write_to_self = _custom_write_to_self

        _orig_poll = asyncio.windows_events.IocpProactor._poll

        def _safe_poll(self, timeout=None):
            try:
                return _orig_poll(self, timeout)
            except (TimeoutError, FileNotFoundError):
                return None
            except OSError as e:
                if getattr(e, "winerror", None) in (0, 2, 3, 6, 18, 87, 258):
                    return None
                raise

        asyncio.windows_events.IocpProactor._poll = _safe_poll
    except Exception:
        pass


import pytest
import pytest_asyncio
import httpx

# Ensure backend directory is in sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = WORKSPACE_ROOT / "backend"
FRONTEND_DIR = WORKSPACE_ROOT / "frontend"
SAMPLE_DATASETS_DIR = WORKSPACE_ROOT / "Sample Datasets"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app
from app.core.database import AsyncSessionLocal, run_migrations


@pytest.fixture(scope="session")
def workspace_root() -> Path:
    return WORKSPACE_ROOT


@pytest.fixture(scope="session")
def backend_dir() -> Path:
    return BACKEND_DIR


@pytest.fixture(scope="session")
def frontend_dir() -> Path:
    return FRONTEND_DIR


@pytest.fixture(scope="session")
def sample_datasets_dir() -> Path:
    return SAMPLE_DATASETS_DIR


@pytest.fixture(scope="session", autouse=True)
def setup_database():
    """Ensure database schema is up-to-date before running tests."""
    run_migrations()


@pytest_asyncio.fixture
async def api_client() -> AsyncGenerator[httpx.AsyncClient, None]:
    """In-process async test client for FastAPI application."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as client:
        yield client


@pytest_asyncio.fixture
async def db_session():
    """Async session for direct DB validation."""
    async with AsyncSessionLocal() as session:
        yield session


class SSEStreamCollector:
    """Helper to consume and collect Server-Sent Events from training stream."""

    @staticmethod
    async def collect_events(client: httpx.AsyncClient, run_id: str, timeout: float = 30.0) -> List[Dict[str, Any]]:
        events = []
        async with client.stream("GET", f"/api/training/{run_id}/stream", timeout=timeout) as response:
            if response.status_code != 200:
                body = await response.aread()
                try:
                    detail = json.loads(body.decode("utf-8")).get("detail", body.decode("utf-8"))
                except Exception:
                    detail = body.decode("utf-8")
                raise httpx.HTTPStatusError(
                    f"SSE stream failed with status {response.status_code}: {detail}",
                    request=response.request,
                    response=response,
                )
            async for line in response.aiter_lines():
                line = line.strip()
                if line.startswith("data:"):
                    payload_str = line[len("data:"):].strip()
                    if payload_str:
                        try:
                            event = json.loads(payload_str)
                            events.append(event)
                        except json.JSONDecodeError:
                            pass
        return events


@pytest.fixture
def sse_collector() -> SSEStreamCollector:
    return SSEStreamCollector()
