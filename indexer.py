import asyncio, hashlib, os
from pathlib import Path
import httpx
from qdrant_client.http.exceptions import ResponseHandlingException
from state import AppState, ImageItem, Status

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "embeddinggemma-2")
MAX_IMAGE_BYTES = 5 * 1024 * 1024
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp"}
MAX_NET_FAILS = 3
APP_DATA = Path(os.getenv("FLET_APP_STORAGE_DATA", str(Path(__file__).parent)))
ASSETS_DIR = APP_DATA / "assets"
ORIGINALS_DIR = ASSETS_DIR / "originals"


class ServerUnreachable(Exception):
    """args[0] says which server: 'embedding server' or 'Qdrant'."""


def store_original(data: bytes, sha: str, suffix: str) -> None:
    ORIGINALS_DIR.mkdir(parents=True, exist_ok=True)
    path = ORIGINALS_DIR / f"{sha}{suffix}"
    if not path.exists():
        path.write_bytes(data)


def original_asset(sha: str) -> str | None:
    for suffix in ALLOWED_EXT:
        path = ORIGINALS_DIR / f"{sha}{suffix}"
        if path.is_file():
            return f"originals/{path.name}"
    return None


class Indexer:
    def __init__(self, client, store, state: AppState):
        self.client, self.store, self.state = client, store, state
        self.error: str | None = None
        self.running = False
        self._queue: asyncio.Queue[ImageItem] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._http = httpx.AsyncClient(timeout=15, follow_redirects=True)

    # ---------- public API ----------
    def enqueue(self, items: list[ImageItem]):
        for item in items:
            key = item.path or item.url
            old = self.state.items.get(key)
            if old and old.status != Status.FAILED:
                continue
            item.status, item.error = Status.PENDING, None
            self.state.items[key] = item
            self._queue.put_nowait(item)
        self.error = None
        self.state.notify()
        self._ensure_worker()

    def cancel(self):
        if self._worker:
            self._worker.cancel()

    def retry_failed(self):
        self.enqueue([i for i in self.state.items.values() if i.status == Status.FAILED])

    def resume_pending(self):
        queued = {id(i) for i in self._queue._queue}
        for item in self.state.items.values():
            if item.status == Status.PENDING and id(item) not in queued:
                self._queue.put_nowait(item)
        self.error = None
        self._ensure_worker()

    async def aclose(self):
        await self._http.aclose()

    # ---------- worker ----------
    def _ensure_worker(self):
        if self._worker is None or self._worker.done():
            self.running = True
            self._worker = asyncio.create_task(self._run())

    async def _run(self):
        net_fails = 0
        current: ImageItem | None = None
        try:
            while not self._queue.empty():
                current = self._queue.get_nowait()
                current.status = Status.RUNNING
                self.state.notify()
                try:
                    await self._process(current)
                    current.status = Status.DONE
                    net_fails = 0
                except ServerUnreachable as e:
                    net_fails += 1
                    current.status = Status.PENDING
                    if net_fails >= MAX_NET_FAILS:
                        self.error = f"Can't reach {e.args[0] if e.args else 'server'}"
                        self._drain_to_pending()
                        return
                    self._queue.put_nowait(current)
                except Exception as e:
                    current.status, current.error = Status.FAILED, self._describe(e)
                self.state.notify()
        except asyncio.CancelledError:
            if current and current.status == Status.RUNNING:
                current.status = Status.PENDING
            self._drain_to_pending()
            raise
        finally:
            self.running = False
            self.state.notify()

    def _drain_to_pending(self):
        while not self._queue.empty():
            self._queue.get_nowait().status = Status.PENDING

    # ---------- one image ----------
    async def _process(self, item: ImageItem):
        data = await self._load(item)
        self._precheck(item, data)
        item.sha = hashlib.sha256(data).hexdigest()
        await asyncio.to_thread(
            store_original, data, item.sha, Path(item.name).suffix.lower()
        )

        # same image already in the library (e.g. loaded from Qdrant): don't show it twice
        if any(o is not item and o.sha == item.sha for o in self.state.items.values()):
            self.state.items.pop(item.path or item.url, None)
            return

        if not await self._store(self.store.exists, item.sha):
            vec = await self._embed(item.name, data)
            await self._store(self.store.save_image, item.sha, item.name,
                              item.url or item.name, vec, MODEL_NAME)

    async def _load(self, item: ImageItem) -> bytes:
        if item.path:
            return await asyncio.to_thread(Path(item.path).read_bytes)
        r = await self._http.get(item.url)
        r.raise_for_status()
        return r.content

    @staticmethod
    def _precheck(item: ImageItem, data: bytes):
        if not data:
            raise ValueError("Empty file")
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError("Image is larger than 5 MB")
        if Path(item.name).suffix.lower() not in ALLOWED_EXT:
            raise ValueError("Unsupported format (use JPG, PNG or WEBP)")

    async def _embed(self, name: str, data: bytes, attempts: int = 3) -> list[float]:
        for i in range(attempts):
            try:
                return await self.client.embed_image(name, data)
            except httpx.HTTPStatusError as e:
                if e.response.status_code < 500:
                    raise                               # 4xx: bad image, don't retry
            except httpx.TransportError:
                pass
            if i == attempts - 1:
                raise ServerUnreachable("embedding server")
            await asyncio.sleep(2 ** i)

    @staticmethod
    async def _store(fn, *args):
        try:
            return await fn(*args)
        except (ResponseHandlingException, ConnectionError):
            raise ServerUnreachable("Qdrant")

    @staticmethod
    def _describe(e: Exception) -> str:
        if isinstance(e, httpx.HTTPStatusError):
            try:
                detail = e.response.json().get("detail", "")
            except Exception:
                detail = ""
            return f"{e.response.status_code}: {detail or e.response.reason_phrase}"
        return str(e) or e.__class__.__name__