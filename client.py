import httpx, mimetypes
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingClient:
    def __init__(self, base_url: str, api_key: str | None = None):
        self._http = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(120, connect=5),   # CPU inference is slow
            headers={"X-API-Key": api_key} if api_key else {},
        )

    async def embed_image(self, name: str, data: bytes) -> list[float]:
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        r = await self._http.post("/v1/embeddings/vision",
                                  files={"file": (name, data, mime)})
        r.raise_for_status()

        logger.info(f"Image embedding result for {name}: {len(r.json()['text_embedding'])}")
        return r.json()["text_embedding"]

    async def embed_query(self, text: str) -> list[float]:
        logger.info(f"Embedding query: {text}")
        r = await self._http.post("/v1/embeddings/text",
                                  json={"input_text": text, "task": "query_task"})
        r.raise_for_status()
        vec = r.json()["text_embedding"]
        return vec[0] if vec and isinstance(vec[0], list) else vec   # in case it returns a batch

    async def aclose(self):
        await self._http.aclose()