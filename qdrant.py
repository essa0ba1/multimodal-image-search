import os, uuid
from pathlib import Path
from qdrant_client import AsyncQdrantClient, models

COLLECTION = "images"
QDRANT_PATH = os.getenv(
    "QDRANT_PATH",
    str(Path(__file__).resolve().parent / "qdrant_data"),
)


def _client() -> AsyncQdrantClient:
    # QDRANT_URL switches to a remote server. The default is an on-disk
    # database in qdrant_data/, so no Docker or Qdrant process is required.
    url = os.getenv("QDRANT_URL")
    if url:
        return AsyncQdrantClient(
            url=url,
            api_key=os.getenv("QDRANT_API_KEY"),
            timeout=10,
            check_compatibility=False,
        )
    return AsyncQdrantClient(path=QDRANT_PATH)


qdrant = _client()


def point_id(sha: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, sha))


def _vector_size(info) -> int | None:
    vectors = info.config.params.vectors
    if isinstance(vectors, dict):
        vectors = next(iter(vectors.values()), None)
    return getattr(vectors, "size", None)


async def _create_collection(dim: int):
    await qdrant.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
    )


async def ensure_collection(dim: int):
    if not await qdrant.collection_exists(COLLECTION):
        await _create_collection(dim)
        return

    info = await qdrant.get_collection(COLLECTION)
    current = _vector_size(info)
    if current == dim:
        return
    if info.points_count:
        raise ValueError(
            f"Collection '{COLLECTION}' stores {current}-d vectors, "
            f"but this embedding is {dim}-d. "
            "Remove qdrant_data or set a new QDRANT_PATH."
        )
    await qdrant.delete_collection(COLLECTION)
    await _create_collection(dim)


async def exists(sha: str) -> bool:
    if not await qdrant.collection_exists(COLLECTION):
        return False
    found = await qdrant.retrieve(
        COLLECTION, ids=[point_id(sha)], with_payload=False, with_vectors=False
    )
    return bool(found)


async def save_image(sha, name, source, vision_vec, model_name):
    await ensure_collection(len(vision_vec))      # first save creates the collection
    await qdrant.upsert(COLLECTION, points=[models.PointStruct(
        id=point_id(sha),
        vector=vision_vec,
        payload={"name": name, "source": source, "sha": sha, "model": model_name},
    )])


async def search(query_vec, limit=20):
    if not await qdrant.collection_exists(COLLECTION):
        return []
    res = await qdrant.query_points(
        COLLECTION, query=query_vec, limit=limit, with_payload=True,
    )
    return [(p.score, p.payload) for p in res.points]


async def list_payloads() -> list[dict]:
    if not await qdrant.collection_exists(COLLECTION):
        return []
    out, offset = [], None
    while True:
        points, offset = await qdrant.scroll(
            COLLECTION, limit=256, offset=offset,
            with_payload=True, with_vectors=False,
        )
        out.extend(p.payload for p in points)
        if offset is None:
            return out


async def delete_image(sha: str):
    await qdrant.delete(
        COLLECTION, points_selector=models.PointIdsList(points=[point_id(sha)])
    )