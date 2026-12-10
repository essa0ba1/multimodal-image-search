# Image Search

Desktop app for multimodal image search. Add local images or a list of image URLs, embed them with an external vision model, and store the vectors in Qdrant. Search with a text description or with an example image.

## Architecture

- `app.py` — Flet UI with Search, Add Images, and Library tabs
- `indexer.py` — async queue that loads, validates, hashes, and embeds each image
- `client.py` — HTTP client for the embedding server
- `qdrant.py` — collection setup, upsert, and cosine search
- `state.py` — in-memory indexing status

Images are deduplicated by SHA-256. Originals are stored under the Flet app data directory and shown again after a restart by reading the Qdrant payloads.

## Requirements

- Python 3.10+
- The EmbeddingGemma-2 FastAPI server: [essa0ba1/embeddinggema2-onnx-api](https://github.com/essa0ba1/embeddinggema2-onnx-api), running at `http://127.0.0.1:8000`
- Qdrant storage comes from `qdrant-client` itself. Vectors are saved in `qdrant_data/` next to this app. No Docker container and no separate Qdrant process.

```bash
pip install -r requirements.txt
```

Clone and start the embedding server from that repo (`uv run fastapi dev main.py`), then:

```bash
flet run app.py
```

Image vectors use the vision route's `text_embedding`, which lives in the same space as text queries. The model name stored on each point defaults to `embeddinggemma-2`.

Optional variables:

| Variable | Default |
|---|---|
| `EMBEDDING_URL` | `http://127.0.0.1:8000/` |
| `EMBEDDING_MODEL` | `embeddinggemma-2` |
| `QDRANT_PATH` | `./qdrant_data` |
| `QDRANT_URL` | unset. Set this only to use a remote Qdrant server instead of the local files |
| `QDRANT_API_KEY` | empty, used only with `QDRANT_URL` |

Accepted uploads are JPG, PNG, and WEBP, up to 5 MB.
