import pytest

from paperqa import Doc, QdrantVectorStore, Text


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize("vector_name", [None, "body"])
async def test_load_docs_follows_uuid_scroll_offsets(vector_name: str | None) -> None:
    pytest.importorskip("qdrant_client")
    store = QdrantVectorStore(vector_name=vector_name)
    doc = Doc(docname="Paper", dockey="paper", citation="Paper, 2026")
    texts = [
        Text(
            text=f"Passage {i}",
            name=f"Paper chunk {i}",
            doc=doc,
            embedding=[1.0, float(i)],
        )
        for i in range(5)
    ]
    try:
        # The store generates UUID point IDs. Five chunks require three scroll pages.
        await store.add_texts_and_embeddings(texts)
        loaded = await QdrantVectorStore.load_docs(
            store.client, store.collection_name, vector_name=vector_name, batch_size=2
        )
        assert sorted(t.text for t in loaded.texts) == [t.text for t in texts]
        assert set(loaded.docs) == {doc.dockey}
        assert all(t.embedding is not None for t in loaded.texts)
    finally:
        await store.aclose()


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(("batch_size", "max_concurrent_requests"), [(0, 1), (1, 0)])
async def test_load_docs_rejects_invalid_page_limits(
    batch_size: int, max_concurrent_requests: int
) -> None:
    pytest.importorskip("qdrant_client")
    store = QdrantVectorStore()
    try:
        with pytest.raises(ValueError, match="must be positive"):
            await QdrantVectorStore.load_docs(
                store.client,
                store.collection_name,
                batch_size=batch_size,
                max_concurrent_requests=max_concurrent_requests,
            )
    finally:
        await store.aclose()
