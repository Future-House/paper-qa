"""Offline regression tests for partitioned retrieval."""

import asyncio
from unittest.mock import MagicMock, call

import pytest
import pytest_asyncio
from lmi import EmbeddingModel, EmbeddingModes

from paperqa import Doc, Docs, NumpyVectorStore, Text

pytestmark = [pytest.mark.offline, pytest.mark.asyncio]


@pytest.fixture(name="texts")
def fixture_texts() -> list[Text]:
    doc = Doc(docname="source", citation="source", dockey="source")
    return [
        Text(name=name, text=name, doc=doc, embedding=embedding)
        for name, embedding in (
            ("other", [0.0, 1.0]),
            ("second", [0.6, 0.8]),
            ("best", [1.0, 0.0]),
        )
    ]


@pytest_asyncio.fixture(name="store")
async def fixture_store(texts: list[Text]) -> NumpyVectorStore:
    store = NumpyVectorStore()
    await store.add_texts_and_embeddings(texts)
    return store


@pytest.fixture(name="model")
def fixture_model() -> MagicMock:
    embedding = MagicMock(spec=EmbeddingModel)
    embedding.embed_documents.return_value = [[1.0, 0.0]]
    return embedding


@pytest.mark.parametrize(("count", "k"), [(0, 3), (3, 0)])
async def test_empty_search_skips_embedding(
    texts: list[Text], model: MagicMock, count: int, k: int
) -> None:
    store = NumpyVectorStore()
    await store.add_texts_and_embeddings(texts[:count])
    assert await store.similarity_search("plain", k, model) == ([], [])
    hits, scores = await store.partitioned_similarity_search(
        "grouped", k, model, lambda _: 0
    )
    assert (hits, scores) == ([], [])
    model.embed_documents.assert_not_awaited()


async def test_partitioned_search_interleaves_hits_from_one_query_embedding(
    store: NumpyVectorStore, model: MagicMock
) -> None:
    other, second, best = store.texts

    hits, scores = await store.partitioned_similarity_search(
        "query", 3, model, lambda t: int(t == other)
    )

    assert hits == [best, other, second]
    assert scores == pytest.approx([1.0, 0.0, 0.6])
    model.embed_documents.assert_awaited_once_with(["query"])
    assert model.set_mode.call_args_list == [
        call(EmbeddingModes.QUERY),
        call(EmbeddingModes.DOCUMENT),
    ]


async def test_invalid_partition_does_not_request_embedding(
    store: NumpyVectorStore, model: MagicMock
) -> None:
    partition = MagicMock(side_effect=ValueError("missing group"))

    with pytest.raises(ValueError, match="missing group"):
        await store.partitioned_similarity_search("query", 3, model, partition)
    model.embed_documents.assert_not_awaited()


async def test_plain_search_during_partitioned_search(
    texts: list[Text], model: MagicMock
) -> None:
    docs = Docs(texts=texts)
    other, second, best = texts

    async def embed(_: list[str]) -> list[list[float]]:
        # Run a second request while the partitioned search awaits its embedding.
        plain = await asyncio.create_task(
            docs.retrieve_texts("plain", 3, embedding_model=model)
        )
        assert plain == [best, second, other]
        return [[1.0, 0.0]]

    grouped_model = MagicMock(spec=EmbeddingModel)
    grouped_model.embed_documents.side_effect = embed
    grouped = await docs.retrieve_texts(
        "grouped",
        3,
        embedding_model=grouped_model,
        partitioning_fn=lambda t: int(t != other),
    )
    assert grouped == [other, best, second]


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_failed_partitioned_search_does_not_affect_next_search(
    store: NumpyVectorStore, model: MagicMock, error: type[BaseException]
) -> None:
    other, second, best = store.texts
    failure = error("embedding failed")
    model.embed_documents.side_effect = failure
    with pytest.raises(error) as raised:
        await store.partitioned_similarity_search(
            "fail", 3, model, lambda t: int(t != other)
        )
    assert raised.value is failure
    mode_after_error = model.set_mode.call_args

    model.embed_documents.side_effect = None
    hits, _ = await store.similarity_search("retry", 3, model)
    assert hits == [best, second, other]
    assert mode_after_error == call(EmbeddingModes.DOCUMENT)


@pytest.mark.parametrize("replace", [False, True])
async def test_partitioned_search_uses_current_rows_after_embedding(
    texts: list[Text], model: MagicMock, replace: bool
) -> None:
    store = NumpyVectorStore()
    await store.add_texts_and_embeddings(texts[:1])
    other, second, best = texts

    async def add_texts(_: list[str]) -> list[list[float]]:
        if replace:
            store.clear()
        await store.add_texts_and_embeddings(texts[1:])
        return [[1.0, 0.0]]

    model.embed_documents.side_effect = add_texts
    hits, _ = await store.partitioned_similarity_search(
        "query", 3, model, lambda t: int(t != other)
    )
    assert hits == ([best, second] if replace else [other, best, second])


async def test_plain_search_cleared_while_embedding(
    store: NumpyVectorStore, model: MagicMock
) -> None:
    def clear(_: list[str]) -> list[list[float]]:
        store.clear()
        return [[1.0, 0.0]]

    model.embed_documents.side_effect = clear
    assert await store.similarity_search("query", 3, model) == ([], [])
