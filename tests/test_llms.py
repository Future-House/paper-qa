import numpy as np
import pytest
from lmi import EmbeddingModel

from paperqa import Doc, NumpyVectorStore
from paperqa.llms import cosine_similarity

pytestmark = pytest.mark.offline


def test_pairwise_cosine_uses_both_row_norms() -> None:
    queries = np.array([[3.0, 0.0], [0.0, 2.0]])
    candidates = np.array([[0.0, 4.0], [3.0, 4.0], [-2.0, 0.0]])
    np.testing.assert_allclose(
        cosine_similarity(queries, candidates), [[0, 0.6, -1], [1, 0.8, 0]]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scale", [0.1, 1.0])
async def test_mmr_is_invariant_to_embedding_scale(scale: float) -> None:
    class QueryEmbedding(EmbeddingModel):
        name: str = "test"

        async def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    store = NumpyVectorStore(mmr_lambda=0.25)
    documents = [
        Doc(docname=name, dockey=name, citation=name, embedding=embedding)
        for name, embedding in (
            ("closest", [1.0, 0.0]),
            ("similar", [0.8 * scale, 0.6 * scale]),
            ("orthogonal", [0.0, 1.0]),
        )
    ]
    await store.add_texts_and_embeddings(documents)
    results, scores = await store.max_marginal_relevance_search(
        "query", k=2, fetch_k=3, embedding_model=QueryEmbedding()
    )

    assert results == [documents[0], documents[2]]
    assert scores == pytest.approx([1.0, 0.0])
