from __future__ import annotations

import base64
import contextlib
import csv
import json
import logging
import os
import pathlib
import pickle
import re
import sys
import zlib
from collections import Counter
from collections.abc import AsyncIterator, Callable, Sequence
from enum import StrEnum, auto
from typing import TYPE_CHECKING, Any, ClassVar, cast
from uuid import UUID

import anyio
import numpy as np
from pydantic import BaseModel, JsonValue
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from tantivy import (  # pylint: disable=no-name-in-module
    Document,
    Index,
    Query,
    Schema,
    SchemaBuilder,
    Searcher,
)
from tenacity import (
    RetryError,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)

from paperqa.docs import Docs
from paperqa.llms import NumpyVectorStore
from paperqa.settings import IndexSettings, get_settings
from paperqa.types import VAR_MATCH_LOOKUP, Doc, DocDetails, Text
from paperqa.utils import ImpossibleParsingError, clean_possessives, hexdigest

from .models import SupportsPickle

if TYPE_CHECKING:
    from tantivy import IndexWriter

    from paperqa.settings import MaybeSettings, Settings

logger = logging.getLogger(__name__)


class AsyncRetryError(Exception):
    """Flags a retry for another tenacity attempt."""


class UnsafePickleError(ValueError):
    """Raised when pickle deserialization is attempted without opt-in."""


def _load_index_files_mapping(
    content: bytes,
    file_index_path: anyio.Path,
    *,
    allow_unsafe_pickle: bool,
) -> dict[str, str]:
    """Decode compressed JSON (or opted-in legacy pickle) ``files.zip`` index map."""
    decompressed = zlib.decompress(content)
    try:
        loaded = json.loads(decompressed.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        if not allow_unsafe_pickle:
            raise UnsafePickleError(
                f"Refusing to unpickle legacy index file {file_index_path} when"
                " allow_unsafe_pickle=False. Rebuild the index or pass"
                " allow_unsafe_pickle=True only for trusted indexes."
            ) from exc
        loaded = pickle.loads(decompressed)  # noqa: S301
    if not isinstance(loaded, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in loaded.items()
    ):
        raise TypeError(f"Invalid index_files mapping in {file_index_path}.")
    return loaded


def _encode_media_info(val: Any) -> Any:
    if isinstance(val, tuple):
        return {
            "__pqa_type__": "tuple",
            "value": [_encode_media_info(item) for item in val],
        }
    if isinstance(val, (bytes, bytearray)):
        return {
            "__pqa_type__": "bytes",
            "value": base64.b64encode(bytes(val)).decode("ascii"),
        }
    if isinstance(val, list):
        return [_encode_media_info(item) for item in val]
    if isinstance(val, dict):
        return {k: _encode_media_info(v) for k, v in val.items()}
    if isinstance(val, (str, int, float, bool)) or val is None:
        return val
    if isinstance(val, Sequence) or (
        hasattr(val, "__len__") and hasattr(val, "__getitem__")
    ):
        return {
            "__pqa_type__": "tuple",
            "value": [_encode_media_info(val[i]) for i in range(len(val))],
        }
    return val


def _decode_media_info(val: Any) -> Any:
    if isinstance(val, dict):
        if val.keys() == {"__pqa_type__", "value"}:
            tag = val["__pqa_type__"]
            if tag == "tuple":
                return tuple(_decode_media_info(item) for item in val["value"])
            if tag == "bytes":
                return base64.b64decode(val["value"])
        return {k: _decode_media_info(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_decode_media_info(item) for item in val]
    return val


def _encode_doc_key(key: Any) -> list[str | int | bool]:
    if isinstance(key, bool):
        return ["bool", key]
    if isinstance(key, int):
        return ["int", key]
    if isinstance(key, str):
        return ["str", key]
    if isinstance(key, UUID):
        return ["uuid", str(key)]
    raise ValueError(
        f"Unsupported DocKey type {type(key).__name__!r} for JSON_DOCS_COMPRESSED."
    )


def _decode_doc_key(encoded: Sequence[Any]) -> Any:
    tag, val = encoded
    if tag == "bool":
        return bool(val)
    if tag == "int":
        return int(val)
    if tag == "str":
        return str(val)
    if tag == "uuid":
        return UUID(str(val))
    raise ValueError(f"Unsupported serialized DocKey tag {tag!r}.")


_DOCS_JSON_FIELDS = frozenset(
    {
        *Docs.model_fields,
        "_pqa_storage_type",
        "_typed_docs",
        "_typed_deleted_dockeys",
        "_typed_text_dockeys",
        "_texts_index_texts",
    }
)


def _serialize_docs_json(docs: Docs) -> bytes:
    """Serialize ``Docs`` to compressed UTF-8 JSON while preserving ``DocKey`` types."""
    raw = docs.model_dump(mode="json", fallback=_encode_media_info)
    raw["_pqa_storage_type"] = "Docs"
    if any(
        not isinstance(k, str) or not isinstance(v.dockey, str) or type(v) is Doc
        for k, v in docs.docs.items()
    ):
        typed_docs = []
        for k, v in docs.docs.items():
            doc_cls_name = "DocDetails" if isinstance(v, DocDetails) else "Doc"
            typed_docs.append(
                [
                    _encode_doc_key(k),
                    _encode_doc_key(v.dockey),
                    doc_cls_name,
                    v.model_dump(mode="json"),
                ]
            )
        raw["docs"] = {}
        raw["_typed_docs"] = typed_docs
    if any(not isinstance(k, str) for k in docs.deleted_dockeys):
        raw["deleted_dockeys"] = []
        raw["_typed_deleted_dockeys"] = [
            _encode_doc_key(k) for k in docs.deleted_dockeys
        ]
    typed_text_dockeys = [
        [idx, _encode_doc_key(t.doc.dockey)]
        for idx, t in enumerate(docs.texts)
        if not isinstance(t.doc.dockey, str)
    ]
    if typed_text_dockeys:
        raw["_typed_text_dockeys"] = typed_text_dockeys
    for idx, t in enumerate(docs.texts):
        if isinstance(raw.get("texts"), list) and idx < len(raw["texts"]):
            _encode_media_in_text_dict(t, raw["texts"][idx])
    if isinstance(docs.texts_index, NumpyVectorStore) and docs.texts_index.texts:
        pos_by_id = {id(t): idx for idx, t in enumerate(docs.texts)}
        raw["_texts_index_texts"] = [
            (pos_by_id[id(t)] if id(t) in pos_by_id else _serialize_detached_ti_text(t))
            for t in docs.texts_index.texts
        ]
    return zlib.compress(json.dumps(raw).encode("utf-8"))


def _encode_media_in_text_dict(text_obj: Any, text_raw: Any) -> None:
    if not isinstance(text_obj, Text) or not text_obj.media:
        return
    if not isinstance(text_raw, dict):
        return
    raw_media = text_raw.get("media", ())
    for m_idx, media_obj in enumerate(text_obj.media):
        if m_idx < len(raw_media) and media_obj.info:
            raw_media[m_idx]["info"] = _encode_media_info(media_obj.info)


def _serialize_detached_ti_text(text_obj: Any) -> Any:
    t_raw = text_obj.model_dump(mode="json", fallback=_encode_media_info)
    _encode_media_in_text_dict(text_obj, t_raw)
    if isinstance(text_obj, Text) and not isinstance(text_obj.doc.dockey, str):
        return [t_raw, _encode_doc_key(text_obj.doc.dockey)]
    return t_raw


def _serialize_json_model_compressed(data: BaseModel) -> bytes:
    model_name = type(data).__name__
    if model_name not in _JSON_ALLOWLISTED_MODELS:
        dumped = data.model_dump(mode="json")
        if isinstance(dumped, dict):
            dumped["_pqa_storage_type"] = "__raw__"
            return zlib.compress(json.dumps(dumped).encode("utf-8"))
        return zlib.compress(data.model_dump_json().encode("utf-8"))
    raw = data.model_dump(mode="json", fallback=_encode_media_info)
    raw["_pqa_storage_type"] = model_name
    if isinstance(data, Doc) and not isinstance(data.dockey, str):
        raw["_typed_dockey"] = _encode_doc_key(data.dockey)
    elif isinstance(data, Text):
        if not isinstance(data.doc.dockey, str):
            raw["_typed_dockey"] = _encode_doc_key(data.doc.dockey)
        _encode_media_in_text_dict(data, raw)
    return zlib.compress(json.dumps(raw).encode("utf-8"))


def _restore_media_info_in_text_dict(text_raw: Any) -> Any:
    if isinstance(text_raw, dict) and isinstance(text_raw.get("media"), list):
        decoded = dict(text_raw)
        decoded["media"] = [
            (
                {**m, "info": _decode_media_info(m["info"])}
                if isinstance(m, dict) and "info" in m
                else m
            )
            for m in text_raw["media"]
        ]
        return decoded
    return text_raw


def _extract_doc_identity(doc_dict: Any) -> tuple[str | None, str | None]:
    if not isinstance(doc_dict, dict):
        return None, None
    docname = doc_dict.get("docname")
    dockey = doc_dict.get("dockey")
    return (
        docname if isinstance(docname, str) else None,
        dockey if isinstance(dockey, str) else None,
    )


def _apply_doc_identity(doc: Doc, identity: tuple[str | None, str | None]) -> None:
    docname, dockey = identity
    if docname is not None:
        object.__setattr__(doc, "docname", docname)
    if dockey is not None:
        object.__setattr__(doc, "dockey", dockey)


def _restore_texts_index(
    docs: Docs, ti_raw: dict[str, Any], ti_texts_refs: Any
) -> NumpyVectorStore:
    texts_hashes = set(ti_raw.get("texts_hashes", ()))
    if isinstance(ti_texts_refs, list):
        restored_texts = []
        for ref in ti_texts_refs:
            if isinstance(ref, int):
                restored_texts.append(docs.texts[ref])
            elif isinstance(ref, list):
                t_raw = _restore_media_info_in_text_dict(ref[0])
                identity = _extract_doc_identity(
                    t_raw.get("doc") if isinstance(t_raw, dict) else None
                )
                txt_obj = Text.model_validate(t_raw)
                _apply_doc_identity(txt_obj.doc, identity)
                object.__setattr__(txt_obj.doc, "dockey", _decode_doc_key(ref[1]))
                restored_texts.append(txt_obj)
            else:
                t_raw = _restore_media_info_in_text_dict(ref)
                identity = _extract_doc_identity(
                    t_raw.get("doc") if isinstance(t_raw, dict) else None
                )
                txt_obj = Text.model_validate(t_raw)
                _apply_doc_identity(txt_obj.doc, identity)
                restored_texts.append(txt_obj)
    elif texts_hashes:
        restored_texts = [t for t in docs.texts if hash(t) in texts_hashes]
    else:
        restored_texts = []
    texts_index = NumpyVectorStore(
        mmr_lambda=ti_raw.get("mmr_lambda", 1.0),
        texts_hashes=texts_hashes,
        texts=list(restored_texts),
    )
    if restored_texts and all(t.embedding is not None for t in restored_texts):
        texts_index._embeddings_matrix = np.array([t.embedding for t in restored_texts])
    return texts_index


def _deserialize_docs_json(raw: dict[str, Any]) -> Docs:
    """Reconstruct a ``Docs`` instance from its JSON-serialized dictionary."""
    data = dict(raw)
    data.pop("_pqa_storage_type", None)
    ti_raw = data.pop("texts_index", None)
    typed_docs = data.pop("_typed_docs", None)
    typed_deleted = data.pop("_typed_deleted_dockeys", None)
    typed_text_dockeys = data.pop("_typed_text_dockeys", None)
    ti_texts_refs = data.pop("_texts_index_texts", None)
    raw_texts = data.get("texts")
    text_identities: list[tuple[str | None, str | None]] = []
    if isinstance(raw_texts, list):
        data["texts"] = [_restore_media_info_in_text_dict(t) for t in raw_texts]
        text_identities = [
            _extract_doc_identity(t.get("doc") if isinstance(t, dict) else None)
            for t in data["texts"]
        ]
    raw_docs = data.get("docs")
    docs_identities = (
        {k: _extract_doc_identity(doc_dict) for k, doc_dict in raw_docs.items()}
        if isinstance(raw_docs, dict)
        else {}
    )
    docs = Docs.model_validate(data)
    for k, identity in docs_identities.items():
        if k in docs.docs:
            _apply_doc_identity(docs.docs[k], identity)
    if isinstance(typed_docs, list):
        restored_docs: dict[Any, Doc | DocDetails] = {}
        for encoded_key, encoded_dockey, doc_cls_name, doc_dict in typed_docs:
            doc_cls = DocDetails if doc_cls_name == "DocDetails" else Doc
            identity = _extract_doc_identity(doc_dict)
            parsed_doc = doc_cls.model_validate(doc_dict)
            _apply_doc_identity(parsed_doc, identity)
            object.__setattr__(parsed_doc, "dockey", _decode_doc_key(encoded_dockey))
            restored_docs[_decode_doc_key(encoded_key)] = parsed_doc
        docs.docs = restored_docs
    if isinstance(typed_deleted, list):
        docs.deleted_dockeys = {_decode_doc_key(entry) for entry in typed_deleted}
    for idx, identity in enumerate(text_identities):
        if idx < len(docs.texts):
            _apply_doc_identity(docs.texts[idx].doc, identity)
    if isinstance(typed_text_dockeys, list):
        for idx, encoded_dockey in typed_text_dockeys:
            object.__setattr__(
                docs.texts[idx].doc, "dockey", _decode_doc_key(encoded_dockey)
            )
    if isinstance(ti_raw, dict):
        docs.texts_index = _restore_texts_index(docs, ti_raw, ti_texts_refs)
    return docs


_JSON_ALLOWLISTED_MODELS: dict[str, type[BaseModel]] = {
    "DocDetails": DocDetails,
    "Doc": Doc,
    "Text": Text,
}


class SearchDocumentStorage(StrEnum):
    """Method to serialize a document."""

    JSON_MODEL_DUMP = auto()  # utf-8 JSON dump
    JSON_DOCS_COMPRESSED = auto()  # utf-8 JSON dump of Docs + zlib compression
    PICKLE_COMPRESSED = auto()  # pickle + zlib compression
    PICKLE_UNCOMPRESSED = auto()  # pickle

    def extension(self) -> str:
        if self == SearchDocumentStorage.JSON_MODEL_DUMP:
            return "json"
        if self == SearchDocumentStorage.JSON_DOCS_COMPRESSED:
            return "json.zlib"
        if self == SearchDocumentStorage.PICKLE_COMPRESSED:
            return "zip"
        return "pkl"

    def write_to_string(self, data: BaseModel | SupportsPickle) -> bytes:
        if self == SearchDocumentStorage.JSON_MODEL_DUMP:
            if isinstance(data, BaseModel):
                return data.model_dump_json().encode("utf-8")
            raise ValueError("JSON_MODEL_DUMP requires a BaseModel object.")
        if self == SearchDocumentStorage.JSON_DOCS_COMPRESSED:
            if isinstance(data, Docs):
                return _serialize_docs_json(data)
            if isinstance(data, BaseModel):
                return _serialize_json_model_compressed(data)
            raise ValueError("JSON_DOCS_COMPRESSED requires a BaseModel object.")
        if self == SearchDocumentStorage.PICKLE_COMPRESSED:
            return zlib.compress(pickle.dumps(data))
        return pickle.dumps(data)

    def read_from_string(
        self, data: str | bytes, *, allow_unsafe_pickle: bool = False
    ) -> BaseModel | SupportsPickle | JsonValue:
        if self == SearchDocumentStorage.JSON_MODEL_DUMP:
            return json.loads(data)
        if self == SearchDocumentStorage.JSON_DOCS_COMPRESSED:
            raw_bytes = data.encode("utf-8") if isinstance(data, str) else data
            payload = json.loads(zlib.decompress(raw_bytes).decode("utf-8"))
            if isinstance(payload, dict):
                storage_type = payload.get("_pqa_storage_type")
                if storage_type == "__raw__":
                    raw_payload = dict(payload)
                    raw_payload.pop("_pqa_storage_type", None)
                    return raw_payload
                if storage_type == "Docs" or (
                    storage_type is None
                    and payload.keys() <= _DOCS_JSON_FIELDS
                    and bool(
                        payload.keys()
                        & {"docs", "texts", "docnames", "texts_index", "_typed_docs"}
                    )
                ):
                    return _deserialize_docs_json(payload)
                if (
                    isinstance(storage_type, str)
                    and storage_type in _JSON_ALLOWLISTED_MODELS
                ):
                    model_data = dict(payload)
                    model_data.pop("_pqa_storage_type", None)
                    typed_dockey = model_data.pop("_typed_dockey", None)
                    if storage_type == "Text":
                        model_data = _restore_media_info_in_text_dict(model_data)
                    identity = _extract_doc_identity(
                        model_data.get("doc") if storage_type == "Text" else model_data
                    )
                    obj = _JSON_ALLOWLISTED_MODELS[storage_type].model_validate(
                        model_data
                    )
                    if isinstance(obj, Doc):
                        _apply_doc_identity(obj, identity)
                    elif isinstance(obj, Text):
                        _apply_doc_identity(obj.doc, identity)
                    if typed_dockey is not None:
                        if isinstance(obj, Doc):
                            object.__setattr__(
                                obj, "dockey", _decode_doc_key(typed_dockey)
                            )
                        elif isinstance(obj, Text):
                            object.__setattr__(
                                obj.doc, "dockey", _decode_doc_key(typed_dockey)
                            )
                    return obj
            return payload
        if not allow_unsafe_pickle:
            raise UnsafePickleError(
                "Refusing to deserialize pickled search index data when"
                " allow_unsafe_pickle=False. Rebuild the index with JSON storage or"
                " pass allow_unsafe_pickle=True only for trusted indexes."
            )
        if self == SearchDocumentStorage.PICKLE_COMPRESSED:
            return pickle.loads(zlib.decompress(data))  # type: ignore[arg-type] # noqa: S301  # ty: ignore[invalid-argument-type]
        return pickle.loads(data)  # type: ignore[arg-type] # noqa: S301  # ty: ignore[invalid-argument-type]


# Cache keys are a two-tuple of index name and absolute index directory
# Cache values are a two-tuple of an opened Index instance and the count
# of SearchIndex instances currently referencing that Index
_OPENED_INDEX_CACHE: dict[tuple[str, str], tuple[Index, int]] = {}
DONT_USE_OPENED_INDEX_CACHE = (
    os.environ.get("PQA_INDEX_DONT_CACHE_INDEXES", "").lower() in VAR_MATCH_LOOKUP
)


def reap_opened_index_cache() -> None:
    """Delete any unreferenced Index instances from the Index cache."""
    for index_name, (index, count) in _OPENED_INDEX_CACHE.items():
        if count == 0:
            _OPENED_INDEX_CACHE.pop(index_name)
            del index


class SearchIndex:
    """Wrapper around a tantivy.Index exposing higher-level behaviors for documents."""

    REQUIRED_FIELDS: ClassVar[list[str]] = ["file_location", "body"]

    def __init__(
        self,
        fields: Sequence[str] | None = None,
        index_name: str = "pqa_index",
        index_directory: str | os.PathLike | None = None,
        storage: SearchDocumentStorage = SearchDocumentStorage.JSON_DOCS_COMPRESSED,
        allow_unsafe_pickle: bool = False,
    ):
        if fields is None:
            fields = self.REQUIRED_FIELDS
        self.fields = fields
        if not all(f in self.fields for f in self.REQUIRED_FIELDS):
            raise ValueError(
                f"{self.REQUIRED_FIELDS} must be included in search index fields."
            )
        self.index_name = index_name
        if index_directory is None:  # Pull from settings
            index_directory = cast(
                Callable[[], str | os.PathLike],
                IndexSettings.model_fields["index_directory"].default_factory,
            )()
        self._index_directory = index_directory
        self._schema: Schema | None = None
        self._index: Index | None = None
        self._searcher: Searcher | None = None
        self._writer: IndexWriter | None = None
        self._index_files: dict[str, str] = {}
        self.changed = False
        self.storage = storage
        self.allow_unsafe_pickle = allow_unsafe_pickle

    @property
    async def index_directory(  # TODO: rename to index_root_directory
        self,
    ) -> anyio.Path:
        directory = anyio.Path(self._index_directory).joinpath(self.index_name)
        await directory.mkdir(parents=True, exist_ok=True)
        return directory

    @property
    async def index_filename(  # TODO: rename to index_meta_directory
        self,
    ) -> anyio.Path:
        """Directory to store files used to house index internals."""
        index_dir = (await self.index_directory) / "index"
        await index_dir.mkdir(exist_ok=True)
        return index_dir

    @property
    async def docs_index_directory(self) -> anyio.Path:
        """Directory to store documents (e.g. chunked PDFs) given the storage type."""
        docs_dir = (await self.index_directory) / "docs"
        await docs_dir.mkdir(exist_ok=True)
        return docs_dir

    @property
    async def file_index_filename(self) -> anyio.Path:
        """File containing a zlib-compressed JSON mapping of the index_files."""
        return (await self.index_directory) / "files.zip"

    @property
    def schema(self) -> Schema:
        if not self._schema:
            schema_builder = SchemaBuilder()
            for field in self.fields:
                schema_builder.add_text_field(field, stored=True)
            self._schema = schema_builder.build()
        return self._schema

    @property
    async def index(self) -> Index:
        if not self._index:
            index_meta_directory = await self.index_filename
            if await (index_meta_directory / "meta.json").exists():
                if DONT_USE_OPENED_INDEX_CACHE:
                    self._index = Index.open(path=str(index_meta_directory))
                else:
                    key = self.index_name, str(await index_meta_directory.absolute())
                    # NOTE: now we know we're using the cache and have created the cache
                    # key. And we know we're in asyncio.gather race condition risk land.
                    # All of the following operations are *synchronous* so we are not
                    # giving the opportunity for an await to switch to another parallel
                    # version of this code. Otherwise, we risk counts being incorrect
                    # due to race conditions
                    if key not in _OPENED_INDEX_CACHE:  # open a new Index
                        self._index = Index.open(path=str(index_meta_directory))
                        prev_count: int = 0
                    else:  # reuse Index
                        self._index, prev_count = _OPENED_INDEX_CACHE[key]
                    _OPENED_INDEX_CACHE[key] = self._index, prev_count + 1
            else:
                # NOTE: this creates the above meta.json file
                self._index = Index(self.schema, path=str(index_meta_directory))
        return self._index

    def __del__(self) -> None:
        index_meta_directory = (
            pathlib.Path(self._index_directory) / self.index_name / "index"
        )
        key = self.index_name, str(index_meta_directory.absolute())
        if key in _OPENED_INDEX_CACHE:
            index, count = _OPENED_INDEX_CACHE[key]
            _OPENED_INDEX_CACHE[key] = index, count - 1

    @property
    async def searcher(self) -> Searcher:
        if not self._searcher:
            index = await self.index
            index.reload()
            self._searcher = index.searcher()
        return self._searcher

    @contextlib.asynccontextmanager  # ty: ignore[deprecated]
    async def writer(self, reset: bool = False) -> AsyncIterator[IndexWriter]:
        if not self._writer:
            index = await self.index
            self._writer = index.writer()
        yield self._writer
        if reset:
            self._writer = None

    @property
    async def count(self) -> int:
        return (await self.searcher).num_docs

    @property
    async def index_files(self) -> dict[str, str]:
        if self._index_files:
            return self._index_files
        file_index_path = await self.file_index_filename
        if await file_index_path.exists():
            async with await anyio.open_file(file_index_path, "rb") as f:
                content = await f.read()
                try:
                    self._index_files = _load_index_files_mapping(
                        content,
                        file_index_path,
                        allow_unsafe_pickle=self.allow_unsafe_pickle,
                    )
                except UnsafePickleError:
                    if self.storage != SearchDocumentStorage.JSON_MODEL_DUMP:
                        logger.exception(
                            f"Failed to load index file {file_index_path}."
                        )
                        raise
                    logger.warning(
                        f"Legacy pickled index file {file_index_path} cannot be loaded"
                        " with allow_unsafe_pickle=False; reconstructing mapping from"
                        " Tantivy index and JSON documents."
                    )
                    self._index_files = await self._rebuild_json_index_files(
                        file_index_path
                    )
                except Exception:
                    logger.exception(f"Failed to load index file {file_index_path}.")
                    raise
        return self._index_files

    async def _rebuild_json_index_files(
        self, file_index_path: anyio.Path
    ) -> dict[str, str]:
        rebuilt: dict[str, str] = {}
        index_meta_dir = await self.index_filename
        if await (index_meta_dir / "meta.json").exists():
            searcher = await self.searcher
            if searcher.num_docs > 0:
                docs_index_dir = await self.docs_index_directory
                ext = self.storage.extension()
                hits = searcher.search(Query.all_query(), limit=searcher.num_docs).hits
                for _, addr in hits:
                    doc = searcher.doc(addr)
                    locs = doc["file_location"]
                    bodies = doc["body"]
                    if not locs or not bodies:
                        continue
                    fh = self.filehash(bodies[0])
                    if await (docs_index_dir / f"{fh}.{ext}").exists():
                        rebuilt[locs[0]] = fh
        try:
            async with await anyio.open_file(file_index_path, "wb") as f:
                await f.write(zlib.compress(json.dumps(rebuilt).encode("utf-8")))
        except OSError as exc:
            logger.debug(
                f"Could not persist reconstructed index mapping to {file_index_path}: {exc}"
            )
        return rebuilt

    @staticmethod
    def filehash(body: str) -> str:
        return hexdigest(body)

    async def filecheck(self, filename: str, body_filehash: str | None = None) -> bool:
        """Check if this index contains the filename and if the body's filehash matches."""
        index_files = await self.index_files
        return bool(
            index_files.get(filename)
            and (body_filehash is None or index_files[filename] == body_filehash)
        )

    async def mark_failed_document(self, path: str | os.PathLike) -> None:
        (await self.index_files)[str(path)] = FAILED_DOCUMENT_ADD_ID
        self.changed = True

    async def add_document(
        self,
        index_doc: dict[str, Any],  # TODO: rename to something more intuitive
        document: Any | None = None,
        lock_acquisition_max_retries: int = 1000,
    ) -> None:
        """
        Add the input document to this index.

        Args:
            index_doc: "Document" (thinking types.Doc) of metadata such as 'title' to
                use in the index.
            document: Document to store according to the specified storage method.
            lock_acquisition_max_retries: Amount of retries to acquire a file lock. A
                large default of 1000 is used because lock acquisition can take a while.
        """

        @retry(
            stop=stop_after_attempt(lock_acquisition_max_retries),
            wait=wait_random_exponential(multiplier=0.25, max=60),
            retry=retry_if_exception_type(AsyncRetryError),
        )
        async def _add_document() -> None:
            body_filehash = self.filehash(index_doc["body"])
            if not await self.filecheck(index_doc["file_location"], body_filehash):
                try:
                    async with self.writer() as writer:
                        # Let caller handle commit to allow for batching
                        writer.add_document(Document.from_dict(index_doc))

                    (await self.index_files)[index_doc["file_location"]] = body_filehash

                    if document:
                        docs_index_dir = await self.docs_index_directory
                        async with await anyio.open_file(
                            docs_index_dir
                            / f"{body_filehash}.{self.storage.extension()}",
                            "wb",
                        ) as f:
                            await f.write(self.storage.write_to_string(document))

                    self.changed = True
                except ValueError as e:
                    if "Failed to acquire Lockfile: LockBusy." in str(e):
                        raise AsyncRetryError("Failed to acquire lock.") from e
                    raise

        try:
            await _add_document()  # If this runs, we succeeded
        except RetryError:
            logger.exception(
                f"Failed to add document to {index_doc['file_location']}"
                f" within {lock_acquisition_max_retries} attempts."
            )
            raise

    @retry(
        stop=stop_after_attempt(1000),
        wait=wait_random_exponential(multiplier=0.25, max=60),
        retry=retry_if_exception_type(AsyncRetryError),
        reraise=True,
    )
    async def delete_document(self, file_location: str) -> None:
        try:
            async with self.writer() as writer:
                writer.delete_documents("file_location", file_location)
            await self.save_index()
        except ValueError as e:
            if "Failed to acquire Lockfile: LockBusy." in str(e):
                raise AsyncRetryError("Failed to acquire lock") from e
            raise

    async def remove_from_index(self, file_location: str) -> None:
        index_files = await self.index_files
        if index_files.get(file_location):
            await self.delete_document(file_location)
            filehash = index_files.pop(file_location)
            if filehash not in index_files.values():
                docs_index_dir = await self.docs_index_directory
                # TODO: since the directory is part of the filehash these
                # are always missing. Unsure of how to get around this.
                for storage_mode in dict.fromkeys(
                    (
                        self.storage,
                        SearchDocumentStorage.JSON_DOCS_COMPRESSED,
                        SearchDocumentStorage.PICKLE_COMPRESSED,
                        SearchDocumentStorage.PICKLE_UNCOMPRESSED,
                        SearchDocumentStorage.JSON_MODEL_DUMP,
                    )
                ):
                    await (
                        docs_index_dir / f"{filehash}.{storage_mode.extension()}"
                    ).unlink(missing_ok=True)

            self.changed = True

    @retry(
        stop=stop_after_attempt(1000),
        wait=wait_random_exponential(multiplier=0.25, max=60),
        retry=retry_if_exception_type(AsyncRetryError),
        reraise=True,
    )
    async def save_index(self) -> None:
        try:
            async with self.writer(reset=True) as writer:
                writer.commit()
                writer.wait_merging_threads()
        except ValueError as e:
            if "Failed to acquire Lockfile: LockBusy." in str(e):
                raise AsyncRetryError("Failed to acquire lock") from e
            raise
        file_index_path = await self.file_index_filename
        async with await anyio.open_file(file_index_path, "wb") as f:
            await f.write(
                zlib.compress(json.dumps(await self.index_files).encode("utf-8"))
            )
        self.changed = False

    async def get_saved_object(
        self, file_location: str, keep_filenames: bool = False
    ) -> Any | tuple[Any, str] | None:
        filehash = (await self.index_files).get(file_location)
        if filehash:
            docs_index_dir = await self.docs_index_directory
            doc_storage = self.storage
            doc_path = docs_index_dir / f"{filehash}.{doc_storage.extension()}"
            if not await doc_path.exists():
                for fallback_storage in (
                    SearchDocumentStorage.JSON_DOCS_COMPRESSED,
                    SearchDocumentStorage.PICKLE_COMPRESSED,
                    SearchDocumentStorage.PICKLE_UNCOMPRESSED,
                    SearchDocumentStorage.JSON_MODEL_DUMP,
                ):
                    if fallback_storage == self.storage:
                        continue
                    candidate = (
                        docs_index_dir / f"{filehash}.{fallback_storage.extension()}"
                    )
                    if await candidate.exists():
                        doc_storage = fallback_storage
                        doc_path = candidate
                        break
            async with await anyio.open_file(doc_path, "rb") as f:
                content = await f.read()
                obj = doc_storage.read_from_string(
                    content, allow_unsafe_pickle=self.allow_unsafe_pickle
                )
                if keep_filenames:
                    return obj, file_location
                return obj
        return None

    # Remove these characters, SEE: https://regex101.com/r/DoLMoa/3
    CLEAN_QUERY_REGEX: ClassVar[re.Pattern] = re.compile(r'[*\[\]:(){}~^><+"\\]')

    async def query(
        self,
        query: str,
        top_n: int = 10,
        offset: int = 0,
        min_score: float = 0.0,
        keep_filenames: bool = False,
        field_subset: list[str] | None = None,
    ) -> list[Any]:
        query_fields = list(field_subset or self.fields)
        searcher = await self.searcher
        index = await self.index
        cleaned_query = self.CLEAN_QUERY_REGEX.sub("", query)
        try:
            parsed_query = index.parse_query(cleaned_query, query_fields)
        except ValueError:  # Rejected by tantivy
            # Retry with more aggressive cleaning
            parsed_query = index.parse_query(
                clean_possessives(cleaned_query), query_fields
            )
        addresses = [
            s[1]
            for s in searcher.search(parsed_query, top_n, offset=offset).hits
            if s[0] > min_score
        ]
        search_index_docs = [searcher.doc(address) for address in addresses]
        return [
            result
            for result in [
                await self.get_saved_object(
                    doc["file_location"][0], keep_filenames=keep_filenames
                )
                for doc in search_index_docs
            ]
            if result is not None
        ]


def fetch_kwargs_from_manifest(
    file_location: str, manifest: dict[str, Any], manifest_fallback_location: str
) -> dict[str, Any]:
    manifest_entry: dict[str, Any] | None = manifest.get(file_location) or manifest.get(
        manifest_fallback_location
    )
    if manifest_entry:
        return DocDetails(**manifest_entry).model_dump()
    return {}


async def maybe_get_manifest(
    filename: anyio.Path | None = None,
) -> dict[str, dict[str, Any]]:
    if not filename:
        return {}
    if filename.suffix == ".csv":
        try:
            async with await anyio.open_file(filename, mode="r") as file:
                content = await file.read()
            reader_kwargs: dict[str, Any] = {}
            if sys.version_info >= (3, 12):  # Unlocks `bool | None` fields
                reader_kwargs["quoting"] = csv.QUOTE_NOTNULL
            file_loc_to_records = {
                str(r.get("file_location")): r
                for r in csv.DictReader(content.splitlines(), **reader_kwargs)
                if r.get("file_location")
            }
            if not file_loc_to_records:
                raise ValueError(  # noqa: TRY301
                    "No mapping of file location to details extracted from manifest"
                    f" file {filename}."
                )
            logger.debug(
                f"Found manifest file at {filename}, read"
                f" {len(file_loc_to_records)} records from it, which maps to"
                f" {len(file_loc_to_records)} locations."
            )
        except FileNotFoundError:
            logger.warning(f"Manifest file at {filename} could not be found.")
        except Exception:
            logger.exception(f"Error reading manifest file {filename}.")
        else:
            return file_loc_to_records
    else:
        logger.error(f"Invalid manifest file type: {filename.suffix}")

    return {}


FAILED_DOCUMENT_ADD_ID = "ERROR"


async def process_file(
    rel_file_path: anyio.Path,
    search_index: SearchIndex,
    manifest: dict[str, Any],
    semaphore: anyio.Semaphore,
    settings: Settings,
    processed_counter: Counter[str],
    progress_bar_update: Callable[[], Any] | None = None,
) -> None:

    abs_file_path = (
        pathlib.Path(settings.agent.index.paper_directory).absolute()  # noqa: ASYNC240
        / rel_file_path
    )
    fallback_title = rel_file_path.name
    if settings.agent.index.use_absolute_paper_directory:
        file_location = str(abs_file_path)
        manifest_fallback_location = str(rel_file_path)
    else:
        file_location = str(rel_file_path)
        manifest_fallback_location = str(abs_file_path)

    async with semaphore:
        if not await search_index.filecheck(filename=file_location):
            logger.info(f"New file to index: {file_location}...")

            kwargs = fetch_kwargs_from_manifest(
                file_location, manifest, manifest_fallback_location
            )

            tmp_docs = Docs()
            try:
                await tmp_docs.aadd(
                    path=abs_file_path,
                    fields=["title", "author", "journal", "year"],
                    settings=settings,
                    # NOTE if file_location is None in the manifest,
                    # we want to preserve that
                    file_location=kwargs.pop("file_location", file_location),
                    **kwargs,
                )
            except Exception as e:
                # We handle any exception here because we want to save_index so we
                # 1. can resume the build without rebuilding this file if a separate
                # process_file invocation leads to a segfault or crash.
                # 2. don't have deadlock issues after.
                logger.exception(
                    f"Error parsing {file_location}, skipping index for this file."
                )
                await search_index.mark_failed_document(file_location)
                await search_index.save_index()
                if progress_bar_update:
                    progress_bar_update()

                if not isinstance(e, ValueError | ImpossibleParsingError):
                    # ImpossibleParsingError: parsing failure, don't retry
                    # ValueError: TODOC
                    raise
                return

            this_doc = next(iter(tmp_docs.docs.values()))

            if isinstance(this_doc, DocDetails):
                title = this_doc.title or fallback_title
                year = this_doc.year or "Unknown year"
            else:
                title, year = fallback_title, "Unknown year"

            await search_index.add_document(
                {
                    "title": title,
                    "year": year,
                    "file_location": file_location,
                    "body": "".join(t.text for t in tmp_docs.texts),
                },
                document=tmp_docs,
            )

            processed_counter["batched_save_counter"] += 1
            if (
                processed_counter["batched_save_counter"]
                == settings.agent.index.batch_size
            ):
                await search_index.save_index()
                processed_counter["batched_save_counter"] = 0

            logger.info(f"Complete ({title}).")

        # Update progress bar for either a new or previously indexed file
        if progress_bar_update:
            progress_bar_update()


WARN_IF_INDEXING_MORE_THAN = 999


def _make_progress_bar_update(
    sync_index_w_directory: bool, total: int
) -> tuple[contextlib.AbstractContextManager, Callable[[], Any] | None]:
    # Disable should override enable
    env_var_disable = (
        os.environ.get("PQA_INDEX_DISABLE_PROGRESS_BAR", "").lower() in VAR_MATCH_LOOKUP
    )
    env_var_enable = (
        os.environ.get("PQA_INDEX_ENABLE_PROGRESS_BAR", "").lower() in VAR_MATCH_LOOKUP
    )
    try:
        # pylint: disable=used-before-assignment
        is_cli = is_running_under_cli()  # ty: ignore[unresolved-reference]
        # pylint: enable=used-before-assignment
    except NameError:  # Work around circular import
        from . import is_running_under_cli

        is_cli = is_running_under_cli()

    if sync_index_w_directory and not env_var_disable and (is_cli or env_var_enable):
        # Progress.get_default_columns with a few more
        progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TimeElapsedColumn(),
            MofNCompleteColumn(),
            TaskProgressColumn(),
            TimeRemainingColumn(),
        )
        task_id = progress.add_task("Indexing...", total=total)

        def progress_bar_update() -> None:
            progress.update(task_id, advance=1)

        return progress, progress_bar_update
    return contextlib.nullcontext(), None


async def _has_legacy_pickle_blobs(
    search_index: SearchIndex, index_files: dict[str, str]
) -> bool:
    if search_index.allow_unsafe_pickle or search_index.storage not in (
        SearchDocumentStorage.JSON_DOCS_COMPRESSED,
        SearchDocumentStorage.JSON_MODEL_DUMP,
    ):
        return False
    docs_dir = await search_index.docs_index_directory
    active_ext = search_index.storage.extension()
    for fh in set(index_files.values()):
        if fh == FAILED_DOCUMENT_ADD_ID:
            continue
        if await (docs_dir / f"{fh}.{active_ext}").exists():
            continue
        for legacy in (
            SearchDocumentStorage.PICKLE_COMPRESSED,
            SearchDocumentStorage.PICKLE_UNCOMPRESSED,
        ):
            if await (docs_dir / f"{fh}.{legacy.extension()}").exists():
                return True
    return False


async def _load_or_reset_index_files(
    search_index: SearchIndex, *, sync_with_paper_directory: bool
) -> dict[str, str]:
    """Load index files, resetting legacy pickled indexes when syncing."""
    try:
        index_files = await search_index.index_files
    except UnsafePickleError:
        if not sync_with_paper_directory:
            raise
    else:
        if not sync_with_paper_directory or not await _has_legacy_pickle_blobs(
            search_index, index_files
        ):
            return index_files
    logger.warning(
        f"Legacy pickled index {search_index.index_name} cannot be loaded with"
        " allow_unsafe_pickle=False; rebuilding index with JSON storage."
    )
    file_index_path = await search_index.file_index_filename
    await file_index_path.unlink(missing_ok=True)
    index_meta_directory = await search_index.index_filename
    _OPENED_INDEX_CACHE.pop(
        (search_index.index_name, str(await index_meta_directory.absolute())),
        None,
    )
    for directory in (
        index_meta_directory,
        await search_index.docs_index_directory,
    ):
        async for entry in directory.iterdir():
            if await entry.is_file():
                await entry.unlink()
    search_index._index = None
    search_index._searcher = None
    search_index._writer = None
    search_index._index_files = {}
    return search_index._index_files


async def get_directory_index(
    settings: MaybeSettings = None, build: bool = True
) -> SearchIndex:
    """
    Create a Tantivy index by reading from a directory of text files.

    This function only reads from the source directory, not edits or writes to it.

    Args:
        settings: Application settings.
        build: Opt-out flag (default is True) to read the contents of the source paper
            directory and if sync_index_w_directory is enabled also update the index.
    """
    _settings = get_settings(settings)
    index_settings = _settings.agent.index

    search_index = SearchIndex(
        fields=[*SearchIndex.REQUIRED_FIELDS, "title", "year"],
        index_name=index_settings.name or _settings.get_index_name(),
        index_directory=index_settings.index_directory,
    )
    # NOTE: if the index was not previously built, its index_files will be empty.
    # Otherwise, the index_files will not be empty
    if not build:
        if not await search_index.index_files:
            raise RuntimeError(
                f"Index {search_index.index_name} was empty, please rebuild it."
            )
        return search_index

    paper_directory = anyio.Path(index_settings.paper_directory)
    manifest = await maybe_get_manifest(
        filename=await index_settings.finalize_manifest_file()
    )
    valid_papers_rel_file_paths = [
        file.relative_to(paper_directory)
        async for file in (
            paper_directory.rglob("*")
            if index_settings.recurse_subdirectories
            else paper_directory.iterdir()
        )
        if index_settings.files_filter(file)
    ]
    if len(valid_papers_rel_file_paths) > WARN_IF_INDEXING_MORE_THAN:
        logger.warning(
            f"Indexing {len(valid_papers_rel_file_paths)} files into the index"
            f" {search_index.index_name}, may take a few minutes."
        )

    index_files = await _load_or_reset_index_files(
        search_index,
        sync_with_paper_directory=index_settings.sync_with_paper_directory,
    )

    index_unique_file_paths: set[str] = set(index_files.keys())
    if extra_index_files := (
        index_unique_file_paths - {str(f) for f in valid_papers_rel_file_paths}
    ):
        if index_settings.sync_with_paper_directory:
            for extra_file in extra_index_files:
                logger.warning(
                    f"[bold red]Removing {extra_file} from index.[/bold red]"
                )
                await search_index.remove_from_index(extra_file)
            logger.warning("[bold red]Files removed![/bold red]")
        else:
            logger.warning(
                f"[bold red]Indexed files {extra_index_files} are missing from paper"
                f" folder ({paper_directory}).[/bold red]"
            )

    semaphore = anyio.Semaphore(index_settings.concurrency)
    progress_bar, progress_bar_update_fn = _make_progress_bar_update(
        index_settings.sync_with_paper_directory, total=len(valid_papers_rel_file_paths)
    )
    with progress_bar:
        async with anyio.create_task_group() as tg:
            processed_counter: Counter[str] = Counter()
            for rel_file_path in valid_papers_rel_file_paths:
                if index_settings.sync_with_paper_directory:
                    tg.start_soon(
                        process_file,
                        rel_file_path,
                        search_index,
                        manifest,
                        semaphore,
                        _settings,
                        processed_counter,
                        progress_bar_update_fn,
                    )
                else:
                    logger.debug(
                        f"File {rel_file_path} found in paper directory"
                        f" {paper_directory}."
                    )

    if search_index.changed:
        await search_index.save_index()
    else:
        logger.debug("No changes to index.")

    return search_index
