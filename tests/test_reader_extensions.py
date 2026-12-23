from pathlib import Path
from unittest.mock import Mock

import pytest

from paperqa.readers import read_doc
from paperqa.types import Doc, ParsedMetadata, ParsedText


@pytest.mark.offline
@pytest.mark.asyncio
async def test_mixed_case_pdf_extension(tmp_path: Path) -> None:
    path = tmp_path / "Report.PdF"
    path.write_bytes(b"%PDF-1.4\n")
    parser = Mock(
        return_value=ParsedText(
            content={"1": "Page one"},
            metadata=ParsedMetadata(parsing_libraries=["test"], total_parsed_text_length=8),
        )
    )
    doc = Doc(docname="Report", citation="Report", dockey="1")

    chunks = await read_doc(path, doc, parse_pdf=parser)

    parser.assert_called_once_with(path)
    assert [chunk.text for chunk in chunks] == ["Page one"]


@pytest.mark.offline
@pytest.mark.asyncio
@pytest.mark.parametrize(("suffix", "mime"), [(".JPG", "image/jpeg"), (".PnG", "image/png")])
async def test_mixed_case_image_extension(tmp_path: Path, suffix: str, mime: str) -> None:
    path = tmp_path / f"Photo{suffix}"
    path.write_bytes(b"image-bytes")
    doc = Doc(docname="Photo", citation="Photo", dockey="1")

    (chunk,) = await read_doc(path, doc)

    assert chunk.media[0].to_image_url().startswith(f"data:{mime};base64,")
