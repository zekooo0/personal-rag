from dataclasses import dataclass, field
from pathlib import Path
from pypdf import PdfReader


@dataclass
class Document:
    text: str
    metadata: dict = field(default_factory=dict)


def load_file(file_path: str | Path) -> list[Document]:
    """Load a single .md, .txt, or .pdf file with source metadata."""
    path = Path(file_path)
    documents: list[Document] = []
    suffix = path.suffix.lower()

    if suffix in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            documents.append(Document(text=text, metadata={"source": path.name, "page": 1}))
    elif suffix == ".pdf":
        reader = PdfReader(str(path))
        for page_num, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(Document(text=text, metadata={"source": path.name, "page": page_num}))

    return documents


def load_documents(data_dir: str | Path) -> list[Document]:
    """Load .md, .txt, and .pdf files from a directory with source metadata."""
    data_path = Path(data_dir)
    documents: list[Document] = []

    for file_path in sorted(data_path.rglob("*")):
        if not file_path.is_file():
            continue
        documents.extend(load_file(file_path))

    return documents
