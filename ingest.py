"""ingest.py — lädt PDFs aus docs/ und synchronisiert den Chroma-Index."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import IntFlag, auto
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_SUFFIXES = {".pdf"}
DEFAULT_DOCS_DIR = Path("docs")
DEFAULT_DB_DIR = Path("db_chroma")
DEFAULT_MANIFEST = Path("manifest.json")
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"


class FileStateEnum(IntFlag):
    UNCHANGED = 0
    ADDED = auto()
    CHANGED = auto()
    REMOVED = auto()


@dataclass
class SyncReport:
    added_files: int = 0
    changed_files: int = 0
    removed_files: int = 0
    chunks_added: int = 0
    failed_files: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed_files


class Ingest:
    def __init__(
        self,
        embeddings_model: str = DEFAULT_EMBEDDING_MODEL,
        *,
        docs_dir: Path | str = DEFAULT_DOCS_DIR,
        db_dir: Path | str = DEFAULT_DB_DIR,
        manifest_path: Path | str = DEFAULT_MANIFEST,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        batch_size: int = 64,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap muss kleiner als chunk_size sein")
        if batch_size <= 0:
            raise ValueError("batch_size muss positiv sein")

        self.docs_dir = Path(docs_dir)
        self.db_dir = Path(db_dir)
        self.manifest_path = Path(manifest_path)
        self.batch_size = batch_size
        self.chunks: list[Document] = []
        self.embeddings = OllamaEmbeddings(model=embeddings_model)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    @staticmethod
    def file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    def scan_files(self) -> dict[str, str]:
        if not self.docs_dir.is_dir():
            raise FileNotFoundError(
                f"Dokumentenordner nicht gefunden: {self.docs_dir}"
            )
        return {
            path.as_posix(): self.file_hash(path)
            for path in sorted(self.docs_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        }

    def _read_manifest(self) -> dict[str, str] | None:
        if not self.manifest_path.exists():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Manifest enthält kein JSON-Objekt")
            return {str(key): str(value) for key, value in data.items()}
        except (OSError, ValueError) as exc:
            print(f"Warnung: Manifest unlesbar ({exc}) – Index wird neu aufgebaut.")
            return None

    def _write_manifest(self, manifest: dict[str, str]) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.manifest_path.with_suffix(self.manifest_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        tmp_path.replace(self.manifest_path)

    @staticmethod
    def _classify(
        old: dict[str, str], new: dict[str, str]
    ) -> dict[str, FileStateEnum]:
        states: dict[str, FileStateEnum] = {}
        for key, digest in new.items():
            if key not in old:
                states[key] = FileStateEnum.ADDED
            elif old[key] != digest:
                states[key] = FileStateEnum.CHANGED
            else:
                states[key] = FileStateEnum.UNCHANGED
        for key in old.keys() - new.keys():
            states[key] = FileStateEnum.REMOVED
        return states

    def detect_changes(self) -> dict[str, FileStateEnum]:
        old = self._read_manifest() or {}
        return self._classify(old, self.scan_files())

    def _split_file(self, key: str) -> list[Document]:
        pages = PyPDFLoader(key).load()
        docs = self.splitter.split_documents(pages)
        for index, doc in enumerate(docs):
            doc.metadata["source"] = key
            doc.metadata["chunk"] = index
        print(f"{Path(key).name}: {len(pages)} Seiten, {len(docs)} Chunks")
        return docs

    def chunking(self, paths: Iterable[str] | None = None) -> list[Document]:
        keys = list(paths) if paths is not None else list(self.scan_files())
        self.chunks = [doc for key in keys for doc in self._split_file(key)]
        return self.chunks

    def _open_db(self) -> Chroma:
        self.db_dir.mkdir(parents=True, exist_ok=True)
        return Chroma(
            persist_directory=str(self.db_dir),
            embedding_function=self.embeddings,
        )

    @staticmethod
    def _delete_source(db: Chroma, key: str) -> None:
        existing = db.get(where={"source": key}).get("ids") or []
        if existing:
            db.delete(ids=existing)

    def _add_documents(self, db: Chroma, docs: list[Document]) -> int:
        stored = 0
        for start in range(0, len(docs), self.batch_size):
            batch = docs[start : start + self.batch_size]
            db.add_documents(batch)
            stored += len(batch)
        return stored

    def sync(self, force: bool = False) -> SyncReport:
        if not self.docs_dir.is_dir():
            raise FileNotFoundError(
                f"Dokumentenordner nicht gefunden: {self.docs_dir}"
            )

        files = self.scan_files()
        old_manifest = None if force else self._read_manifest()
        rebuild = old_manifest is None
        db: Chroma | None = None

        if rebuild:
            changes = {key: FileStateEnum.ADDED for key in files}
        else:
            changes = {
                key: state
                for key, state in self._classify(old_manifest or {}, files).items()
                if state != FileStateEnum.UNCHANGED
            }
            if files:
                db = self._open_db()
                if db._collection.count() == 0:
                    rebuild = True
                    changes = {key: FileStateEnum.ADDED for key in files}
                    print("Vektor-Store leer – Index wird neu aufgebaut.")

        if not changes and not rebuild:
            print("Index ist aktuell – nichts zu tun.")
            return SyncReport()

        removed = [k for k, s in changes.items() if s == FileStateEnum.REMOVED]
        to_add = [
            k
            for k, s in changes.items()
            if s in (FileStateEnum.ADDED, FileStateEnum.CHANGED)
        ]

        if rebuild and (files or self.db_dir.exists()):
            db = db or self._open_db()
            db.reset_collection()
            print(f"Index '{self.db_dir}' wird vollständig neu aufgebaut.")

        if (removed or to_add) and db is None:
            db = self._open_db()

        for key in removed:
            self._delete_source(db, key)

        manifest = {} if rebuild else dict(old_manifest or {})
        for key in removed:
            manifest.pop(key, None)

        report = SyncReport(
            added_files=sum(
                1 for k in to_add if changes[k] == FileStateEnum.ADDED
            ),
            changed_files=sum(
                1 for k in to_add if changes[k] == FileStateEnum.CHANGED
            ),
            removed_files=len(removed),
        )

        for key in to_add:
            try:
                docs = self._split_file(key)
            except Exception as exc:
                print(f"Warnung: {key} konnte nicht geladen werden: {exc}")
                report.failed_files.append(key)
                continue

            self._delete_source(db, key)
            report.chunks_added += self._add_documents(db, docs)
            manifest[key] = files[key]

        self._write_manifest(manifest)
        print(
            f"Fertig: {report.added_files} hinzugefügt, {report.changed_files} "
            f"geändert, {report.removed_files} entfernt, "
            f"{report.chunks_added} Chunks in '{self.db_dir}' gespeichert."
        )
        if report.failed_files:
            print(
                f"{len(report.failed_files)} Datei(en) fehlgeschlagen: "
                + ", ".join(report.failed_files)
            )
        return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="PDFs aus docs/ inkrementell in den Chroma-Index laden."
    )
    parser.add_argument(
        "--docs-dir", type=Path, default=DEFAULT_DOCS_DIR, help="Ordner mit PDFs"
    )
    parser.add_argument(
        "--db-dir", type=Path, default=DEFAULT_DB_DIR, help="Chroma-Persistenzordner"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Pfad zum Manifest (Datei-Hashes)",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Ollama-Embedding-Modell",
    )
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Index vollständig neu aufbauen (Manifest und Collection zurücksetzen)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ingest = Ingest(
        args.embedding_model,
        docs_dir=args.docs_dir,
        db_dir=args.db_dir,
        manifest_path=args.manifest,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        batch_size=args.batch_size,
    )
    try:
        report = ingest.sync(force=args.force)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Fehler: {exc}")
        return 1
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
