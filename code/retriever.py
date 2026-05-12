"""
RAG retriever — indexes the support corpus into ChromaDB
and retrieves relevant documents for each ticket.
"""

import hashlib
import logging
import re
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions

from config import (
    CORPUS_DIRS, DATA_DIR, CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP, TOP_K_RESULTS,
)

logger = logging.getLogger(__name__)


class CorpusRetriever:
    """
    Indexes markdown support docs into ChromaDB and retrieves
    relevant chunks for a given query.
    """

    def __init__(self, force_reindex: bool = False):
        self.embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self.chroma_client = chromadb.PersistentClient(
            path=str(CHROMA_PERSIST_DIR)
        )
        self._collections = {}
        self._init_collections(force_reindex)

    def _init_collections(self, force_reindex: bool):
        """Initialize or load collections for each company corpus."""
        for company, corpus_dir in CORPUS_DIRS.items():
            collection_name = f"corpus_{company.lower().replace(' ', '_')}"

            if force_reindex:
                try:
                    self.chroma_client.delete_collection(collection_name)
                except Exception:
                    pass

            collection = self.chroma_client.get_or_create_collection(
                name=collection_name,
                embedding_function=self.embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )

            if collection.count() == 0:
                logger.info(f"Indexing corpus for {company} from {corpus_dir}...")
                self._index_corpus(collection, corpus_dir, company)
                logger.info(f"  → Indexed {collection.count()} chunks for {company}")
            else:
                logger.info(f"Loaded existing index for {company}: {collection.count()} chunks")

            self._collections[company] = collection

        # Also create an "all" collection pointer for cross-domain queries
        self._all_company_names = list(self._collections.keys())

    def _index_corpus(self, collection, corpus_dir: Path, company: str):
        """Read all markdown files, chunk them, and add to the collection."""
        md_files = list(corpus_dir.rglob("*.md"))
        if not md_files:
            logger.warning(f"No markdown files found in {corpus_dir}")
            return

        all_docs = []
        all_ids = []
        all_metadatas = []

        for md_file in md_files:
            try:
                content = md_file.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                logger.warning(f"Failed to read {md_file}: {e}")
                continue

            if not content.strip():
                continue

            # Extract relative path for metadata
            rel_path = str(md_file.relative_to(corpus_dir))

            # Extract title from first heading or filename
            title = self._extract_title(content, md_file.stem)

            # Chunk the document
            chunks = self._chunk_document(content)

            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) < 50:  # Skip tiny chunks
                    continue

                chunk_id = hashlib.md5(
                    f"{company}:{rel_path}:{i}".encode()
                ).hexdigest()

                all_docs.append(chunk)
                all_ids.append(chunk_id)
                all_metadatas.append({
                    "company": company,
                    "source_file": rel_path,
                    "title": title,
                    "chunk_index": i,
                })

        # Add in batches (ChromaDB has batch size limits)
        batch_size = 500
        for start in range(0, len(all_docs), batch_size):
            end = min(start + batch_size, len(all_docs))
            collection.add(
                documents=all_docs[start:end],
                ids=all_ids[start:end],
                metadatas=all_metadatas[start:end],
            )

    def _chunk_document(self, content: str) -> list[str]:
        """
        Split a markdown document into chunks.
        Strategy: split by headings first, then by size.
        """
        # Split by markdown headings (##, ###, etc.)
        sections = re.split(r'\n(?=#{1,4}\s)', content)
        chunks = []

        for section in sections:
            section = section.strip()
            if not section:
                continue

            if len(section) <= CHUNK_SIZE:
                chunks.append(section)
            else:
                # Further split large sections by paragraph
                paragraphs = section.split('\n\n')
                current_chunk = ""

                for para in paragraphs:
                    if len(current_chunk) + len(para) + 2 <= CHUNK_SIZE:
                        current_chunk += ("\n\n" if current_chunk else "") + para
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        # If a single paragraph is too large, split by sentences
                        if len(para) > CHUNK_SIZE:
                            sentences = re.split(r'(?<=[.!?])\s+', para)
                            current_chunk = ""
                            for sent in sentences:
                                if len(current_chunk) + len(sent) + 1 <= CHUNK_SIZE:
                                    current_chunk += (" " if current_chunk else "") + sent
                                else:
                                    if current_chunk:
                                        chunks.append(current_chunk)
                                    current_chunk = sent
                        else:
                            current_chunk = para

                if current_chunk:
                    chunks.append(current_chunk)

        return chunks

    @staticmethod
    def _extract_title(content: str, fallback: str) -> str:
        """Extract the first heading from markdown content."""
        match = re.search(r'^#\s+(.+)', content, re.MULTILINE)
        if match:
            return match.group(1).strip()
        return fallback.replace('-', ' ').replace('_', ' ').title()

    def retrieve(
        self,
        query: str,
        company: Optional[str] = None,
        top_k: int = TOP_K_RESULTS,
    ) -> list[dict]:
        """
        Retrieve the most relevant document chunks for a query.

        Args:
            query: The search query (ticket issue text).
            company: Filter by company. If None, searches all corpora.
            top_k: Number of results to return.

        Returns:
            List of dicts with keys: document, source_file, title, company, score.
        """
        results = []

        if company and company in self._collections:
            # Search only the company-specific collection
            collections_to_search = [(company, self._collections[company])]
        else:
            # Search all collections
            collections_to_search = list(self._collections.items())

        for comp_name, collection in collections_to_search:
            if collection.count() == 0:
                continue

            search_k = min(top_k, collection.count())
            try:
                search_results = collection.query(
                    query_texts=[query],
                    n_results=search_k,
                    include=["documents", "metadatas", "distances"],
                )
            except Exception as e:
                logger.warning(f"Search failed for {comp_name}: {e}")
                continue

            if search_results and search_results["documents"]:
                for doc, meta, dist in zip(
                    search_results["documents"][0],
                    search_results["metadatas"][0],
                    search_results["distances"][0],
                ):
                    results.append({
                        "document": doc,
                        "source_file": meta.get("source_file", ""),
                        "title": meta.get("title", ""),
                        "company": comp_name,
                        "score": 1 - dist,  # Convert distance to similarity
                    })

        # Sort by relevance score and return top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def format_retrieved_docs(self, docs: list[dict]) -> str:
        """Format retrieved documents into a string for the LLM prompt."""
        if not docs:
            return "No relevant documentation found."

        formatted = []
        for i, doc in enumerate(docs, 1):
            formatted.append(
                f"### Document {i} (Source: {doc['company']} — {doc['title']})\n"
                f"File: {doc['source_file']}\n"
                f"Relevance: {doc['score']:.2f}\n\n"
                f"{doc['document']}"
            )
        return "\n\n---\n\n".join(formatted)
