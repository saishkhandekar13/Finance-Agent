import requests
import hashlib
from io import BytesIO
from pypdf import PdfReader
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import re


def download_pdf(url: str) -> bytes:
    """Download a PDF from a URL."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    if not response.content.startswith(b"%PDF"):
        raise ValueError("The provided URL did not return a valid PDF.")

    return response.content


def extract_pdf_text(pdf_bytes: bytes) -> list[dict]:
    """Extract text page by page from a PDF."""
    reader = PdfReader(BytesIO(pdf_bytes))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            pages.append({
                "page": page_number,
                "content": text.strip()
            })

    if not pages:
        raise ValueError("No extractable text found in the PDF.")

    return pages


def load_pdf(url: str) -> list[dict]:
    """Download a PDF and extract its page-wise text."""
    pdf_bytes = download_pdf(url)
    return extract_pdf_text(pdf_bytes)


import re


def clean_page_text(text: str) -> str:
    """Clean extracted PDF text and remove recurring report navigation."""

    text = text.replace("\u00a0", " ")
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    cleaned_lines = []

    for line in lines:
        if (
            "Environmental Progress Report" in line
            and any(term in line for term in [
                "Introduction",
                "Contents",
                "Appendix",
                "Environmental Initiatives",
                "Engagement and Advocacy"
            ])
        ):
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)

def is_meaningful_chunk(text: str) -> bool:
    """Reject chunks containing only symbols or insignificant text."""

    words = re.findall(r"[A-Za-z0-9]+", text)

    if len(words) < 4:
        return False

    return True


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[dict]:
    """Create paragraph-aware chunks while preserving page metadata."""

    if chunk_size <= 0 or chunk_overlap < 0:
        raise ValueError("Invalid chunk size or overlap.")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    chunks = []

    def add_chunk(page_number, text):
        """Append only meaningful chunks."""
        text = text.strip()

        if text and is_meaningful_chunk(text):
            chunks.append({
                "page": page_number,
                "content": text
            })

    for page in pages:
        text = clean_page_text(page["content"])

        paragraphs = [
            p.strip()
            for p in re.split(r"\n\s*\n", text)
            if p.strip()
        ]

        current_chunk = []
        current_length = 0

        for paragraph in paragraphs:

            if len(paragraph) > chunk_size:
                if current_chunk:
                    add_chunk(
                        page["page"],
                        "\n\n".join(current_chunk)
                    )

                    current_chunk = []
                    current_length = 0

                sentences = re.split(r"(?<=[.!?])\s+", paragraph)
                sentence_group = []
                sentence_length = 0

                for sentence in sentences:
                    if (
                        sentence_group
                        and sentence_length + len(sentence) > chunk_size
                    ):
                        add_chunk(
                            page["page"],
                            " ".join(sentence_group)
                        )

                        sentence_group = []
                        sentence_length = 0

                    sentence_group.append(sentence)
                    sentence_length += len(sentence) + 1

                if sentence_group:
                    add_chunk(
                        page["page"],
                        " ".join(sentence_group)
                    )

                continue

            if current_length + len(paragraph) > chunk_size and current_chunk:
                add_chunk(
                    page["page"],
                    "\n\n".join(current_chunk)
                )

                overlap = []
                overlap_length = 0

                for previous in reversed(current_chunk):
                    if overlap_length + len(previous) > chunk_overlap:
                        break

                    overlap.insert(0, previous)
                    overlap_length += len(previous)

                current_chunk = overlap
                current_length = overlap_length

            current_chunk.append(paragraph)
            current_length += len(paragraph)

        if current_chunk:
            add_chunk(
                page["page"],
                "\n\n".join(current_chunk)
            )

    return chunks


from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Generate embeddings using the original notebook model."""

    def __init__(self):
        self.model = SentenceTransformer(
            "sentence-transformers/paraphrase-MiniLM-L6-v2"
        )
        self.dimensions = 384

        print("Embedding model initialized successfully!")

    def get_embedding(self, text):
        """Generate embeddings for one string or multiple strings."""
        return self.model.encode(text).tolist()

    def get_embedding_and_usage(self, text):
        """Generate embeddings and return approximate token usage."""
        embeddings = self.get_embedding(text)

        if isinstance(text, str):
            total_tokens = len(text.split())
        else:
            total_tokens = sum(len(item.split()) for item in text)

        usage = {
            "prompt_tokens": total_tokens,
            "total_tokens": total_tokens
        }

        return embeddings, usage


# vector database class

import os
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from dotenv import load_dotenv
from pathlib import Path


class VectorStore:
    """PostgreSQL + pgvector storage and similarity search."""

    def __init__(self, table_name: str = "documents"):
        load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

        if not table_name.isidentifier():
            raise ValueError("Invalid table name")

        self.table_name = table_name

        self.connection_params = {
            "host": os.getenv("DB_HOST"),
            "port": os.getenv("DB_PORT"),
            "dbname": os.getenv("DB_NAME"),
            "user": os.getenv("DB_USER"),
            "password": os.getenv("DB_PASSWORD")
        }

        self._initialize_table()

    def _get_connection(self):
        conn = psycopg.connect(**self.connection_params)
        register_vector(conn)
        return conn

    def _initialize_table(self):
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS {self.table_name} (
                        id BIGSERIAL PRIMARY KEY,
                        content TEXT NOT NULL,
                        embedding VECTOR(384) NOT NULL,
                        metadata JSONB DEFAULT '{{}}'::jsonb,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    )
                """)

    def add_documents(
        self,
        chunks: list[dict],
        embedder: EmbeddingModel,
        document_hash: str | None = None,
        page_count: int | None = None,
    ):
        """Generate embeddings and insert document chunks."""

        texts = [chunk["content"] for chunk in chunks]
        embeddings = embedder.get_embedding(texts)

        records = [
            (
                chunk["content"],
                embedding,
                Jsonb({
                    "page": chunk["page"],
                    "source": chunk.get("source", ""),
                    "document_hash": document_hash,
                    "page_count": page_count,
                })
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    f"""
                    INSERT INTO {self.table_name}
                        (content, embedding, metadata)
                    VALUES (%s, %s, %s)
                    """,
                    records
                )

        print(f"Successfully stored {len(records)} document chunks.")

    def similarity_search(self, query: str, embedder: EmbeddingModel, k: int = 5):
        """Retrieve the most relevant document chunks using cosine distance."""

        query_embedding = embedder.get_embedding(query)

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT content, metadata,
                           1 - (embedding <=> %s::vector) AS similarity
                    FROM {self.table_name}
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (query_embedding, query_embedding, k)
                )

                rows = cur.fetchall()

        return [
            {
                "content": row[0],
                "metadata": row[1],
                "similarity": float(row[2])
            }
            for row in rows
        ]

    
    
    
    
    
    def hybrid_search(
        self,
        search_queries: list[str],
        phrase_queries: list[str],
        embedder: EmbeddingModel,
        source: str,
        k: int = 5,
        candidate_limit: int = 10,
        rrf_constant: int = 60,
        vector_weight: float = 1.0,
        keyword_weight: float = 1.0
    ):
        """Combine vector, keyword and phrase search using weighted RRF."""

        if k <= 0 or candidate_limit <= 0 or rrf_constant <= 0:
            raise ValueError("Search limits and RRF constant must be positive.")

        # 1. Validate and deduplicate search queries
        search_queries = list(dict.fromkeys(
            query.strip() for query in search_queries if query.strip()
        ))

        phrase_queries = list(dict.fromkeys(
            phrase.strip() for phrase in phrase_queries if phrase.strip()
        ))

        if not search_queries:
            raise ValueError("At least one valid search query is required.")

        fused_results = {}

        if not source or not source.strip():
            raise ValueError("A valid document source is required.")

        def add_results(rows, rank_type, weight):
            for rank, row in enumerate(rows, start=1):
                doc_id, content, metadata = row

                if doc_id not in fused_results:
                    fused_results[doc_id] = {
                        "id": doc_id,
                        "content": content,
                        "metadata": metadata,
                        "vector_rank": None,
                        "keyword_rank": None,
                        "phrase_rank": None,
                        "rrf_score": 0.0,
                        "vector_score": 0.0,
                        "keyword_score": 0.0,
                        "phrase_score": 0.0
                    }

                result = fused_results[doc_id]

                # Preserve the best rank for each retrieval method
                current_rank = result[rank_type]

                if current_rank is None or rank < current_rank:
                    result[rank_type] = rank

                contribution = weight / (rrf_constant + rank)
                result["rrf_score"] += contribution
                result[f"{rank_type.replace('_rank', '')}_score"] += contribution

        # 2. Run vector and full-text retrieval
        with self._get_connection() as conn:
            with conn.cursor() as cur:

                for search_query in search_queries:

                    # Vector search
                    query_embedding = embedder.get_embedding(search_query)

                    cur.execute(
                        f"""
                        SELECT id, content, metadata
                        FROM {self.table_name}
                        WHERE metadata->>'source' = %s
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                        """,
                        (source, query_embedding, candidate_limit)
                    )

                    add_results(
                        cur.fetchall(),
                        "vector_rank",
                        vector_weight
                    )

                    # Full-text search
                    # Full-text search using OR-based matching
                    cur.execute(
                        f"""
                        SELECT
                            id,
                            content,
                            metadata
                        FROM {self.table_name}
                        WHERE metadata->>'source' = %s
                            AND to_tsvector('english', content)
                                @@ websearch_to_tsquery(
                                    'english',
                                    %s
                                )
                        ORDER BY
                            ts_rank(
                                to_tsvector('english', content),
                                websearch_to_tsquery('english', %s)
                            ) DESC,
                            id
                        LIMIT %s
                        """,
                        (
                            source,
                            " OR ".join(re.findall(r"\w+", search_query)),
                            " OR ".join(re.findall(r"\w+", search_query)),
                            candidate_limit
                        )
                    )

                    add_results(
                        cur.fetchall(),
                        "keyword_rank",
                        keyword_weight
                    )

                # 3. Run exact phrase search separately
                for phrase in phrase_queries:

                    cur.execute(
                        f"""
                        SELECT id, content, metadata
                        FROM {self.table_name}
                        WHERE metadata->>'source' = %s
                            AND position(lower(%s) IN lower(content)) > 0
                        ORDER BY
                            position(lower(%s) IN lower(content)) ASC
                        LIMIT %s
                        """,
                        (source, phrase, phrase, candidate_limit)
                    )

                    add_results(
                        cur.fetchall(),
                        "phrase_rank",
                        2.0
                    )

        # 4. Normalize accumulated RRF scores
        query_count = len(search_queries)
        phrase_count = len(phrase_queries)

        total_query_count = query_count + phrase_count

        for result in fused_results.values():
            result["rrf_score"] /= total_query_count

        # 5. Sort final results
        results = sorted(fused_results.values(), key=lambda x: (-x["rrf_score"], x["id"]))

        return results[:k]


    def find_source_by_hash(self, document_hash: str) -> str | None:
        """Find an already indexed source with the same content hash."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT metadata->>'source'
                    FROM {self.table_name}
                    WHERE metadata->>'document_hash' = %s
                      AND metadata->>'source' IS NOT NULL
                    LIMIT 1
                    """,
                    (document_hash,),
                )
                row = cur.fetchone()
        return str(row[0]) if row and row[0] else None

    def get_document_info_by_hash(self, document_hash: str) -> dict:
        """Return the existing source metadata and chunk count for a document hash."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT
                        metadata->>'source',
                        COUNT(id),
                        MAX(CAST(metadata->>'page_count' AS INTEGER))
                    FROM {self.table_name}
                    WHERE metadata->>'document_hash' = %s
                      AND metadata->>'source' IS NOT NULL
                    GROUP BY metadata->>'source'
                    ORDER BY COUNT(id) DESC
                    LIMIT 1
                    """,
                    (document_hash,),
                )
                row = cur.fetchone()
        if not row:
            return {"source": None, "chunks": None, "pages": None}
        return {
            "source": str(row[0]),
            "chunks": int(row[1]),
            "pages": int(row[2]) if row[2] is not None else None,
        }

    def delete_by_source(self, source: str):
        """Delete existing chunks belonging to a specific PDF source."""

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    DELETE FROM {self.table_name}
                    WHERE metadata->>'source' = %s
                    """,
                    (source,)
                )

                deleted_count = cur.rowcount

        print(f"Deleted {deleted_count} existing chunks for this source.")
        return deleted_count

    def ingest_pdf(
        self,
        url: str,
        embedder: EmbeddingModel,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """Download, extract, chunk, embed and store a PDF."""

        print("Downloading PDF...")

        pdf_bytes = download_pdf(url)
        document_hash = hashlib.sha256(pdf_bytes).hexdigest()
        existing_source = self.find_source_by_hash(document_hash)
        if existing_source:
            existing_info = self.get_document_info_by_hash(document_hash)
            return {
                "pages": existing_info.get("pages"),
                "chunks": existing_info.get("chunks"),
                "source": existing_source,
                "document_hash": document_hash,
                "reused": True,
            }

        pages = extract_pdf_text(pdf_bytes)
        print(f"Extracted {len(pages)} pages.")

        chunks = chunk_pages(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        print(f"Generated {len(chunks)} chunks.")

        # Attach the source URL to each chunk
        for chunk in chunks:
            chunk["source"] = url

        # Replace only chunks belonging to this PDF
        self.delete_by_source(url)

        # Generate embeddings and store chunks
        self.add_documents(
            chunks,
            embedder,
            document_hash=document_hash,
            page_count=len(pages),
        )

        print("PDF ingestion completed successfully!")

        return {
            "pages": len(pages),
            "chunks": len(chunks),
            "source": url,
            "document_hash": document_hash,
            "reused": False,
        }

    def ingest_pdf_bytes(
        self,
        pdf_bytes: bytes,
        source: str,
        embedder: EmbeddingModel,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        """Extract, chunk, embed and store PDF bytes under a stable source identity."""

        if not pdf_bytes.startswith(b"%PDF"):
            raise ValueError("The supplied document is not a valid PDF.")

        document_hash = hashlib.sha256(pdf_bytes).hexdigest()
        existing_source = self.find_source_by_hash(document_hash)
        if existing_source:
            existing_info = self.get_document_info_by_hash(document_hash)
            return {
                "pages": existing_info.get("pages"),
                "chunks": existing_info.get("chunks"),
                "source": existing_source,
                "document_hash": document_hash,
                "reused": True,
            }

        pages = extract_pdf_text(pdf_bytes)
        chunks = chunk_pages(
            pages,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk in chunks:
            chunk["source"] = source

        self.delete_by_source(source)
        self.add_documents(
            chunks,
            embedder,
            document_hash=document_hash,
            page_count=len(pages),
        )

        return {
            "pages": len(pages),
            "chunks": len(chunks),
            "source": source,
            "document_hash": document_hash,
            "reused": False,
        }

    def ingest_pdf_file(
            self,
            file_path: str,
            embedder: EmbeddingModel,
            chunk_size: int = 1000,
            chunk_overlap: int = 200
        ):
            """Extract, chunk, embed and store a locally saved PDF."""

            pdf_path = Path(file_path)

            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF not found: {pdf_path}")

            if pdf_path.suffix.lower() != ".pdf":
                raise ValueError("The provided file must be a PDF.")

            source = str(pdf_path.resolve())

            print(f"Reading local PDF: {pdf_path.name}")

            pdf_bytes = pdf_path.read_bytes()

            if not pdf_bytes.startswith(b"%PDF"):
                raise ValueError("The selected file is not a valid PDF.")

            document_hash = hashlib.sha256(pdf_bytes).hexdigest()
            existing_source = self.find_source_by_hash(document_hash)
            if existing_source:
                existing_info = self.get_document_info_by_hash(document_hash)
                return {
                    "pages": existing_info.get("pages"),
                    "chunks": existing_info.get("chunks"),
                    "source": existing_source,
                    "document_hash": document_hash,
                    "reused": True,
                }

            pages = extract_pdf_text(pdf_bytes)
            print(f"Extracted {len(pages)} pages.")

            chunks = chunk_pages(
                pages,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )

            print(f"Generated {len(chunks)} chunks.")

            for chunk in chunks:
                chunk["source"] = source

            self.delete_by_source(source)
            self.add_documents(
                chunks,
                embedder,
                document_hash=document_hash,
                page_count=len(pages),
            )

            print("Local PDF ingestion completed successfully!")

            return {
                "pages": len(pages),
                "chunks": len(chunks),
                "source": source,
                "document_hash": document_hash,
                "reused": False,
            }

class RAGState(TypedDict):
    question: str
    search_queries: list[str]
    phrase_queries: list[str]
    initial_docs: list[dict]
    retrieved_docs: list[dict]
    answer: str


class RAGWorkflow:
    """LangGraph workflow for document question answering."""

    def __init__(self, vector_store, embedder, source: str):
        self.vector_store = vector_store
        self.embedder = embedder
        self.source = source

        load_dotenv(
            dotenv_path=Path(__file__).resolve().parent.parent / ".env"
        )

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError("GROQ_API_KEY not found in .env")

        self.llm = ChatGroq(
            model="openai/gpt-oss-120b",
            api_key=api_key,
            temperature=0.2
        )

        self.graph = self._build_graph()

    def rewrite_query(self, state: RAGState):
        original_query = state["question"].strip()

        response = self.llm.invoke([
            SystemMessage(content="""
            You are an expert query generation assistant for document retrieval.

            Generate complementary search queries and short search phrases
            for retrieving relevant information from an uploaded document.

            Return exactly two sections:

            SEARCH QUERIES:
            1. One conceptual query describing the information requested.
            2. One evidence-focused query targeting relevant facts, metrics,
            achievements, results, or outcomes.
            3. One terminology-focused query using important subject concepts
            and alternative terminology.

            SEARCH PHRASES:
            1. Three to five concise phrases that could appear in the document.

            Requirements:
            - Preserve the user's original intent.
            - Use descriptive and information-rich search terms.
            - Avoid generic queries such as "main points of the report".
            - Do not assume the document's subject.
            - Avoid repeating the same terms across every query.
            - Do not invent specific entities, figures, or facts.
            - Keep phrases concise and suitable for exact phrase matching.
            - Return only the two sections in the specified format.
            """),
            HumanMessage(content=f"Original question: {original_query}")
        ])

        search_queries = [original_query]
        phrase_queries = []

        current_section = None

        for line in response.content.splitlines():
            line = line.strip()

            if not line:
                continue

            normalized_line = line.upper().replace("*", "").replace(":", "").strip()

            if normalized_line == "SEARCH QUERIES":
                current_section = "queries"
                continue

            if normalized_line == "SEARCH PHRASES":
                current_section = "phrases"
                continue

            cleaned_line = line.lstrip("-•0123456789. ").strip()
            cleaned_line = cleaned_line.replace("\u202f", " ").replace("\u00a0", " ")
            cleaned_line = cleaned_line.strip()

            if not cleaned_line:
                continue

            if current_section == "queries":
                search_queries.append(cleaned_line)

            elif current_section == "phrases":
                phrase_queries.append(cleaned_line)

        search_queries = list(dict.fromkeys(search_queries))
        phrase_queries = list(dict.fromkeys(phrase_queries))

        return {
            "search_queries": search_queries,
            "phrase_queries": phrase_queries
        }

    def initial_retrieval(self, state: RAGState):
        initial_docs = self.vector_store.hybrid_search(
            search_queries=state["search_queries"],
            phrase_queries=[],
            embedder=self.embedder,
            source=self.source,
            k=15,
            candidate_limit=30
        )

        return {"initial_docs": initial_docs}

    def generate_document_phrases(self, state: RAGState):
        documents = state["initial_docs"]

        context = "\n\n".join(
            doc["content"] for doc in documents
        )

        response = self.llm.invoke([
            SystemMessage(content="""
    You are an expert document retrieval assistant.

    Your task is to identify phrases from the supplied document
    that are most useful for answering the user's question.

    Follow these rules:

    1. Select phrases that directly relate to the user's question.
    2. Prefer section headings, major topics, achievements,
    findings, outcomes, and important concepts.
    3. Use wording that appears in the supplied document.
    4. Avoid technical appendix entries, table labels,
    measurement units, and unrelated details.
    5. Do not invent phrases or headings.
    6. Generate 5 to 8 concise phrases.
    7. Each phrase should contain 2 to 6 words.
    8. Return only a numbered list of phrases.

    Prioritize relevance to the question over the number of phrases.
    """),
            HumanMessage(content=f"""
    User question:
    {state["question"]}

    Retrieved document content:
    {context}
    """)
        ])

        phrase_queries = []

        for line in response.content.splitlines():
            cleaned_line = line.strip()
            cleaned_line = cleaned_line.lstrip("-•0123456789. ").strip()
            cleaned_line = cleaned_line.strip('"\'“”')

            if cleaned_line:
                phrase_queries.append(cleaned_line)

        phrase_queries = list(dict.fromkeys(phrase_queries))

        return {"phrase_queries": phrase_queries[:8]}

    def retrieve_documents(self, state: RAGState):
        retrieved_docs = self.vector_store.hybrid_search(
            search_queries=[state["question"]],
            phrase_queries=[],
            embedder=self.embedder,
            source=self.source,
            k=10,
            candidate_limit=20
        )
        return {"retrieved_docs": retrieved_docs}

    
    def generate_answer(self, state: RAGState):
        """Generate a grounded answer with chunk and page citations."""

        context_parts = []

        for doc in state["retrieved_docs"]:
            metadata = doc.get("metadata") or {}
            chunk_id = doc.get("id", "unknown")
            page = metadata.get("page", "unknown")

            context_parts.append(
                f"[Chunk {chunk_id} | Page {page}]\n"
                f"{doc['content']}"
            )

        context = "\n\n".join(context_parts)

        response = self.llm.invoke([
            SystemMessage(content=(
                "You are a financial document analysis assistant. "
                "Answer using ONLY the provided document context. "
                "Do not introduce outside information or fabricate facts. "
                "If the context does not contain enough information, "
                "clearly state that the document does not provide "
                "enough information. "
                "Cite every factual paragraph or bullet using the "
                "provided chunk ID and page number, in this format: "
                "[Chunk 1234, p. 12]. "
                "Use only chunk IDs and page numbers present in the context. "
                "Do not invent citations. "
                "If multiple chunks support a claim, cite all relevant chunks."
            )),
            HumanMessage(content=f"""
                Document context:

                {context}

                Question: {state["question"]}

                Provide a clear, detailed answer based ONLY on the context.
                Include citations for factual claims.
                """)
        ])

        return {"answer": response.content}


    def _build_graph(self):
        workflow = StateGraph(RAGState)

        #workflow.add_node("rewrite_query", self.rewrite_query)
        workflow.add_node("retrieve_documents", self.retrieve_documents)
        workflow.add_node("generate_answer", self.generate_answer)

        #workflow.add_edge(START, "rewrite_query")
        #workflow.add_edge("rewrite_query", "retrieve_documents")
        workflow.add_edge(START, "retrieve_documents")
        workflow.add_edge("retrieve_documents", "generate_answer")
        workflow.add_edge("generate_answer", END)

        return workflow.compile()

    def ask(self, question: str):
        result = self.graph.invoke({
            "question": question,
            "search_queries": [],
            "retrieved_docs": [],
            "answer": ""
        })

        return result["answer"]

class DocumentQA:
    """Document question-answering interface."""

    def __init__(self):
        self.embedder = EmbeddingModel()
        self.vector_store = None
        self.workflow = None
        self.current_source = None

    def load_pdf_url(self, url: str, table_name: str = "documents"):
        """Load a PDF and initialize its RAG workflow."""

        try:
            self.vector_store = VectorStore(table_name=table_name)

            result = self.vector_store.ingest_pdf(
                url=url,
                embedder=self.embedder
            )

            self.current_source = url

            self.workflow = RAGWorkflow(
                vector_store=self.vector_store,
                embedder=self.embedder,
                source=self.current_source
            )

            print("\nKnowledge base loaded successfully!")
            print("Pages:", result["pages"])
            print("Chunks:", result["chunks"])

            self.show_sample_content()

        except Exception as e:
            self.workflow = None
            print(f"Error loading PDF: {e}")
            raise

    def load_pdf_file(self, file_path: str, table_name: str = "documents"):
        """Load a local PDF and initialize its RAG workflow."""

        try:
            self.vector_store = VectorStore(table_name=table_name)

            result = self.vector_store.ingest_pdf_file(
                file_path=file_path,
                embedder=self.embedder
            )

            self.current_source = result["source"]

            self.workflow = RAGWorkflow(
                vector_store=self.vector_store,
                embedder=self.embedder,
                source=self.current_source
            )

            print("\nKnowledge base loaded successfully!")
            print("Pages:", result["pages"])
            print("Chunks:", result["chunks"])

            self.show_sample_content()

        except Exception as e:
            self.workflow = None
            print(f"Error loading PDF: {e}")
            raise

    
    def show_sample_content(self, num_samples: int = 5):
        """Display representative document chunks."""

        if not self.current_source:
            print("No knowledge base loaded!")
            return

        with self.vector_store._get_connection() as conn:
            rows = conn.execute(
                """
                SELECT content, metadata
                FROM documents
                WHERE metadata->>'source' = %s
                ORDER BY (metadata->>'page')::INTEGER ASC
                LIMIT %s
                """,
                (self.current_source, num_samples)
            ).fetchall()

        print("\nSample documents in knowledge base:")
        print("-" * 50)

        for i, (content, metadata) in enumerate(rows, 1):
            print(f"\nDocument {i} | Page: {metadata.get('page', 'Unknown')}")
            print(content[:300])


    def ask(self, question: str):
        """Ask a question about the loaded document."""

        if not self.workflow:
            print("Please load a document first!")
            return None

        print(f"\nQ: {question}")

        answer = self.workflow.ask(question)

        print("\nA:", answer)

        return answer

    