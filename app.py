"""
Provenance - document question answering with traceable sources.

A single-file Streamlit RAG workspace.

Setup
    pip install "streamlit>=1.40" requests numpy pypdf python-docx ddgs beautifulsoup4 python-dotenv
    # optional, for local semantic search:
    pip install sentence-transformers

Run
    streamlit run app.py

Model access (any one is enough; "passages only" needs none)
    Anthropic          ANTHROPIC_API_KEY or paste the key in the sidebar
    OpenAI-compatible  OPENAI_API_KEY and an optional custom base URL
    Ollama             a local server at http://localhost:11434

Optional: for fully branded form controls, create .streamlit/config.toml with
    [theme]
    primaryColor = "#0B5D6B"
"""
from __future__ import annotations
import os

# Load .env values when python-dotenv is installed. The app can also run with
# environment variables or keys entered in the sidebar.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import streamlit as st

import hashlib
import html as _html
import io
import json
import math
import os
import re
import time
from urllib.parse import urlparse, unquote
from bs4 import BeautifulSoup
from ddgs import DDGS
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterator, Optional

import numpy as np
import requests
import streamlit as st

st.set_page_config(page_title="Provenance", layout="wide", initial_sidebar_state="expanded")

S = st.session_state

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------

LLM_PROVIDERS = ["Anthropic", "OpenAI-compatible", "Ollama", "None (passages only)"]
NO_LLM = "None (passages only)"
EMBED_PROVIDERS = ["None", "Local (sentence-transformers)", "OpenAI-compatible", "Ollama"]
SEARCH_MODES = ["Hybrid", "Keyword", "Semantic"]
VIEWS = ["Ask", "Library", "Retrieval lab", "Web tools"]
ALLOWED_TYPES = ["pdf", "docx", "txt", "md", "csv"]

SETTING_KEYS = [
    "theme", "llm_provider", "model_anthropic", "model_openai", "model_ollama", "anthropic_key",
    "openai_key", "openai_base", "llm_ollama_host", "temperature", "max_tokens", "rewrite",
    "search_mode", "top_k", "chunk_size", "chunk_overlap", "embed_provider", "embed_model_local",
    "embed_model_openai", "embed_model_ollama", "embed_key", "embed_base", "embed_ollama_host",
]

SYSTEM_PROMPT = (
    "You are a careful research assistant. Answer using only the numbered context passages "
    "provided with the question.\n"
    "- Support every factual statement with inline citations such as [1] or [2][3].\n"
    "- If the passages do not contain enough information, say so plainly and state what is "
    "missing. Do not use outside knowledge to fill gaps.\n"
    "- Be direct and well organised. Use short paragraphs or lists when they help, and quote sparingly.\n"
    "- If passages disagree, point out the disagreement and cite both sides."
)

CONDENSE_PROMPT = (
    "Rewrite the user's latest question as a standalone search query that makes sense without the "
    "conversation. Resolve pronouns and references using the earlier turns. Return only the query "
    "text, with no quotation marks and no explanation."
)

SAMPLE_NAME = "RAG primer (sample).txt"
SAMPLE_TEXT = """Retrieval-augmented generation: a practical primer

What it is
Retrieval-augmented generation, usually shortened to RAG, combines a search step with a language model. Instead of relying only on what the model learned during training, the system first finds passages from a trusted collection of documents and then asks the model to answer using those passages. The answer can therefore reflect private, recent or specialised material that the model never saw.

Why teams use it
RAG reduces unsupported answers because the model is asked to stay within the retrieved text. It also makes answers auditable: each claim can point back to a passage, a file and a page. Updating knowledge is cheap, since adding or replacing a document changes what can be retrieved without retraining anything.

The pipeline
A typical pipeline has five stages. Ingestion extracts text from files such as PDFs and word processor documents. Chunking splits that text into passages of a manageable size. Indexing builds the structures used for search, such as a keyword index, a vector index, or both. Retrieval scores passages against the question and returns the best few. Generation sends those passages and the question to the model, which writes the answer and cites its sources.

Chunking trade-offs
Small chunks are precise but can lose the surrounding context that makes a sentence meaningful. Large chunks keep context but dilute the signal, so unrelated text competes for attention and fewer distinct passages fit into the prompt. Overlap between neighbouring chunks protects against ideas being cut in half at a boundary. Splitting on paragraph and sentence boundaries usually works better than cutting at a fixed character count.

Retrieval methods
Keyword search, commonly scored with BM25, is strong when the question shares exact terms with the document, such as product names, error codes or legal phrases. Dense retrieval compares embeddings and can match meaning even when the wording differs. Hybrid retrieval runs both and merges the rankings, often with reciprocal rank fusion, which rewards passages that appear near the top of either list. Hybrid methods tend to be the most robust default.

Grounding and citations
A grounded answer cites the passages it used and admits when the documents do not contain the answer. Numbered citations let a reader open the exact passage and check it. Showing the retrieved passages next to the answer, including those that were retrieved but not cited, helps reviewers judge whether retrieval or generation caused a mistake.

Evaluation
Retrieval quality is measured separately from answer quality. Recall at k asks whether the passage containing the answer appears in the top k results. Faithfulness asks whether every statement in the answer is supported by the retrieved text. Answer relevance asks whether the response addresses the question. A small set of real questions with known source passages is enough to start tracking all three.

Common failure modes
The most frequent problems are scanned documents with no extractable text, tables flattened into unreadable lines, chunks that split a definition from its explanation, and questions that need information spread across many documents. Follow-up questions such as "what about its cost?" fail unless they are rewritten into standalone queries before searching.
"""

THEMES = {
    "Light": dict(
        BG="#F3F5F8", SURFACE="#FFFFFF", SUNKEN="#E9EDF2", INK="#17212C", MUTED="#5A6676",
        LINE="#D7DDE5", ACCENT="#0B5D6B", ACCENT_SOFT="#DCEDF0", ACCENT_INK="#FFFFFF",
        MARK="#FBE9A6", DANGER="#A3261D", DANGER_SOFT="#FBE7E5",
    ),
    "Dark": dict(
        BG="#090D13", SURFACE="#101720", SUNKEN="#0B1119", INK="#EDF2F7", MUTED="#98A6B7",
        LINE="#202C3A", ACCENT="#72D5C8", ACCENT_SOFT="#12332F", ACCENT_INK="#071B19",
        MARK="#5C4A12", DANGER="#FF8B83", DANGER_SOFT="#3A1D20",
    ),
}


CSS_TEMPLATE = """
:root {
    color-scheme: __COLOR_SCHEME__;
}

.stApp {
    background: __BG__;
    color: __INK__;
    font-family: "Inter", "Segoe UI", sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: __SURFACE__;
    border-right: 1px solid __LINE__;
}

[data-testid="stSidebar"] * {
    color: __INK__;
}

h1, h2, h3, h4, p, label, li {
    color: __INK__;
}

.app-title {
    font-size: clamp(30px, 4vw, 46px);
    font-weight: 800;
    letter-spacing: -1.5px;
    color: __INK__;
    margin: 12px 0 5px;
}

.app-sub {
    color: __MUTED__;
    font-size: 14px;
    margin-bottom: 22px;
}

.stButton > button,
.stDownloadButton > button {
    background: __ACCENT__;
    color: __ACCENT_INK__;
    border: 1px solid __ACCENT__;
    border-radius: 12px;
    font-weight: 700;
    padding: 9px 18px;
    transition: all .2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    filter: brightness(1.12);
    border-color: __ACCENT__;
    transform: translateY(-1px);
}

.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
[data-baseweb="select"] > div {
    background: __SURFACE__ !important;
    color: __INK__ !important;
    border: 1px solid __LINE__ !important;
    border-radius: 10px !important;
}

.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: __ACCENT__ !important;
    box-shadow: 0 0 0 2px __ACCENT_SOFT__ !important;
}

[data-testid="stChatMessage"] {
    background: __SURFACE__;
    border: 1px solid __LINE__;
    border-radius: 16px;
    padding: 14px;
    margin-bottom: 12px;
}

[data-testid="stChatInput"] {
    background: __SURFACE__ !important;
    border: 1px solid __LINE__ !important;
    border-radius: 16px !important;
}

[data-testid="stChatInput"] textarea {
    color: __INK__ !important;
    -webkit-text-fill-color: __INK__ !important;
    caret-color: __ACCENT__ !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: __MUTED__ !important;
    -webkit-text-fill-color: __MUTED__ !important;
}

[data-testid="stChatInput"] button {
    background: __ACCENT__ !important;
    color: __ACCENT_INK__ !important;
    border-radius: 10px !important;
}

.stExpander {
    background: __SURFACE__;
    border: 1px solid __LINE__;
    border-radius: 12px;
}

div[data-testid="stMetric"] {
    background: __SURFACE__;
    border: 1px solid __LINE__;
    padding: 16px;
    border-radius: 14px;
}

.hint, .note {
    background: __ACCENT_SOFT__;
    color: __INK__;
    border: 1px solid __LINE__;
    border-radius: 12px;
    padding: 13px 16px;
    margin: 10px 0;
}

.note.err {
    background: __DANGER_SOFT__;
    border-color: __DANGER__;
}

.src {
    background: __SURFACE__;
    border: 1px solid __LINE__;
    border-radius: 14px;
    padding: 15px;
    margin: 12px 0;
    color: __INK__;
}

.src.cited {
    border-left: 4px solid __ACCENT__;
}

.src-name, .src-text {
    color: __INK__;
}

.src-meta, .src-loc {
    color: __MUTED__;
}

.src-n, .src-tag {
    background: __ACCENT_SOFT__;
    color: __INK__;
    border-radius: 7px;
    padding: 3px 8px;
}

mark {
    background: __MARK__;
    color: #171717;
    border-radius: 3px;
}

hr {
    border-color: __LINE__;
}

.stCaption, small {
    color: __MUTED__ !important;
}

</style>
"""

# --------------------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------------------


@dataclass
class Doc:
    id: str
    name: str
    kind: str
    size: int
    pages: list
    paged: bool


@dataclass
class Chunk:
    idx: int
    doc_id: str
    doc_name: str
    page: Optional[int]
    text: str


@dataclass
class Index:
    chunks: list
    bm25: object
    emb: Optional[np.ndarray]
    sig: tuple
    notice: str = ""


class LLMError(Exception):
    pass


# --------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------


def esc(value) -> str:
    return _html.escape(str(value), quote=True)


def short_err(e: Exception, limit: int = 180) -> str:
    return (str(e) or e.__class__.__name__).replace("\n", " ")[:limit]


def fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n} B"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# --------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------


def init_state() -> None:
    defaults = dict(
        docs=[], index=None, messages=[], selected=None, uploader_gen=0, flash=None,
        pending=None, regen=False, view_nav="Ask", lab_query="",
        web_images=[], wiki_result=None,
        theme="Dark", llm_provider="Anthropic", model_anthropic="claude-sonnet-5-5",
        model_openai="gpt-4o-mini", model_ollama="llama3.1",
        anthropic_key=os.getenv("ANTHROPIC_API_KEY", ""), openai_key=os.getenv("OPENAI_API_KEY", ""),
        openai_base="https://api.openai.com/v1", llm_ollama_host="http://localhost:11434",
        temperature=0.2, max_tokens=1200, rewrite=True,
        search_mode="Hybrid", top_k=5, chunk_size=1000, chunk_overlap=150,
        embed_provider="None", embed_model_local="sentence-transformers/all-MiniLM-L6-v2",
        embed_model_openai="text-embedding-3-small", embed_model_ollama="nomic-embed-text",
        embed_key=os.getenv("OPENAI_API_KEY", ""), embed_base="https://api.openai.com/v1",
        embed_ollama_host="http://localhost:11434",
    )
    keep = S.setdefault("_keep", {})
    for key, value in defaults.items():
        if key not in S:
            S[key] = keep.get(key, value)


def persist_settings() -> None:
    # Streamlit drops the state of widgets that are not rendered in a run, so keep a copy.
    for key in SETTING_KEYS:
        if key in S:
            S["_keep"][key] = S[key]


def effective_mode() -> str:
    if S.search_mode == "Keyword" or S.embed_provider == "None":
        return "Keyword"
    return S.search_mode


def active_llm_model() -> str:
    return {"Anthropic": S.model_anthropic, "OpenAI-compatible": S.model_openai, "Ollama": S.model_ollama}.get(
        S.llm_provider, ""
    )

def apply_theme() -> None:
    css = CSS_TEMPLATE
    colors = THEMES.get(S.theme, THEMES["Dark"]).copy()
    colors["COLOR_SCHEME"] = "dark" if S.theme == "Dark" else "light"

    for key, value in colors.items():
        css = css.replace(f"__{key}__", value)

    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)



# --------------------------------------------------------------------------------------
# Ingestion and chunking
# --------------------------------------------------------------------------------------


def extract_pages(name: str, data: bytes) -> list:
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise RuntimeError("PDF support needs pypdf (pip install pypdf)") from e
        reader = PdfReader(io.BytesIO(data))
        return [(page.extract_text() or "") for page in reader.pages]
    if ext == "docx":
        try:
            from docx import Document
        except ImportError as e:
            raise RuntimeError("Word support needs python-docx (pip install python-docx)") from e
        document = Document(io.BytesIO(data))
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return ["\n\n".join(parts)]
    if ext in {"txt", "md", "csv"}:
        try:
            return [data.decode("utf-8")]
        except UnicodeDecodeError:
            return [data.decode("latin-1")]
    raise ValueError("unsupported file type")


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_units(text: str, max_len: int) -> list:
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s*\n\s*", " ", para.strip())
        para = re.sub(r"[ \t]+", " ", para)
        if not para:
            continue
        if len(para) <= max_len:
            units.append(para)
            continue
        for sentence in _SENTENCE.split(para):
            sentence = sentence.strip()
            while len(sentence) > max_len:
                cut = sentence.rfind(" ", 0, max_len)
                cut = cut if cut > max_len * 0.5 else max_len
                units.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                units.append(sentence)
    return units


def chunk_pages(pages: list, size: int, overlap: int) -> list:
    out = []
    overlap = max(0, min(overlap, size // 2))
    for page_no, text in enumerate(pages, 1):
        cur, cur_len = [], 0
        for unit in split_units(text, size):
            add = len(unit) + (1 if cur else 0)
            if cur and cur_len + add > size:
                out.append((page_no, " ".join(cur)))
                keep, kept = [], 0
                for prev in reversed(cur):
                    if kept + len(prev) + 1 > overlap:
                        break
                    keep.insert(0, prev)
                    kept += len(prev) + 1
                cur = keep
                cur_len = max(0, kept - 1) if keep else 0
                add = len(unit) + (1 if cur else 0)
            cur.append(unit)
            cur_len += add
        if cur:
            out.append((page_no, " ".join(cur)))
    return out


# --------------------------------------------------------------------------------------
# Keyword search (BM25)
# --------------------------------------------------------------------------------------

STOPWORDS = set(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with "
    "we you your i not but if then so such can do does did how what when where which who whom why into than "
    "about their there they them these those been being also more most other some any".split()
)


def stem(word: str) -> str:
    if len(word) > 4:
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list:
    return [stem(w) for w in re.findall(r"\w+", text.lower()) if len(w) > 1 and w not in STOPWORDS]


class BM25:
    def __init__(self, docs_tokens: list, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs_tokens)
        self.dl = np.array([len(t) for t in docs_tokens], dtype=float)
        self.avg = float(self.dl.mean()) if self.n else 0.0
        self.post = defaultdict(list)
        for i, tokens in enumerate(docs_tokens):
            for term, tf in Counter(tokens).items():
                self.post[term].append((i, tf))
        self.idf = {t: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()}

    def scores(self, query_tokens: list) -> np.ndarray:
        out = np.zeros(self.n)
        for term in set(query_tokens):
            if term not in self.post:
                continue
            idf = self.idf[term]
            for i, tf in self.post[term]:
                denom = tf + self.k1 * (1 - self.b + self.b * self.dl[i] / (self.avg or 1.0))
                out[i] += idf * tf * (self.k1 + 1) / denom
        return out


# --------------------------------------------------------------------------------------
# Embeddings
# --------------------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def load_local_embedder(name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def embed_texts(texts: list, batch: int = 64) -> np.ndarray:
    provider = S.embed_provider
    if provider == "Local (sentence-transformers)":
        try:
            model = load_local_embedder(S.embed_model_local)
        except ImportError as e:
            raise RuntimeError("install sentence-transformers to use local embeddings") from e
        vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    rows = []
    for i in range(0, len(texts), batch):
        part = texts[i : i + batch]
        if provider == "OpenAI-compatible":
            headers = {"Content-Type": "application/json"}
            if S.embed_key:
                headers["Authorization"] = f"Bearer {S.embed_key}"
            r = requests.post(
                f"{S.embed_base.rstrip('/')}/embeddings", headers=headers,
                json={"model": S.embed_model_openai, "input": part}, timeout=120,
            )
            r.raise_for_status()
            data = sorted(r.json()["data"], key=lambda d: d["index"])
            rows.extend(d["embedding"] for d in data)
        elif provider == "Ollama":
            r = requests.post(
                f"{S.embed_ollama_host.rstrip('/')}/api/embed",
                json={"model": S.embed_model_ollama, "input": part}, timeout=300,
            )
            r.raise_for_status()
            rows.extend(r.json()["embeddings"])
        else:
            raise RuntimeError("no embedding provider selected")
    arr = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


# --------------------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------------------


def index_signature() -> tuple:
    provider = S.embed_provider
    detail = {
        "Local (sentence-transformers)": S.embed_model_local,
        "OpenAI-compatible": S.embed_model_openai + S.embed_base,
        "Ollama": S.embed_model_ollama + S.embed_ollama_host,
    }.get(provider, "")
    return (
        tuple(d.id for d in S.docs), int(S.chunk_size), int(S.chunk_overlap),
        (provider, detail), effective_mode() != "Keyword",
    )


def ensure_index() -> None:
    if not S.docs:
        S.index = None
        return
    sig = index_signature()
    if S.index is not None and S.index.sig == sig:
        return
    with st.spinner("Indexing documents"):
        chunks = []
        for doc in S.docs:
            for page_no, text in chunk_pages(doc.pages, int(S.chunk_size), int(S.chunk_overlap)):
                if len(text) < 20:
                    continue
                chunks.append(Chunk(len(chunks), doc.id, doc.name, page_no if doc.paged else None, text))
        bm25 = BM25([tokenize(c.text) for c in chunks]) if chunks else None
        emb, notice = None, ""
        if chunks and sig[4]:
            try:
                emb = embed_texts([c.text for c in chunks])
            except Exception as e:  # noqa: BLE001
                notice = f"Semantic indexing failed ({short_err(e)}). Keyword search is being used instead."
    S.index = Index(chunks, bm25, emb, sig, notice)


def _ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores)
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def retrieve(index: Optional[Index], query: str, mode: str, k: int):
    """Return (results, notes, method)."""
    notes = []
    if index is None or index.bm25 is None or not index.chunks:
        return [], notes, "Keyword"
    n = len(index.chunks)
    terms = tokenize(query)
    kw = index.bm25.scores(terms) if terms else np.zeros(n)
    dense = None
    if mode in ("Semantic", "Hybrid"):
        if index.emb is None:
            notes.append(index.notice or "The semantic index is not available, so keyword search was used.")
        else:
            try:
                dense = index.emb @ embed_texts([query])[0]
            except Exception as e:  # noqa: BLE001
                notes.append(f"Query embedding failed ({short_err(e)}). Keyword search was used.")

    kw_rank = _ranks(kw)
    if dense is None:
        method, score = "Keyword", kw
        order = [int(i) for i in np.argsort(-score)[:k] if score[i] > 0]
    elif mode == "Semantic":
        method, score = "Semantic", dense
        order = [int(i) for i in np.argsort(-score)[:k]]
    else:
        method = "Hybrid"
        d_rank = _ranks(dense)
        score = np.zeros(n)
        for i in range(n):
            if kw[i] > 0:
                score[i] += 1.0 / (60 + kw_rank[i])
            score[i] += 1.0 / (60 + d_rank[i])
        order = [int(i) for i in np.argsort(-score)[:k]]
    if not order:
        return [], notes, method

    top = float(score[order[0]]) or 1.0
    d_rank_all = _ranks(dense) if dense is not None else None
    results = []
    for i in order:
        c = index.chunks[i]
        results.append(
            dict(
                idx=i, doc=c.doc_name, page=c.page, text=c.text, score=float(score[i]),
                rel=max(0.0, float(score[i]) / top),
                kw=float(kw[i]) if method != "Semantic" else None,
                dense=float(dense[i]) if dense is not None else None,
                kw_rank=int(kw_rank[i]) if method != "Semantic" and kw[i] > 0 else None,
                dense_rank=int(d_rank_all[i]) if d_rank_all is not None else None,
            )
        )
    return results, notes, method


# --------------------------------------------------------------------------------------
# Language model access
# --------------------------------------------------------------------------------------


def _http_error(r: requests.Response) -> str:
    message = None
    try:
        body = r.json()
        err = body.get("error")
        message = err.get("message") if isinstance(err, dict) else (err or body.get("message"))
    except Exception:  # noqa: BLE001
        pass
    return f"The model request failed with status {r.status_code}: {message or r.text[:200]}"


def stream_llm(system: str, messages: list, temperature: float, max_tokens: int) -> Iterator[str]:
    provider = S.llm_provider
    if provider == "Anthropic":
        if not S.anthropic_key:
            raise LLMError("Add an Anthropic API key in the Model section of the sidebar, or choose another provider.")
        r = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": S.anthropic_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": S.model_anthropic, "max_tokens": int(max_tokens), "temperature": float(temperature),
                  "system": system, "messages": messages, "stream": True},
            stream=True, timeout=(10, 180),
        )
        if r.status_code >= 400:
            raise LLMError(_http_error(r))
        r.encoding = "utf-8"
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            if kind == "content_block_delta":
                delta = event.get("delta", {})
                if delta.get("type") == "text_delta":
                    yield delta.get("text", "")
            elif kind == "error":
                raise LLMError(event.get("error", {}).get("message", "The provider reported an error."))
    elif provider == "OpenAI-compatible":
        headers = {"Content-Type": "application/json"}
        if S.openai_key:
            headers["Authorization"] = f"Bearer {S.openai_key}"
        r = requests.post(
            f"{S.openai_base.rstrip('/')}/chat/completions", headers=headers,
            json={"model": S.model_openai, "messages": [{"role": "system", "content": system}] + messages,
                  "temperature": float(temperature), "max_tokens": int(max_tokens), "stream": True},
            stream=True, timeout=(10, 180),
        )
        if r.status_code >= 400:
            raise LLMError(_http_error(r))
        r.encoding = "utf-8"
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                choices = json.loads(data).get("choices") or []
            except json.JSONDecodeError:
                continue
            if choices:
                token = (choices[0].get("delta") or {}).get("content")
                if token:
                    yield token
    elif provider == "Ollama":
        r = requests.post(
            f"{S.llm_ollama_host.rstrip('/')}/api/chat",
            json={"model": S.model_ollama, "messages": [{"role": "system", "content": system}] + messages,
                  "stream": True, "options": {"temperature": float(temperature), "num_predict": int(max_tokens)}},
            stream=True, timeout=(10, 300),
        )
        if r.status_code >= 400:
            raise LLMError(_http_error(r))
        r.encoding = "utf-8"
        for line in r.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("error"):
                raise LLMError(str(event["error"]))
            token = (event.get("message") or {}).get("content")
            if token:
                yield token
            if event.get("done"):
                break
    else:
        raise LLMError("No language model is selected.")


def friendly_error(e: Exception) -> str:
    if isinstance(e, LLMError):
        return str(e)
    if isinstance(e, requests.exceptions.ConnectionError):
        return "The model endpoint could not be reached. Check the address and your network connection."
    if isinstance(e, requests.exceptions.Timeout):
        return "The model took too long to respond. Try again, or choose a smaller model."
    return f"The answer could not be generated: {short_err(e)}"


def history_messages(msgs: list, pairs: int = 3) -> list:
    out = []
    i = 0
    while i < len(msgs) - 1:
        a, b = msgs[i], msgs[i + 1]
        if a["role"] == "user" and b["role"] == "assistant" and b.get("content") and not b.get("error"):
            out.append({"role": "user", "content": a["content"]})
            out.append({"role": "assistant", "content": b["content"]})
            i += 2
        else:
            i += 1
    return out[-pairs * 2 :]


# --------------------------------------------------------------------------------------
# Rendering helpers
# --------------------------------------------------------------------------------------


def answer_html(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;")

    def chips(m):
        return "".join(f'<sup class="cite">{n}</sup>' for n in re.findall(r"\d+", m.group(1)))

    return re.sub(r"\[(\d+(?:\s*,\s*\d+)*)\]", chips, text)


def cited_numbers(text: str) -> set:
    nums = set()
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text or ""):
        nums.update(int(n) for n in re.findall(r"\d+", group))
    return nums


def highlight(text: str, terms: list) -> str:
    safe = _html.escape(text, quote=False)
    terms = sorted({t for t in terms if len(t) >= 3}, key=len, reverse=True)
    if not terms:
        return safe
    pattern = re.compile(r"(?<![\w&])(?:" + "|".join(re.escape(t) for t in terms) + r")\w*", re.I)
    return pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", safe)


def excerpt(text: str, terms: list, width: int = 340):
    if len(text) <= width:
        return text, False
    pos = -1
    for t in terms:
        if len(t) < 3:
            continue
        m = re.search(r"(?<![\w])" + re.escape(t), text, re.I)
        if m and (pos < 0 or m.start() < pos):
            pos = m.start()
    start = max(0, (pos if pos >= 0 else 0) - 90)
    if start > 0:
        sp = text.find(" ", start)
        start = sp + 1 if 0 <= sp < start + 30 else start
    end = min(len(text), start + width)
    if end < len(text):
        sp = text.rfind(" ", start, end)
        end = sp if sp > start + width * 0.6 else end
    snippet = text[start:end].strip()
    return ("\u2026" if start > 0 else "") + snippet + ("\u2026" if end < len(text) else ""), True


def source_card(n_label: str, s: dict, terms: list, cited: Optional[bool] = None) -> str:
    loc = f"page {s['page']}" if s.get("page") else ""
    if cited is None:
        tag = ""
    elif cited:
        tag = '<span class="src-tag">Cited in answer</span>'
    else:
        tag = '<span class="src-tag off">Retrieved, not cited</span>'
    snippet, truncated = excerpt(s["text"], terms)
    body = f'<div class="src-text">{highlight(snippet, terms)}</div>'
    if truncated:
        body += f'<details><summary>Show full passage</summary><div class="src-text">{highlight(s["text"], terms)}</div></details>'
    bar = meta = ""
    if s.get("rel") is not None:
        bar = f'<div class="bar"><span style="width:{max(2, int(round(s["rel"] * 100)))}%"></span></div>'
        parts = [f"Relevance {int(round(s['rel'] * 100))}%"]
        if s.get("kw") is not None:
            parts.append(f"keyword {s['kw']:.2f}" + (f" (rank {s['kw_rank']})" if s.get("kw_rank") else ""))
        if s.get("dense") is not None:
            parts.append(f"semantic {s['dense']:.2f}" + (f" (rank {s['dense_rank']})" if s.get("dense_rank") else ""))
        meta = f'<div class="src-meta">{esc(", ".join(parts))}</div>'
    head = (
        f'<div class="src-head"><span class="src-n">{esc(n_label)}</span>'
        f'<span class="src-name">{esc(s["doc"])}</span>'
        + (f'<span class="src-loc">{esc(loc)}</span>' if loc else "")
        + tag
        + "</div>"
    )
    cls = "src cited" if cited else "src"
    return f'<div class="{cls}">{head}{bar}{meta}{body}</div>'


def note(text: str, error: bool = False) -> None:
    st.markdown(f'<div class="note{" err" if error else ""}">{esc(text)}</div>', unsafe_allow_html=True)


def apply_theme() -> None:
    css = CSS_TEMPLATE
    for key, value in THEMES[S.theme].items():
        css = css.replace(f"__{key}__", value)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Callbacks
# --------------------------------------------------------------------------------------


def cb_select(i: int) -> None:
    S.selected = i


def cb_regen() -> None:
    S.regen = True


def cb_prompt(text: str) -> None:
    S.pending = text


def cb_clear_chat() -> None:
    S.messages = []
    S.selected = None


def cb_clear_docs() -> None:
    S.docs = []
    S.index = None


def cb_remove_doc(doc_id: str) -> None:
    S.docs = [d for d in S.docs if d.id != doc_id]


def cb_rebuild() -> None:
    S.index = None


def cb_open(view: str) -> None:
    S.view_nav = view


def cb_load_sample() -> None:
    if not any(d.id == "sample" for d in S.docs):
        S.docs.append(Doc("sample", SAMPLE_NAME, "txt", len(SAMPLE_TEXT.encode()), [SAMPLE_TEXT], False))


def export_markdown() -> str:
    lines = ["# Conversation export", ""]
    for m in S.messages:
        if m["role"] == "user":
            lines += [f"## Question", "", m["content"], ""]
        else:
            lines += ["### Answer", "", m.get("content") or "(no answer)", ""]
            if m.get("sources"):
                lines.append("Sources")
                for n, s in enumerate(m["sources"], 1):
                    page = f", page {s['page']}" if s.get("page") else ""
                    lines.append(f"- [{n}] {s['doc']}{page}")
                lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Ingestion flow
# --------------------------------------------------------------------------------------


def ingest(files: list) -> None:
    existing = {d.id for d in S.docs}
    added, problems = 0, []
    with st.spinner("Reading documents"):
        for f in files:
            data = f.getvalue()
            doc_id = hashlib.sha1(data).hexdigest()[:12]
            if doc_id in existing:
                problems.append(f"{f.name} was already added")
                continue
            try:
                pages = extract_pages(f.name, data)
                if not any(p.strip() for p in pages):
                    raise ValueError("no extractable text (scanned PDFs need OCR first)")
                kind = f.name.lower().rsplit(".", 1)[-1]
                S.docs.append(Doc(doc_id, f.name, kind, len(data), pages, kind == "pdf"))
                existing.add(doc_id)
                added += 1
            except Exception as e:  # noqa: BLE001
                problems.append(f"{f.name}: {short_err(e)}")
    S.uploader_gen += 1
    parts = ([f"Added {plural(added, 'document')}"] if added else []) + problems
    S.flash = ("err" if problems and not added else "ok", ". ".join(parts))
    st.rerun()


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="brand">Provenance</div>'
            '<div class="brand-sub">Ask questions of your documents and check every answer against its sources.</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="side-h">Documents</div>', unsafe_allow_html=True)
        files = st.file_uploader(
            "Upload documents", type=ALLOWED_TYPES, accept_multiple_files=True,
            key=f"uploader_{S.uploader_gen}", label_visibility="collapsed",
        )
        if files:
            ingest(files)
        if S.flash:
            kind, text = S.flash
            note(text, error=(kind == "err"))
            S.flash = None
        c1, c2 = st.columns(2)
        with c1:
            st.button("Load sample", on_click=cb_load_sample, help="Adds a short primer on RAG to try the app.")
        with c2:
            st.button("Remove all", on_click=cb_clear_docs, disabled=not S.docs)
        st.markdown(
            f'<div class="hint">Accepted: PDF, Word, text, Markdown and CSV. {plural(len(S.docs), "document")} loaded.</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="side-h">Settings</div>', unsafe_allow_html=True)
        with st.expander("Language model"):
            st.selectbox("Provider", LLM_PROVIDERS, key="llm_provider")
            if S.llm_provider == "Anthropic":
                st.caption("Use an Anthropic API key here (not an OpenAI key).")
                st.text_input("Model", key="model_anthropic")
                st.text_input("API key", key="anthropic_key", type="password")
            elif S.llm_provider == "OpenAI-compatible":
                st.caption("For an OpenAI API key, choose this provider and use https://api.openai.com/v1 as the base URL.")
                st.text_input("Model", key="model_openai")
                st.text_input("Base URL", key="openai_base")
                st.text_input("API key", key="openai_key", type="password")
            elif S.llm_provider == "Ollama":
                st.text_input("Model", key="model_ollama")
                st.text_input("Server address", key="llm_ollama_host")
            else:
                st.markdown(
                    '<div class="hint">Answers will list the most relevant passages directly, without a generated summary.</div>',
                    unsafe_allow_html=True,
                )
            if S.llm_provider != NO_LLM:
                st.number_input("Temperature", min_value=0.0, max_value=1.0, step=0.1, key="temperature")
                st.number_input("Maximum answer length (tokens)", min_value=200, max_value=8000, step=100, key="max_tokens")
                st.checkbox("Rewrite follow-up questions before searching", key="rewrite")

        with st.expander("Search and indexing"):
            st.selectbox("Search method", SEARCH_MODES, key="search_mode")
            st.number_input("Passages to retrieve", min_value=1, max_value=15, step=1, key="top_k")
            st.selectbox("Embedding model", EMBED_PROVIDERS, key="embed_provider")
            if S.embed_provider == "Local (sentence-transformers)":
                st.text_input("Model name", key="embed_model_local")
            elif S.embed_provider == "OpenAI-compatible":
                st.text_input("Embedding model", key="embed_model_openai")
                st.text_input("Base URL", key="embed_base")
                st.text_input("API key", key="embed_key", type="password")
            elif S.embed_provider == "Ollama":
                st.text_input("Embedding model", key="embed_model_ollama")
                st.text_input("Server address", key="embed_ollama_host")
            if effective_mode() == "Keyword" and S.search_mode != "Keyword":
                st.markdown(
                    '<div class="hint">Semantic search is off. Choose an embedding model to combine meaning-based and keyword search.</div>',
                    unsafe_allow_html=True,
                )
            st.number_input("Passage size (characters)", min_value=300, max_value=4000, step=100, key="chunk_size")
            st.number_input("Overlap (characters)", min_value=0, max_value=1000, step=50, key="chunk_overlap")

        with st.expander("Appearance and session"):
            st.selectbox("Theme", list(THEMES), key="theme")
            st.button("Clear conversation", on_click=cb_clear_chat, disabled=not S.messages)
            st.download_button(
                "Export conversation", data=export_markdown(), file_name="conversation.md",
                mime="text/markdown", disabled=not S.messages,
            )
    persist_settings()


# --------------------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------------------


def render_header() -> None:
    n_docs = len(S.docs)
    n_chunks = len(S.index.chunks) if S.index else 0
    if n_docs:
        status = f"{plural(n_docs, 'document')}, {plural(n_chunks, 'passage')} indexed. Search: {effective_mode().lower()}."
    else:
        status = "No documents added yet."
    model = "Passages only" if S.llm_provider == NO_LLM else f"{S.llm_provider}, {active_llm_model()}"
    st.markdown(
        '<div class="app-title">Your knowledge, beautifully connected.</div>'
        f'<div class="app-sub">{esc(status)} Model: {esc(model)}.</div>',
        unsafe_allow_html=True,
    )
    st.radio("View", VIEWS, key="view_nav", horizontal=True, label_visibility="collapsed")
    if S.index is not None and S.index.notice:
        note(S.index.notice, error=True)


# --------------------------------------------------------------------------------------
# Ask view
# --------------------------------------------------------------------------------------


def prepare_query(question: str) -> dict:
    notes = []
    search_q, rewritten = question, None
    past = history_messages(S.messages[:-1])
    if S.rewrite and past and S.llm_provider != NO_LLM:
        try:
            rq = "".join(
                stream_llm(CONDENSE_PROMPT, past + [{"role": "user", "content": question}], 0.0, 200)
            ).strip().strip('"')
            if rq:
                search_q = rq
                rewritten = rq if rq.lower() != question.lower() else None
        except Exception as e:  # noqa: BLE001
            notes.append(f"Follow-up rewriting was skipped: {friendly_error(e)}")
    t0 = time.perf_counter()
    results, rnotes, method = retrieve(S.index, search_q, effective_mode(), int(S.top_k))
    return dict(
        question=question, search_q=search_q, rewritten=rewritten, results=results,
        notes=notes + rnotes, method=method, retrieval_ms=int((time.perf_counter() - t0) * 1000), past=past,
    )


def build_context(results: list) -> str:
    blocks = []
    for n, r in enumerate(results, 1):
        page = f", page {r['page']}" if r.get("page") else ""
        blocks.append(f"[{n}] Source: {r['doc']}{page}\n{r['text']}")
    return "\n\n".join(blocks)


def extractive_answer(results: list, terms: list) -> str:
    lines = ["No language model is connected, so these are the most relevant passages from your documents."]
    for n, r in enumerate(results[:3], 1):
        snippet, _ = excerpt(r["text"], terms, 320)
        page = f", page {r['page']}" if r.get("page") else ""
        lines.append(f"**{r['doc']}{page}.** {snippet} [{n}]")
    return "\n\n".join(lines)


def stream_answer(prep: dict) -> None:
    results = prep["results"]
    idx = len(S.messages)
    msg = dict(
        role="assistant", content="", sources=results, query=prep["search_q"], rewritten=prep["rewritten"],
        retrieval_ms=prep["retrieval_ms"], gen_ms=None, method=prep["method"], error=None, notes=prep["notes"],
    )
    st.markdown('<div class="role">Answer</div>', unsafe_allow_html=True)
    with st.container(key=f"answer_{idx}"):
        ph = st.empty()
        text = ""
        t0 = time.perf_counter()
        if not results:
            text = (
                "I could not find passages in the indexed documents that match this question. "
                "Try different wording, or add documents that cover the topic."
            )
        elif S.llm_provider == NO_LLM:
            text = extractive_answer(results, tokenize(prep["search_q"]))
        else:
            user_turn = (
                f"Context passages:\n\n{build_context(results)}\n\nQuestion: {prep['question']}"
            )
            try:
                ph.markdown('<span class="caret"></span>', unsafe_allow_html=True)
                for token in stream_llm(
                    SYSTEM_PROMPT, prep["past"] + [{"role": "user", "content": user_turn}],
                    S.temperature, S.max_tokens,
                ):
                    text += token
                    ph.markdown(answer_html(text) + '<span class="caret"></span>', unsafe_allow_html=True)
            except Exception as e:  # noqa: BLE001
                msg["error"] = friendly_error(e)
        msg["gen_ms"] = int((time.perf_counter() - t0) * 1000)
        if text:
            ph.markdown(answer_html(text), unsafe_allow_html=True)
        else:
            ph.empty()
    msg["content"] = text
    S.messages.append(msg)
    S.selected = len(S.messages) - 1
    st.rerun()


def render_history() -> None:
    last = len(S.messages) - 1
    for i, m in enumerate(S.messages):
        if m["role"] == "user":
            body = esc(m["content"]).replace("\n", "<br>")
            st.markdown(f'<div class="role">You</div><div class="u-text">{body}</div>', unsafe_allow_html=True)
            continue
        st.markdown('<div class="role">Answer</div>', unsafe_allow_html=True)
        with st.container(key=f"answer_{i}"):
            if m.get("error"):
                note(m["error"], error=True)
            if m.get("content"):
                st.markdown(answer_html(m["content"]), unsafe_allow_html=True)
            for n in m.get("notes", []):
                st.caption(n)
        c1, c2, _ = st.columns([1.5, 1.2, 4])
        with c1:
            if S.selected == i:
                st.markdown('<span class="showing">Showing evidence</span>', unsafe_allow_html=True)
            elif m.get("sources"):
                st.button("View evidence", key=f"ev_{i}", on_click=cb_select, args=(i,))
        with c2:
            if i == last:
                st.button("Regenerate", key=f"rg_{i}", on_click=cb_regen)


def render_rail(sources: list, query: str, rewritten: Optional[str], answer: Optional[str],
                retrieval_ms: Optional[int], gen_ms: Optional[int]) -> None:
    with st.container(key="rail"):
        st.markdown('<div class="rail-h">Evidence</div>', unsafe_allow_html=True)
        if not sources:
            st.markdown(
                '<div class="rail-s">The passages behind each answer appear here, with the original wording, '
                "the file and the page they came from.</div>",
                unsafe_allow_html=True,
            )
            return
        cites = cited_numbers(answer) if answer is not None else None
        summary = plural(len(sources), "passage") + " retrieved"
        if cites is not None:
            summary += f", {len([n for n in cites if 1 <= n <= len(sources)])} cited"
        timing = []
        if retrieval_ms is not None:
            timing.append(f"search {retrieval_ms} ms")
        if gen_ms is not None and gen_ms > 0:
            timing.append(f"answer {gen_ms / 1000:.1f} s")
        sub = summary + (". " + ", ".join(timing).capitalize() + "." if timing else ".")
        extra = ""
        if rewritten:
            extra = f"<br>Searched for: {esc(rewritten)}"
        st.markdown(f'<div class="rail-s">{esc(sub)}{extra}</div>', unsafe_allow_html=True)
        terms = tokenize(query)
        cards = "".join(
            source_card(str(n), s, terms, None if cites is None else (n in cites))
            for n, s in enumerate(sources, 1)
        )
        st.markdown(cards, unsafe_allow_html=True)


def is_image_request(question: str) -> bool:
    """Recognize image-search requests so they do not go through RAG retrieval."""
    q = question.lower().strip()
    triggers = ("image", "images", "photo", "photos", "picture", "pictures", "show me", "give me")
    subjects = ("virat", "kohli", "image", "photo", "picture")
    return any(word in q for word in ("image", "images", "photo", "photos", "picture", "pictures")) or (
        any(q.startswith(word) for word in ("give me ", "show me ", "find me ")) and
        any(word in q for word in subjects)
    )


def image_search_query(question: str) -> str:
    q = re.sub(r"\b(give me|show me|find me|get me|search for|images?|photos?|pictures?)\b", " ", question, flags=re.I)
    return re.sub(r"\s+", " ", q).strip() or question.strip()


def view_ask() -> None:
    q = None
    if S.regen:
        S.regen = False
        if S.messages and S.messages[-1]["role"] == "assistant":
            S.messages.pop()
            if S.messages and S.messages[-1]["role"] == "user":
                q = S.messages.pop()["content"]
    if S.pending:
        q, S.pending = S.pending, None
    typed = st.chat_input("Ask about your documents, or request an image")
    q = q or typed
    if q:
        S.messages.append({"role": "user", "content": q})
        S.selected = None
        if is_image_request(q):
            query = image_search_query(q)
            st.markdown(f"### Image results: {esc(query)}")
            try:
                with st.spinner("Searching for images..."):
                    found = search_images(query, max_results=6)
                if not found:
                    st.info("No images found. Try another search phrase, or open Web tools and search there.")
                else:
                    cols = st.columns(3)
                    for i, item in enumerate(found):
                        with cols[i % 3]:
                            st.image(item["image"], caption=item["title"], use_container_width=True)
                            if item.get("source"):
                                st.markdown(f"[Open source page]({item['source']})")
            except Exception as exc:
                st.error(f"Image search failed: {short_err(exc)}")
            return
        if not S.docs:
            st.warning("Upload a document first to ask document questions. Image requests work without documents.")
            return

    left, right = st.columns([1.7, 1], gap="large")

    prep = None
    if q:
        with st.spinner("Searching documents"):
            prep = prepare_query(q)

    with right:
        if prep:
            render_rail(prep["results"], prep["search_q"], prep["rewritten"], None, prep["retrieval_ms"], None)
        elif S.selected is not None and 0 <= S.selected < len(S.messages):
            m = S.messages[S.selected]
            render_rail(m.get("sources", []), m.get("query", ""), m.get("rewritten"), m.get("content", ""),
                        m.get("retrieval_ms"), m.get("gen_ms"))
        else:
            render_rail([], "", None, None, None, None)

    with left:
        if not S.docs:
            st.markdown(
                '<div class="panel"><h3>Add documents to begin</h3>'
                "<p>Upload PDF, Word, text, Markdown or CSV files from the sidebar. They are split into passages "
                "and indexed in this session. Each answer then cites the passages it used.</p>"
                "<p>To see how it works first, load the sample document.</p></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            st.button("Load sample document", on_click=cb_load_sample, type="primary", key="empty_sample")
        elif not S.messages:
            st.markdown(
                '<div class="panel"><h3>Ask about your documents</h3>'
                "<p>Type a question below. Answers cite numbered passages, and the evidence panel shows the exact "
                "text behind each citation. Follow-up questions are rewritten so they search correctly.</p></div>",
                unsafe_allow_html=True,
            )
            st.write("")
            suggestions = [
                "Summarize the main points of these documents",
                "List the key terms and how each is defined",
                "What risks, limits or open questions are mentioned?",
            ]
            for j, text in enumerate(suggestions):
                st.button(text, key=f"sg_{j}", on_click=cb_prompt, args=(text,))
        render_history()
        if prep:
            stream_answer(prep)


# --------------------------------------------------------------------------------------
# Library view
# --------------------------------------------------------------------------------------


def view_library() -> None:
    if not S.docs or S.index is None:
        st.markdown(
            '<div class="panel"><h3>Your library is empty</h3>'
            "<p>Upload files from the sidebar, or load the sample document. Once added, you can inspect how each "
            "file was split into passages.</p></div>",
            unsafe_allow_html=True,
        )
        return
    idx = S.index
    total_chars = sum(len(p) for d in S.docs for p in d.pages)
    avg = int(sum(len(c.text) for c in idx.chunks) / len(idx.chunks)) if idx.chunks else 0
    stats = [
        ("Documents", len(S.docs)), ("Passages", len(idx.chunks)),
        ("Characters", f"{total_chars:,}"), ("Average passage", f"{avg} characters"),
    ]
    st.markdown(
        '<div class="stats">'
        + "".join(f'<div class="stat"><div class="stat-v">{v}</div><div class="stat-l">{l}</div></div>' for l, v in stats)
        + "</div>",
        unsafe_allow_html=True,
    )
    sem = "ready" if idx.emb is not None else "not built"
    c1, c2 = st.columns([5, 1.3])
    with c1:
        st.caption(f"Search method: {effective_mode().lower()}. Semantic index: {sem}. "
                   f"Passages are about {S.chunk_size} characters with {S.chunk_overlap} characters of overlap.")
    with c2:
        st.button("Rebuild index", on_click=cb_rebuild)

    st.markdown("#### Documents")
    h = st.columns([4, 1, 1, 1.2, 1.3])
    for col, label in zip(h, ["Document", "Pages", "Passages", "Size", ""]):
        col.markdown(f'<div class="th">{label}</div>', unsafe_allow_html=True)
    counts = Counter(c.doc_id for c in idx.chunks)
    for d in S.docs:
        r = st.columns([4, 1, 1, 1.2, 1.3])
        r[0].markdown(f'<div class="row-name">{esc(d.name)}</div>', unsafe_allow_html=True)
        r[1].markdown(f'<div class="row-cell">{len(d.pages) if d.paged else "n/a"}</div>', unsafe_allow_html=True)
        r[2].markdown(f'<div class="row-cell">{counts.get(d.id, 0)}</div>', unsafe_allow_html=True)
        r[3].markdown(f'<div class="row-cell">{fmt_size(d.size)}</div>', unsafe_allow_html=True)
        r[4].button("Remove", key=f"rm_{d.id}", on_click=cb_remove_doc, args=(d.id,))

    st.markdown("#### Passage browser")
    ids = [d.id for d in S.docs]
    names = {d.id: d.name for d in S.docs}
    if S.get("lib_doc") not in ids:
        S.lib_doc = ids[0]
    b1, b2 = st.columns([1, 1])
    with b1:
        sel = st.selectbox("Document", ids, format_func=lambda i: names[i], key="lib_doc")
    with b2:
        flt = st.text_input("Filter passages", key="lib_filter", placeholder="Type a word or phrase")
    shown = [c for c in idx.chunks if c.doc_id == sel and (not flt or flt.lower() in c.text.lower())]
    st.caption(f"{plural(len(shown), 'passage')} match." + (" Showing the first 30." if len(shown) > 30 else ""))
    terms = tokenize(flt) if flt else []
    cards = "".join(
        source_card(f"#{c.idx + 1}", dict(doc=c.doc_name, page=c.page, text=c.text), terms) for c in shown[:30]
    )
    if cards:
        st.markdown(cards, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Retrieval lab view
# --------------------------------------------------------------------------------------


def view_lab() -> None:
    st.markdown(
        '<div class="hint">Test what the index returns for a query, without calling a language model. '
        "Use it to tune passage size, search method and the number of passages.</div>",
        unsafe_allow_html=True,
    )
    if not S.docs or S.index is None:
        note("Add a document first. The lab searches the passages in your library.")
        return
    query = st.text_input("Search query", key="lab_query", placeholder="Enter a question or keywords")
    if not query:
        return
    results, notes, method = retrieve(S.index, query, effective_mode(), int(S.top_k))
    terms = tokenize(query)
    for n in notes:
        note(n, error=True)
    st.caption(f"Method: {method.lower()}. Terms searched: {', '.join(terms) if terms else 'none'}. "
               f"{plural(len(results), 'passage')} returned.")
    if not results:
        note("No passages matched. Try different or fewer words.")
        return
    st.markdown("".join(source_card(str(n), s, terms) for n, s in enumerate(results, 1)), unsafe_allow_html=True)



# --------------------------------------------------------------------------------------
# Web tools: Image Search + Wikipedia Reader
# --------------------------------------------------------------------------------------


def search_images(query: str, max_results: int = 6) -> list:
    """Search for images and return image URLs for display in Streamlit."""
    if not query.strip():
        return []

    with DDGS() as ddgs:
        results = list(ddgs.images(query, max_results=max_results))

    images = []
    for item in results:
        image_url = item.get("image") or item.get("thumbnail")
        if image_url and image_url.startswith(("https://", "http://")):
            images.append({
                "title": item.get("title") or query,
                "image": image_url,
                "source": item.get("url") or "",
            })
    return images


def read_wikipedia(url: str) -> dict:
    """Extract readable article text from an English Wikipedia article URL."""
    parsed = urlparse(url.strip())

    if parsed.scheme != "https" or parsed.netloc.lower() not in {
        "en.wikipedia.org", "www.wikipedia.org"
    }:
        raise ValueError("Use a valid HTTPS English Wikipedia article URL.")

    if not parsed.path.startswith("/wiki/"):
        raise ValueError("Please paste an article URL, for example https://en.wikipedia.org/wiki/Python_(programming_language).")

    title = unquote(parsed.path.split("/wiki/", 1)[1]).replace("_", " ").strip()
    if not title or ":" in title:
        raise ValueError("Please enter a normal Wikipedia article URL.")

    api_url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "parse",
        "page": title,
        "prop": "text|displaytitle",
        "format": "json",
        "redirects": 1,
    }
    response = requests.get(
        api_url,
        params=params,
        headers={"User-Agent": "ProvenanceRAG/1.0 (educational project)"},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()

    if "error" in payload:
        raise ValueError(payload["error"].get("info", "Wikipedia article not found."))

    article = payload.get("parse", {})
    html_content = article.get("text", {}).get("*", "")
    if not html_content:
        raise ValueError("Wikipedia returned an empty article.")

    soup = BeautifulSoup(html_content, "html.parser")

    # Remove navigation, references, edit links and other non-article elements.
    for element in soup.select(
        "sup.reference, .mw-editsection, .navbox, .vertical-navbox, "
        ".metadata, .ambox, .reflist, style, script, .shortdescription"
    ):
        element.decompose()

    # Keep headings, paragraphs, list items and table rows in reading order.
    parts = []
    for element in soup.find_all(["h2", "h3", "h4", "p", "li", "tr"]):
        text = element.get_text(" ", strip=True)
        if text:
            parts.append(text)

    content = "\n\n".join(parts).strip()
    if not content:
        raise ValueError("Could not extract readable text from this Wikipedia page.")

    return {
        "title": BeautifulSoup(article.get("displaytitle", title), "html.parser").get_text(" ", strip=True),
        "content": content,
        "url": url.strip(),
    }


def view_web_tools() -> None:
    st.markdown("## Web tools")
    st.caption("Search and display images, or extract a Wikipedia article and add it to your RAG library.")

    # Image search
    st.markdown("### Image search")
    image_query = st.text_input(
        "Image name",
        placeholder="Example: Virat Kohli",
        key="web_image_query",
    )

    if st.button("Search images", key="web_search_images"):
        if not image_query.strip():
            st.warning("Please enter an image name.")
        else:
            try:
                with st.spinner("Searching for images..."):
                    S.web_images = search_images(image_query, max_results=6)
                if not S.web_images:
                    st.info("No images were returned. Try another search phrase.")
            except Exception as exc:
                S.web_images = []
                st.error(f"Image search failed: {short_err(exc)}")

    images = S.get("web_images", [])
    if images:
        cols = st.columns(3)
        for i, item in enumerate(images):
            with cols[i % 3]:
                try:
                    st.image(item["image"], caption=item["title"], use_container_width=True)
                    if item.get("source"):
                        st.markdown(f"[Open source page]({item['source']})")
                except Exception:
                    st.caption("This image could not be loaded.")

    st.divider()

    # Wikipedia reader
    st.markdown("### Wikipedia article reader")
    wiki_url = st.text_input(
        "Wikipedia article URL",
        placeholder="https://en.wikipedia.org/wiki/Virat_Kohli",
        key="wiki_url_input",
    )

    if st.button("Read Wikipedia article", key="web_read_wikipedia"):
        if not wiki_url.strip():
            st.warning("Please paste a Wikipedia article URL.")
        else:
            try:
                with st.spinner("Extracting Wikipedia article..."):
                    S.wiki_result = read_wikipedia(wiki_url)
                st.success("Article extracted successfully.")
            except Exception as exc:
                S.wiki_result = None
                st.error(f"Wikipedia extraction failed: {short_err(exc)}")

    wiki_result = S.get("wiki_result")
    if wiki_result:
        st.markdown(f"#### {wiki_result['title']}")
        st.caption(wiki_result["url"])
        st.text_area(
            "Extracted article content",
            value=wiki_result["content"],
            height=360,
            key="wiki_content_preview",
        )

        # This button is deliberately outside the Read button block:
        # Streamlit reruns the script on every button click.
        if st.button("Add article to RAG knowledge base", key="web_add_wikipedia"):
            content = wiki_result["content"]
            doc_id = hashlib.sha1(wiki_result["url"].encode("utf-8")).hexdigest()[:12]

            if any(doc.id == doc_id for doc in S.docs):
                st.info("This article is already in your document library.")
            else:
                S.docs.append(
                    Doc(
                        id=doc_id,
                        name=f"{wiki_result['title']}.txt",
                        kind="txt",
                        size=len(content.encode("utf-8")),
                        pages=[content],
                        paged=False,
                    )
                )
                S.index = None
                st.success("Wikipedia article added. The RAG index will rebuild automatically.")
                st.rerun()


# --------------------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------------------


def main() -> None:
    init_state()
    apply_theme()
    render_sidebar()
    ensure_index()
    render_header()
    view = S.view_nav
    if view == "Library":
        view_library()
    elif view == "Retrieval lab":
        view_lab()
    elif view == "Web tools":
        view_web_tools()
    else:
        view_ask()


main()
