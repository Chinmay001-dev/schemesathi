"""Retrieval and answering for SchemeSathi.

The documents are English, the question may be Hindi. So the question is
translated for retrieval only, and the answer comes back in the language it
was asked in. That split is the whole design.
"""

import json
import os
import re
from pathlib import Path

import httpx
from groq import Groq
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

MODEL = "openai/gpt-oss-120b"
FALLBACK_URL = "https://openrouter.ai/api/v1/chat/completions"
FALLBACK_MODEL = "z-ai/glm-5.3:free"

DATA_DIR = Path(__file__).parent / "data"
CHUNK_CHARS = 700
OVERLAP = 120
TOP_K = 5
QUESTION_SPLIT = re.compile(r"(?=\b\d{1,2}\.\s+[A-Z\u0900-\u097F])")

SYSTEM_PROMPT = """You answer questions about Indian government schemes using only the numbered passages you are given.

Rules:
- Use only the passages. If the answer is not there, say so plainly in the same language as the question. Never fill the gap from general knowledge.
- Answer in the same language the question was asked in. A Hindi question gets a Hindi answer, an English question an English answer.
- Cite the passage number for every fact, like [2].
- Keep it short. Two or three sentences unless the question needs a list.
- If the passages disagree, say which passage says what."""


def _client():
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Put it in .env, or in this app's secrets on the host."
        )
    return Groq(api_key=key)


def _chat(messages, temperature=0.1):
    try:
        response = _client().chat.completions.create(
            model=MODEL, messages=messages, temperature=temperature
        )
        return response.choices[0].message.content
    except Exception as primary_error:
        key = os.getenv("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError(f"Groq failed and no fallback key is set: {primary_error}")
        response = httpx.post(
            FALLBACK_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": FALLBACK_MODEL, "messages": messages, "temperature": temperature},
            timeout=60,
        )
        if response.status_code >= 400:
            raise RuntimeError(f"Both providers failed. OpenRouter said {response.status_code}")
        return response.json()["choices"][0]["message"]["content"]


def is_devanagari(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    deva = sum(1 for c in letters if "\u0900" <= c <= "\u097F")
    return deva / len(letters) > 0.3


def tokenize(text):
    cleaned = "".join(c.lower() if c.isalnum() else " " for c in text)
    return [t for t in cleaned.split() if len(t) > 1]


def chunk_text(text, size=CHUNK_CHARS, overlap=OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("\n"))
            if cut > size * 0.5:
                end = start + cut + 1
        piece = " ".join(text[start:end].split())
        if len(piece) > 80:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def split_questions(text):
    """FAQ documents are numbered question by question. Keep each Q and A together."""
    parts = [p.strip() for p in QUESTION_SPLIT.split(text) if p.strip()]
    parts = [p for p in parts if len(p) > 80]
    return parts if len(parts) >= 3 else []


def load_corpus():
    """Read every PDF in data/ into chunks. Cached by the caller."""
    chunks = []
    for pdf in sorted(DATA_DIR.glob("*.pdf")):
        reader = PdfReader(str(pdf))
        for number, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            text = " ".join(raw.split())
            if not text:
                continue
            pieces = split_questions(text) or chunk_text(text)
            for piece in pieces:
                chunks.append({"source": pdf.name, "page": number, "text": piece})
    return chunks


def retrieve(chunks, query, k=TOP_K):
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in order[:k] if scores[i] > 0] or chunks[:k]


def to_english(question):
    """Translate for retrieval only. The answer goes back in the asked language."""
    return _chat(
        [
            {
                "role": "system",
                "content": "Translate the user's question into English for document search. "
                "Return only the translation, nothing else. Keep names of schemes as they are.",
            },
            {"role": "user", "content": question},
        ]
    ).strip()


def _clean(text):
    text = re.sub(r"【(\d+)[^】]*】", r"[]", text)
    text = re.sub(r"【[^】]*】", "", text)
    return re.sub(r"[ 	]{2,}", " ", text).strip()


def answer(question, chunks):
    question = question.strip()
    if not question:
        raise ValueError("Type a question first.")

    hindi = is_devanagari(question)
    search_query = to_english(question) if hindi else question
    hits = retrieve(chunks, search_query)

    passages = []
    for number, hit in enumerate(hits, start=1):
        passages.append(f"[{number}] {hit['source']} page {hit['page']}\n{hit['text']}")
    context = "\n\n".join(passages)

    text = _chat(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Passages:\n\n{context}\n\nQuestion: {question}",
            },
        ]
    )
    sources = [
        {"n": i, "source": h["source"], "page": h["page"]}
        for i, h in enumerate(hits, start=1)
    ]
    return _clean(text), sources, search_query


if __name__ == "__main__":
    import sys

    corpus = load_corpus()
    print(f"{len(corpus)} chunks from {len(set(c['source'] for c in corpus))} documents")
    q = sys.argv[1] if len(sys.argv) > 1 else "Who is eligible for PM-KISAN?"
    print(json.dumps([c["source"] for c in retrieve(corpus, q)], indent=2))
from dotenv import load_dotenv; load_dotenv()
