"""Structure-aware chunker. Produces character SPANS into the document body; chunk text is never copied.

    chunk_document(doc, text) -> [Chunk(chunk_no, char_start, char_end, embed_text, chunk_hash)]

Strategy (by source type):
  conversations (Slack, chats, transcripts): split on lines = whole messages, never mid-message
  email threads (Gmail):                     split on the '---' message separator, then paragraphs
  everything else (docs, tickets, records):  split on headings, then paragraphs, lines, sentences, words
Pieces are packed greedily up to TARGET_CHARS; consecutive chunks overlap by up to OVERLAP_CHARS:
whole trailing pieces when they fit (the last message(s) / paragraph); for non-conversation sources whose
last piece is too long, its tail from a word boundary. Messages are never cut for overlap. No chunk
exceeds MAX_CHARS.

Sizes are in characters (~4 chars per token): target ~400 tokens, hard max ~512 (nomic/bge limits).
Each chunk is embedded with a context header 'title · source · category · date' (see embed_text) so a
bare paragraph still says what it belongs to. Bump CHUNKER_VERSION whenever output changes.
"""
import hashlib
import re
from dataclasses import dataclass

CHUNKER_VERSION = "1"
TARGET_CHARS = 1600   # ~400 tokens
MAX_CHARS = 2000      # ~500 tokens, under the 512-token model limit with the header
OVERLAP_CHARS = 240   # ~60 tokens

CONVERSATION_SOURCES = {"slack", "chat", "support_chat", "fireflies", "zoom_transcript", "1on1", "mentoring",
                        "watercooler_chat", "standup", "async_question", "design_discussion"}
EMAIL_THREAD_SOURCES = {"gmail"}

# Separator regexes, tried in order. A match marks where a new piece STARTS (the separator stays with it).
DOC_SEPS = [r"\n(?=#{1,6} )", r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+"]
CONVERSATION_SEPS = [r"\n(?=\S)", r"\n", r"(?<=[.!?])\s+", r"\s+"]
EMAIL_SEPS = [r"\n\n---\n\n", r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+"]


@dataclass
class Chunk:
    chunk_no: int
    char_start: int
    char_end: int
    embed_text: str
    chunk_hash: str


def separators_for(source_type):
    if source_type in EMAIL_THREAD_SOURCES:
        return EMAIL_SEPS
    if source_type in CONVERSATION_SOURCES:
        return CONVERSATION_SEPS
    return DOC_SEPS


def _split(text, start, end, seps, max_chars):
    """Recursively cut [start, end) into pieces of at most max_chars, preferring the earliest separator kind."""
    if end - start <= max_chars:
        return [(start, end)]
    for i, sep in enumerate(seps):
        cuts = [m.start() for m in re.finditer(sep, text[start:end]) if m.start() > 0]
        if not cuts:
            continue
        pieces, prev = [], start
        for c in cuts + [end - start]:
            if start + c > prev:
                pieces.extend(_split(text, prev, start + c, seps[i + 1:], max_chars))
                prev = start + c
        return pieces
    return [(s, min(s + max_chars, end)) for s in range(start, end, max_chars)]  # no separator at all


def _trim(text, s, e):
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def spans(text, source_type=None, target=TARGET_CHARS, max_chars=MAX_CHARS, overlap=OVERLAP_CHARS):
    """Character spans of the chunks of `text`."""
    if not text.strip():
        return []
    pieces = _split(text, 0, len(text), separators_for(source_type), max_chars)
    partial_ok = source_type not in CONVERSATION_SOURCES
    out, cur = [], []  # cur: pieces of the chunk being built
    for p in pieces:
        if cur and p[1] - cur[0][0] > target:
            out.append((cur[0][0], cur[-1][1]))
            carry, size = [], 0  # overlap: trailing whole pieces of the finished chunk
            for q in reversed(cur[1:]):  # never carry the whole chunk (guarantees progress)
                if size + (q[1] - q[0]) > overlap:
                    break
                carry.insert(0, q)
                size += q[1] - q[0]
            if not carry and partial_ok:  # last piece too long to carry whole: carry its tail
                last_s, last_e = cur[-1]
                t = max(last_s, last_e - overlap)
                while t < last_e and not text[t].isspace():
                    t += 1
                if t < last_e:
                    carry = [(t, last_e)]
            cur = carry if carry and p[1] - carry[0][0] <= max_chars else []
        cur.append(p)
    if cur:
        out.append((cur[0][0], cur[-1][1]))
    result = []
    for s, e in out:
        s, e = _trim(text, s, e)
        if e > s and (not result or (s, e) != result[-1]):
            result.append((s, e))
    return result


def header(doc):
    # TODO(K30): drop the date (no meaning for semantic search; the date filter column serves date questions).
    # Needs CHUNKER_VERSION bump + full re-embed + retrieval comparison, so deferred.
    parts = [doc.get("title"), doc.get("source_type"), doc.get("category"), doc.get("date")]
    return " · ".join(str(p) for p in parts if p)


def chunk_document(doc, text):
    h = header(doc)
    chunks = []
    for n, (s, e) in enumerate(spans(text, doc.get("source_type"))):
        et = f"{h}\n\n{text[s:e]}" if h else text[s:e]
        chunks.append(Chunk(n, s, e, et, hashlib.sha256(et.encode()).hexdigest()[:32]))
    return chunks
