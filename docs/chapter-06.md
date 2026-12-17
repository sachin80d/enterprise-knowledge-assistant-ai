---
title: "6. Chunking"
nav_order: 7
---

# Chapter 6. Chunking

Chunks are cut along each source's structure (headings, paragraphs, messages, email separators) into pieces of about 400 tokens, each embedded with a short context header. On 6,046 real documents this gave 3.5 chunks per document, a median of 1,417 characters, a maximum of 1,998, and no non-space character lost.

![Cut along structure, then add a little overlap and a header](assets/fig-06.svg)

A finer separator is used only when a piece is still too big. Neighbouring chunks share a small overlap, and each chunk is embedded with its document's header, while only offsets and a hash are stored.

\*Adding date to the embedding may or may not help. One can always test it by reindexing and comparing the results.

## 6.1 Why chunk at all

Mostly for precision. An embedding mean-pools a text's meaning into one 768-dimensional vector, so one vector for a whole document dilutes the passage that answers a question, while a \~400-token chunk is usually about one thing and matches sharply. Chunks also fit the small answer model's context budget, keep the reranker affordable, and make citations point to a passage rather than a whole document.

The encoder's input limit is not the binding constraint. `nomic-embed-text` v1.5 accepts 8,192 tokens, about 32,000 characters or 6,000 words, roughly 12 single-spaced pages. Most documents here (about 1,250 tokens on average) would fit whole; chunks stay far smaller because one vector for a 6,000-word text averages too much meaning, and the cross-encoder reranker is tuned for passages of about 512 tokens.

## 6.2 Structure-aware splitting

We coded our own chunking logic. Langchain's text splitter could have easily replaced our chunking code instead,  just that we could have used the entire document as one chunk for emails/chats specifically and could have avoided langchain's text splitting on email/chats source type. In fact Langchain's text splitter would have also taken care of the embedding model's token limits off the shelf without us having to deal with it in the code. But for now, even if an avoidable custom splitter code logic in wake of langchain library, we stick to our custom splitter. 

Separators are tried in order, coarsest first, and the text is cut recursively until every piece fits:

```python
DOC_SEPS          = [r"\n(?=#{1,6} )", r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+"]  # heading, paragraph, line, sentence, word
CONVERSATION_SEPS = [r"\n(?=\S)", r"\n", r"(?<=[.!?])\s+", r"\s+"]                   # message first
EMAIL_SEPS        = [r"\n\n---\n\n", r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r"\s+"]  # message separator first

def _split(text, start, end, seps, max_chars):
    """max_chars is for limiting tokens as per embedding model"""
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
    return [(s, min(s + max_chars, end)) for s in range(start, end, max_chars)]
```

The pieces are then packed greedily up to the target size. Sizes are in characters, at about 4 characters per token: target 1,600 (\~400 tokens), hard maximum 2,000, overlap 240. The maximum keeps every chunk plus its header inside the range the models handle best.

## 6.3 Overlap, carefully

When a chunk closes, its trailing whole pieces (the last message or paragraph) are carried into the next chunk up to 240 characters. Conversations carry whole messages only, never part of one. Documents whose last paragraph is too long carry its tail from a word boundary; the first version carried only whole pieces, and testing showed that long-paragraph documents then got no overlap at all.

**Overlap is a safety margin, not a requirement.** It exists so that an answer falling on a chunk boundary is whole in at least one chunk. Here structure-aware cuts, the header and document-level scoring already make such splits rare, so the overlap is kept small: it costs about 15% more vectors and embedding time, and near-duplicate neighbours can take top-k slots from other documents. If boundary splits show up in answers, the cheaper fix is at answer time: fetch the neighbouring chunks or the surrounding section. Overlap against no overlap has not been measured on this corpus.

## 6.4 The context header

Each chunk is embedded as `title · source · category · date``*` followed by its text, so a bare paragraph still says what it belongs to:

```python
def header(doc):
    parts = [doc.get("title"), doc.get("source_type"), doc.get("category"), doc.get("date")]
    return " · ".join(str(p) for p in parts if p)

def chunk_document(doc, text):
    h = header(doc)
    chunks = []
    """spans method calls our custom split internally"""
    for chunk_index, (start_pos, end_pos) in enumerate(spans(text, doc.get("source_type"))):
        """don't save the full text but just its header and text positions for reference"""
        embedded_text_reference = f"{h}\n\n{text[start_pos:end_pos]}" if h else text[start_pos:end_pos]
        chunks.append(Chunk(chunk_index, start_pos, end_pos, embedded_text_reference, hashlib.sha256(embedded_text_reference.encode()).hexdigest()[:32]))
    return chunks
```

The returned chunk is a pair of character offsets into the body plus the hash of exactly what is embedded. The text itself is never stored again.

## 6.5 Compared with naive chunking

|  | Naive chunking | This system |
| --- | --- | --- |
| Where it cuts | every N characters or tokens, often mid-sentence or mid-message | headings, paragraphs, messages and email separators first; sentences and words only for an oversized piece |
| Overlap | fixed (for example 10–20%), copied blindly | up to 240 characters (\~15%), whole messages or paragraphs; a word-boundary tail when none fits (documents only) |
| What a chunk says on its own | only its text | its text plus the header |
| How hits count | per chunk | grouped by document, so a passage split across two chunks still finds its document |
| Stored text | a copy per chunk | character offsets into the one body; overlap costs no extra storage |

## 6.6 Trade-offs

- **Characters, not tokens.** Counting characters avoids running a tokenizer during chunking; the 4-characters-per-token rule is approximate, so the hard maximum leaves margin. We could have avoided this extra bookeeping had we used the off-the-shelf langchain's text splitter library in the first place.
- **Chunk at index time, not ingestion time.** The store keeps whole documents and chunks are derived, so a new chunker is a re-index, not a re-ingestion. Bump `CHUNKER_VERSION` whenever the output changes, and a new vector table is built beside the old one.
- **Small chunks lose context.** "It was rolled back on Tuesday" means nothing alone; the header and the overlap are the counterweights.
