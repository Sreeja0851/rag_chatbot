"""Citation checker: makes sure each [n] in the answer points to the right passage.

Small LLMs often state the right fact but cite the wrong passage number. After
the answer is generated, every sentence is compared (by embedding similarity)
with every passage it was given:
  - a sentence whose citation points to an unrelated passage gets the best-matching passage instead
  - a sentence with no citation gets one if a passage clearly supports it
"""
import re

import numpy as np

CITE_RE = re.compile(r"\s*\[(\d+)\]")
MULTI_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")
ALT_CITE_RE = re.compile(r"【\s*(\d+)\s*】|\[\^(\d+)\]")
# Split after . ! ? only when the next sentence starts like one, so "M.Sc. in Data Science" stays whole.
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[*_-])")
HEADING_RE = re.compile(r"^(#+\s.*|\*\*[^*]+\*\*:?|__[^_]+__:?)$")  # "## Skills", "**Skills & Projects**"
MIN_SENTENCE_CHARS = 20  # skip headings / fragments like "Strengths:"
ADD_CITATION_MIN_SIM = 0.62  # meaning-similarity an uncited sentence needs to get a citation (opinions score lower)
ADD_CITATION_MIN_OVERLAP = 0.5  # ...or this share of its keywords found in one passage (names, numbers)
KEEP_CITATION_MIN_SIM = 0.62  # a cited passage at least this similar to the sentence counts as valid
NEAR_BEST_MARGIN = 0.03  # also keep an original citation if it is almost as good as the best
LEXICAL_WEIGHT = 0.4  # how much shared keywords count vs. meaning similarity when picking the passage

WORD_RE = re.compile(r"[a-z0-9]{3,}")  # "linkedin.com/in/x" -> linkedin, com
STOPWORDS = set(
    "the and for with that this from are was were has have had his her their they them you your can could "
    "also into about which who what when where how its our not but all any been being more most such than "
    "then there these those very will would should may might per via".split()
)


def _words(text: str) -> set[str]:
    return set(WORD_RE.findall(text.lower())) - STOPWORDS


def _lexical_overlap(sentence: str, passages: list[str]) -> np.ndarray:
    """Fraction of the sentence's keywords that appear in each passage."""
    words = _words(sentence)
    if not words:
        return np.zeros(len(passages))
    return np.array([len(words & _words(p)) / len(words) for p in passages])


def _with_citation(text: str, nums: list[int]) -> str:
    tag = "".join(f"[{n}]" for n in nums)
    text = text.rstrip()
    if text and text[-1] in ".!?:;":
        return f"{text[:-1]} {tag}{text[-1]}"
    return f"{text} {tag}"


def fix_citations(answer: str, contexts: list[dict], embedder) -> str:
    if not contexts or not answer.strip():
        return answer
    # Some models write "【1】" or "[^1]"; normalise to "[1]".
    answer = ALT_CITE_RE.sub(lambda m: f"[{m.group(1) or m.group(2)}]", answer)
    # Normalise "[1, 2]" / "[1,2,3]" to "[1][2]" so they are recognised as citations.
    answer = MULTI_CITE_RE.sub(lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), answer)

    # Break the answer into lines (keeps bullets/paragraphs) and lines into sentences.
    lines = [SENT_SPLIT_RE.split(line) for line in answer.split("\n")]
    sentences = [s for line in lines for s in line]
    cleaned = [CITE_RE.sub("", s).strip() for s in sentences]
    original = [[int(n) for n in CITE_RE.findall(s)] for s in sentences]

    to_check = [i for i, c in enumerate(cleaned) if len(c) >= MIN_SENTENCE_CHARS and not HEADING_RE.match(c)]
    if not to_check:
        return answer

    sent_vecs = np.array(embedder.embed_documents([cleaned[i] for i in to_check]))
    ctx_vecs = np.array(embedder.embed_documents([c["text"] for c in contexts]))
    sims = sent_vecs @ ctx_vecs.T  # cosine similarity (vectors are normalized)
    ctx_texts = [c["text"] for c in contexts]

    fixed = list(sentences)
    # Drop leftover citation-only fragments like a stray "[1]" after a full stop.
    for i, c in enumerate(cleaned):
        if not c and original[i]:
            fixed[i] = ""
    for row, i in enumerate(to_check):
        # Pick the passage by meaning + shared keywords (keywords catch names, numbers, URLs).
        overlap = _lexical_overlap(cleaned[i], ctx_texts)
        score = (1 - LEXICAL_WEIGHT) * sims[row] + LEXICAL_WEIGHT * overlap
        best = int(np.argmax(score))
        if original[i]:
            # Keep the model's citation if that passage plausibly supports the sentence;
            # replace it with the best match only when it is clearly unrelated.
            keep = [
                n for n in original[i]
                if 1 <= n <= len(contexts)
                and (score[n - 1] >= score[best] - NEAR_BEST_MARGIN or sims[row][n - 1] >= KEEP_CITATION_MIN_SIM)
            ]
            nums = sorted(set(keep)) if keep else [best + 1]
            fixed[i] = _with_citation(cleaned[i], nums)
        elif sims[row].max() >= ADD_CITATION_MIN_SIM or overlap.max() >= ADD_CITATION_MIN_OVERLAP:
            fixed[i] = _with_citation(cleaned[i], [best + 1])

    # Rebuild with the original line structure.
    out, k = [], 0
    for line in lines:
        out.append(" ".join(f for f in fixed[k : k + len(line)] if f))
        k += len(line)
    return "\n".join(out)


def cited_numbers(answer: str) -> list[int]:
    return sorted({int(n) for n in CITE_RE.findall(answer)})
