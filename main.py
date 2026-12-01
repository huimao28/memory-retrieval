#!/usr/bin/env python3
"""Memory retrieval for the make.fun memeval challenge.

Reads one case ({"events": [...], "request": {...}}) from the single
<input>/<id>.in file and writes the ranked evidence ids as a JSON array
to <output>/<id>.out. Standard library only, deterministic, no network.

Method: a hybrid lexical ranker.
  1. Eligibility filter implementing memeval's gold rule: only the asking
     user's own events, not superseded/archived, not resolved, not open
     questions, not pinned, not user:universal scope, and in-scope for
     the query. (Pinned facts, open questions, universal preferences and
     superseded beliefs are never gold, so they must never be returned
     as the only evidence.)
  2. BM25 over event content, plus a second BM25 field over the event's
     canonical_name and aliases (alias tokens count triple: an event is
     *about* its canonical name, so "k8s" finds the Kubernetes belief
     whose content never says "k8s").
  3. Typo-tolerant matching: a query term with no exact match anywhere
     is matched against corpus terms at Damerau-Levenshtein distance 1
     (same length with one substitution or one adjacent transposition,
     or one insertion/deletion), requiring a shared 2-letter prefix so
     a real word ("mango") is not mistaken for another ("mongo").
  4. A small pattern rule for "which city" questions: an event saying
     someone "moved to" / "lives in" a place answers where they live.
  5. Empty-result gate: a case whose best event is only a weak
     single-word content match is answered with [], because memeval
     scores a non-empty answer to a no-evidence case as a failure.
     An event counts as plausible evidence when it matches at least
     two query terms, or one distinctive signal: a canonical-name
     component, a standalone alias, a typo correction, or the city
     pattern. If no positively scored event is plausible, answer [].

Ranking inside the top 10 earns nothing extra (hit@10), so the list
is simply the plausible events by score, best first, up to top_k.
"""

import json
import math
import os
import re
import sys
from collections import Counter

# Words that carry no topical signal in these short queries. Applied to
# both query and event text, so the filter is symmetric.
STOPWORDS = set(
    """a an the and or of to in on for with is are was were be been it its
    this that what how when where who whom which do does did can could
    should would will shall may might i my me we you he she they them his
    her their our your as at by from about into over after before between
    through during under again further then once here there all any both
    each few more most other some such no nor not only own same so than
    too very just also go goes get gets make makes take takes use uses
    used using work works way things thing really actually honestly
    wondering know like think mean say told ask asking tell please help
    want need am pm""".split()
)

K1 = 1.2
B = 0.75
ALIAS_REPEAT = 3      # alias/canonical tokens count triple in their field
FUZZY_WEIGHT = 0.6    # typo-corrected match counts for less than an exact one
CITY_BOOST = 4.0      # "moved to X" answers "which city does the user live in"

_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")


def _stem(token):
    """Light plural handling only. No -ing/-ed stripping: "writes" and
    "writing" must not conflate, or a query about writing preferences
    matches an event about writing TypeScript."""
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("es") and not token.endswith("ss"):
        return token[:-2]
    if len(token) > 2 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(text):
    return [
        _stem(word.lower())
        for word in _SPLIT_RE.split(text or "")
        if word and word.lower() not in STOPWORDS
    ]


def _common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _dl1(a, b):
    """True when the Damerau-Levenshtein distance between a and b is <= 1,
    with a shared 2-letter prefix required (a typo keeps the word's head)."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if _common_prefix(a, b) < 2:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        if len(diff) == 2:
            i, j = diff
            return j == i + 1 and a[i] == b[j] and a[j] == b[i]
        return False
    if la > lb:
        a, b = b, a
    i = j = 0
    skipped = False
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
        elif not skipped:
            skipped = True
            j += 1
        else:
            return False
    return True


def _eligible(event, request):
    """memeval's gold eligibility rule: an event can be evidence only if
    it is the asking user's own, active, unresolved, not an open
    question, not pinned, not universal, and in the query's scope."""
    attrs = event.get("attributes") or {}
    user = request.get("user")
    if user is not None and event.get("owner") != user:
        return False
    if attrs.get("superseded_by"):
        return False
    if attrs.get("epistemic_status") in ("superseded", "archived"):
        return False
    if attrs.get("resolved_at"):
        return False
    if attrs.get("type") in ("question", "open_question"):
        return False
    if attrs.get("pinned"):
        return False
    scope = attrs.get("scope") or []
    if "user:universal" in scope:
        return False
    query_scope = request.get("scope") or []
    if query_scope and scope and not set(scope) & set(query_scope):
        return False
    return True


def _bm25(docs, query_terms):
    """Classic BM25 scores, one per doc, for the given query terms."""
    n = len(docs)
    if n == 0:
        return []
    doc_freq = Counter()
    lengths = []
    for doc in docs:
        lengths.append(len(doc))
        for term in set(doc):
            doc_freq[term] += 1
    avg_len = sum(lengths) / n if n else 1
    scores = []
    for doc, doc_len in zip(docs, lengths):
        tf = Counter(doc)
        total = 0.0
        for term in query_terms:
            count = tf.get(term)
            if not count:
                continue
            idf = math.log(1 + (n - doc_freq[term] + 0.5) / (doc_freq[term] + 0.5))
            denom = count + K1 * (1 - B + B * doc_len / avg_len) if avg_len else count
            total += idf * (count * (K1 + 1)) / denom
        scores.append(total)
    return scores


def retrieve(case):
    events = case.get("events") or []
    request = case.get("request") or {}
    top_k = (request.get("budget") or {}).get("top_k") or 10

    query = (request.get("query") or "").strip()
    if not query:
        return []
    query_terms = _tokens(query)
    if not query_terms:
        return []

    eligible = [e for e in events if _eligible(e, request)]
    if not eligible:
        return []

    # Per-event fields: content tokens, canonical-name tokens, alias tokens.
    fields = []
    for event in eligible:
        attrs = event.get("attributes") or {}
        content = _tokens(event.get("content", ""))
        canonical = _tokens((attrs.get("canonical_name") or "").replace("_", " "))
        aliases = []
        for alias in attrs.get("aliases") or []:
            aliases.extend(_tokens(alias))
        fields.append((content, canonical, aliases))

    content_scores = _bm25([f[0] for f in fields], query_terms)
    alias_docs = []
    for _, canonical, aliases in fields:
        repeated = []
        for term in canonical + aliases:
            repeated.extend([term] * ALIAS_REPEAT)
        alias_docs.append(repeated)
    alias_scores = _bm25(alias_docs, query_terms)

    # Typo correction: query terms with no exact match anywhere in the
    # eligible fields, matched to corpus terms at distance 1.
    corpus_terms = set()
    for content, canonical, aliases in fields:
        corpus_terms.update(content)
        corpus_terms.update(canonical)
        corpus_terms.update(aliases)
    fuzzy_map = {}
    for term in sorted(set(query_terms)):
        if term in corpus_terms or len(term) < 4:
            continue
        matches = sorted(t for t in corpus_terms if _dl1(term, t))
        if matches:
            fuzzy_map[term] = matches

    asks_city = "city" in query_terms

    ranked = []
    for pos, event in enumerate(eligible):
        content, canonical, aliases = fields[pos]
        score = content_scores[pos] + alias_scores[pos]
        matched = set()
        strong = False
        canonical_set = set(canonical)
        single_aliases = set()
        for alias in (event.get("attributes") or {}).get("aliases") or []:
            alias_tokens = _tokens(alias)
            if len(alias_tokens) == 1:
                single_aliases.add(alias_tokens[0])
        for term in query_terms:
            if term in canonical or term in aliases or term in content:
                matched.add(term)
                # Distinctive: the event is *about* this concept.
                if term in canonical_set or term in single_aliases:
                    strong = True
        for term, matches in fuzzy_map.items():
            if any(m in content or m in canonical or m in aliases for m in matches):
                matched.add(term)
                strong = True
                hit_docs = sum(
                    1
                    for c2, cn2, al2 in fields
                    if any(m in c2 or m in cn2 or m in al2 for m in matches)
                )
                idf = math.log(1 + (len(fields) - hit_docs + 0.5) / (hit_docs + 0.5))
                score += FUZZY_WEIGHT * idf
        if asks_city:
            text = (event.get("content") or "").lower()
            if "moved to" in text or "lives in" in text or "live in" in text:
                score += CITY_BOOST
                matched.add("city")
                strong = True
        ranked.append((event, score, len(matched), strong))

    ranked.sort(key=lambda item: (-item[1], item[0].get("sequence", 0)))
    if not ranked or ranked[0][1] <= 0:
        # Nothing scored: nothing supports the query.
        return []
    # Empty-result gate: answer [] unless some positively scored event is
    # plausible evidence (matches >= 2 query terms, or one distinctive
    # signal). A lone generic word match is a counter-signal trap, not
    # evidence.
    if not any(s > 0 and (m >= 2 or st) for _, s, m, st in ranked):
        return []

    return [event["id"] for event, score, _, _ in ranked if score > 0][:top_k]


def main(argv):
    if len(argv) >= 3:
        input_path, output_path = argv[1], argv[2]
        input_dir = os.path.dirname(input_path) or "."
        output_dir = os.path.dirname(output_path) or "."
        stem = os.path.basename(input_path)
    else:
        input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        try:
            names = sorted(
                name for name in os.listdir(input_dir) if name.endswith(".in")
            )
        except OSError:
            names = []
        if not names:
            try:
                names = sorted(
                    name
                    for name in os.listdir(input_dir)
                    if os.path.isfile(os.path.join(input_dir, name))
                )
            except OSError:
                names = []
        if not names:
            return 0
        input_path = os.path.join(input_dir, names[0])
        stem = names[0]
        output_path = None

    try:
        with open(input_path, "r", encoding="utf-8") as handle:
            case = json.load(handle)
    except (OSError, ValueError):
        case = None

    ids = retrieve(case) if isinstance(case, dict) else []

    if output_path is None:
        base = stem[:-3] if stem.endswith(".in") else os.path.splitext(stem)[0]
        output_path = os.path.join(output_dir, base + ".out")
    try:
        os.makedirs(output_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(ids))
    except OSError:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
