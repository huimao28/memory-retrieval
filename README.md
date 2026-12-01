# memory-retrieval

A hybrid lexical memory-retrieval system for the memeval challenge: given a
case of stored beliefs and conversation turns plus a query, return the ranked
evidence ids that support the answer — or `[]` when nothing does.

## Run

```
python3 main.py            # reads $MAKEFUN_INPUT_DIR/<id>.in, writes $MAKEFUN_OUTPUT_DIR/<id>.out
python3 main.py in.json out.json   # explicit paths (local testing)
```

Python 3.13, standard library only. No network, no state between cases.
One run takes ~0.05 s per case including interpreter startup.

## Method

1. **Eligibility filter** — memeval's gold rule: only the asking user's own
   events, not superseded/archived, not resolved, not open questions, not
   pinned, not `user:universal` scope, and in the query's scope. Pinned
   facts, open questions, universal preferences and superseded beliefs
   are never gold, so they are never returned as the only evidence.
2. **BM25** over event content, plus a second BM25 field over the event's
   `canonical_name` and `aliases` (alias tokens count triple). This is
   what solves alias resolution: "k8s" finds the Kubernetes belief whose
   content never says "k8s".
3. **Typo-tolerant matching** — a query term with no exact match is
   matched to corpus terms at Damerau-Levenshtein distance 1, requiring
   a shared 2-letter prefix so a real word ("mango") is not mistaken
   for another ("mongo"). Fixes "eror" and "typsecript".
4. **"Which city" pattern** — an event saying someone "moved to" /
   "lives in" a place answers where they live.
5. **Empty-result gate** — if the best event is only a weak single-word
   content match, answer `[]`. memeval fails a non-empty answer to a
   no-evidence case, so a lone generic match ("open" in "fails open",
   "error" for a repository-layer question) must not produce output.
   An event is plausible evidence when it matches at least two query
   terms, or one distinctive signal: a canonical-name component, a
   standalone alias, a typo correction, or the city pattern.

## Dev results (77 public cases)

- This system: **75/77 passed** — 44/44 cases with evidence, 31/33
  no-evidence cases (hidden-suite weighting: **98.4/100**).
- Built-in baselines on the same set: `bm25` 46/77, `recent` 11/77,
  `null` 33/77 (bm25 scores 65/100 on the hidden suite per the rules).

The two remaining dev misses are counter-signal traps that are
lexically indistinguishable from evidence cases (the same MongoDB
belief is gold for one phrasing of a query and a distractor for
another), so no further lexical tuning was applied — the ranker is
kept general rather than fitted to the public cases.
