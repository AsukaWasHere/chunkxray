# ChunkXRay Mathematical Reference

Every metric, fusion score, damage score, and failure verdict in ChunkXRay is deterministic and verifiable by hand.

---

## 1. Structural Damage Score (`audit/damage.py`)

Given `Document` structural blocks $B$ (`TABLE`, `CODE_FENCE`, `HEADING`) and `chunks` $C$:

1. **Broken Table (`HIGH`, weight `10.0`):** A `TABLE` block $b$ is flagged unless either:
   * At least one chunk fully contains it: $\exists c \in C : c_{\text{start}} \le b_{\text{start}} \land c_{\text{end}} \ge b_{\text{end}}$, **or**
   * All continuation chunks overlapping $b$ after the first have `split_table_with_header = True` and cut strictly on `\n` boundaries.
2. **Split Code Block (`HIGH`, weight `8.0`):** A `CODE_FENCE` block $b$ with no chunk fully containing $[b_{\text{start}}, b_{\text{end}})$.
3. **Orphaned Heading (`MEDIUM`, weight `5.0`):** A non-final `HEADING` block $h$ inside a chunk $c$ that contains zero non-whitespace characters in `doc.text[min(h.end_char, c.end_char) : c.end_char]`.
4. **Mid-Sentence Cut (`MEDIUM`, weight `2.0`):** Any chunk boundary (`c.start_char` or `c.end_char`) strictly inside a prose sentence span ($s_{\text{start}} < \text{cut} < s_{\text{end}}$), excluding tables, code fences, and headings, deduplicated by `cut_char`.
5. **Oversized Chunk (`MEDIUM`, weight `2.0`):** `c.char_count > config.resolved_max_atomic_chars` (default $\max(\text{chunk\_size} \times 2, 1200)$).
6. **Tiny Chunk (`LOW`, weight `1.0`):** `c.char_count < min_healthy_chars` (default `80`), skipped when the whole document itself has `< min_healthy_chars`.

$$\text{DamageScore} = 10\,\text{BrokenTables} + 8\,\text{SplitCode} + 5\,\text{OrphanHeadings} + 2\,\text{MidSentenceCuts} + 2\,\text{Oversized} + 1\,\text{Tiny}$$

---

## 2. Span Coverage & Answer Fragmentation (`eval/metrics.py`)

For a chunk $[c_{\text{start}}, c_{\text{end}})$ and a ground-truth evidence span $[e_{\text{start}}, e_{\text{end}})$ in the same `doc_id`:

$$\text{SpanCoverage}(c, e) = \frac{\max\bigl(0,\; \min(c_{\text{end}}, e_{\text{end}}) - \max(c_{\text{start}}, e_{\text{start}})\bigr)}{e_{\text{end}} - e_{\text{start}}} \in [0.0, 1.0]$$

* **Relevance Match:** Chunk $c$ counts as relevant to $e$ when $\text{SpanCoverage}(c, e) \ge \text{min\_coverage}$ (default `0.5`).
* **Best Span Coverage@K:** Average over all $e \in E$ of $\max_{c \in \text{hits}[:K]} \text{SpanCoverage}(c, e)$.
* **Answer Fragmentation Rate:** Fraction of queries where at least one evidence span $e$ has $\max_{c \in \text{all\_chunks}} \text{SpanCoverage}(c, e) < 1.0$ (no single chunk kept the full answer intact).

---

## 3. Retrieval Metrics: Recall@K, MRR, and Overlap-Safe NDCG@K

### Recall@K
$$\text{Recall}@K = \frac{\bigl|\{e \in E : \exists h \in \text{hits}[:K] \text{ matching } e\}\bigr|}{|E|}$$

### Mean Reciprocal Rank (MRR)
For a single query whose first relevant hit appears at 1-based position $r_1$, $\text{RR} = 1 / r_1$ (or `0.0` if unretrieved). Across $Q$ queries:
$$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \text{RR}(q)$$

### Graded NDCG@K with Per-Evidence Deduplication
$$\text{DCG}@K = \sum_{i=1}^{K} \frac{2^{\text{rel}_i} - 1}{\log_2(i + 1)}, \qquad \text{NDCG}@K = \frac{\text{DCG}@K}{\text{IDCG}@K}$$

**Why deduplication matters:** If overlapping chunks at Rank #1 and Rank #2 both match the *same* single evidence item $e$, naive NDCG would award gain twice—pushing $\text{DCG} > \text{IDCG}$ and $\text{NDCG} > 1.0$. ChunkXRay tracks `claimed_evidence` so each evidence item contributes gain at most once (at its highest-ranked match), guaranteeing $\text{NDCG}@K \in [0.0, 1.0]$.

### Worked 3-Query Hand Calculation (`K = 3`, single `rel = 1` item each)
1. **Query 1** (relevant at Rank #1): $\text{Recall@3}=1.0$, $\text{RR}=1.0$, $\text{DCG@3}=\frac{2^1-1}{\log_2(2)}=1.0$, $\text{IDCG@3}=1.0 \Rightarrow \text{NDCG@3}=1.0$.
2. **Query 2** (relevant at Rank #3): $\text{Recall@3}=1.0$, $\text{RR}=\frac{1}{3}\approx 0.3333$, $\text{DCG@3}=\frac{1}{\log_2(4)}=0.5 \Rightarrow \text{NDCG@3}=0.5$.
3. **Query 3** (no hit in top 3): $\text{Recall@3}=0.0$, $\text{RR}=0.0$, $\text{NDCG@3}=0.0$.
* **Means:** $\text{Recall@3}=0.6667$, $\text{MRR}=0.4444$, $\text{NDCG@3}=0.5000$.

---

## 4. Reciprocal Rank Fusion (RRF) (`retrieval/hybrid.py`)

BM25 scores (unbounded positive floats) and Cosine similarities ($[-1, 1]$) cannot be safely summed directly. RRF fuses 1-based channel ranks instead:

$$\text{RRF}(d) = \sum_{m \in \{\text{bm25}, \text{dense}\}} \frac{w_m}{k_{\text{rrf}} + \text{rank}_m(d)}$$

With standard $k_{\text{rrf}} = 60$ and equal weights $w=1.0$, a document ranked `#1` in BM25 and `#2` in Dense scores $\frac{1}{61} + \frac{1}{62} \approx 0.03252$, strictly beating a document appearing in only one channel at `#1` ($\frac{1}{61} \approx 0.01639$).

---

## 5. Root-Cause Classification Priority (`eval/diagnose.py`)

| Status / Order | `RootCauseCode` | Exact Trigger Condition |
| :--- | :--- | :--- |
| Fail (pre-check) | `unresolved_evidence` | Evidence `doc_id` or snippet could not be resolved in ingested docs. |
| Pass | `healthy` | Retrieved within `top_k`, `best_chunk_coverage >= 0.95`, and no overlapping broken table/code. |
| Degraded / Fail #1 | `broken_table_or_code` | Overlapping `BROKEN_TABLE` or `SPLIT_CODE_BLOCK` `DamageEvent`. |
| Degraded / Fail #2 | `answer_split_across_chunks` | `best_chunk_coverage < 0.95` across all chunks in document. |
| Fail #3 | `missing_heading_context` | Non-stopword query terms appear in governing parent heading but are absent from answer chunk's `retrieval_text`. |
| Fail #4 | `lexical_keyword_miss` | Active retriever $\ne$ `bm25` missed `top_k`, while `bm25_rank <= top_k`. |
| Fail #5 | `semantic_vocabulary_gap` | Active retriever $\ne$ `dense` missed `top_k`, while `dense_rank <= top_k`. |
| Fail #6 | `ranked_just_below_top_k` | Intact chunk ranked in `(top_k, probe_k]` (`probe_k = 20`). |
| Fail #7 | `retrieval_miss_other` | Honest fallback when none of the above signals explain the miss. |
