# Project: Streaming Latent Semantic Indexing — Incremental SVD Maintenance for an Evolving Document Index

## 0. Overview

You will design, analyze, and implement a system that maintains a **low-rank latent semantic representation** of a document collection that grows over time, without paying the full cost of recomputing the Singular Value Decomposition (SVD) from scratch every time new content arrives. The project requires:

1. A from-scratch implementation of the SVD algebra.
2. A library-based implementation for validation and large-scale experiments.
3. Design and analysis of an incremental update scheme, backed by perturbation theory.
4. A small end-to-end semantic search engine used as the evaluation harness.

The unifying object of study throughout is the SVD itself — matrix construction, indexing, and retrieval are only the *application layer* used to make the linear algebra concrete and measurable.

---

## 1. Intuitive Description of the Problem

Modern search and recommendation systems often need more than exact keyword matching: they need to capture *latent* semantic relationships between terms and documents — the fact that "car" and "automobile" refer to similar concepts, or that two documents are related even if they share few exact words. A classical way to do this is **Latent Semantic Analysis (LSA)**: represent the corpus as a term–document matrix, compute its SVD, and keep only the top-$k$ singular directions. This gives a compact "concept space" where semantically related terms and documents end up close to each other, and it is a direct consequence of the fact that the truncated SVD is the *best possible* low-rank approximation of the original matrix.

The catch is operational. Real corpora are not static: new documents (a new batch of emails, articles, product reviews, commits, forum posts) keep arriving. Recomputing the full SVD of the term–document matrix every time a new batch arrives is expensive, and at production scale (millions of documents) it may simply not be feasible to do it on every ingestion event.

This creates a genuine trade-off:

- Recomputing the SVD from scratch after every update gives you an always-exact, always-optimal representation, but at high and repeated computational cost.
- Never recomputing (only ever appending new information cheaply) is fast, but the representation could drift away from what the "true" SVD of the full accumulated matrix would look like, degrading retrieval quality silently.

This is conceptually the same tension you've seen in amortized data structures: you can rebuild a structure from scratch after every insertion (correct but slow), or you can patch it incrementally and only occasionally trigger a full rebuild once some notion of "imbalance" or "error" crosses a threshold (think scapegoat trees, global rebuilding, or periodic re-balancing strategies). Here, "imbalance" is replaced by a rigorous, provable notion of how far your maintained subspace has drifted from the true one — and this is where SVD perturbation theory enters.

Your task is to build a system that keeps a semantic index usable and bounded in error as the corpus grows, using SVD as the only real algorithmic engine, and to reason formally about the cost/error trade-off of your maintenance strategy.

---

## 2. Formal Problem Statement

### 2.1 Static setting

Let $X \in \mathbb{R}^{m \times n}$ be a term–document matrix ($m$ terms, $n$ documents), where $X_{ij}$ encodes some weighted frequency of term $i$ in document $j$ (e.g., raw counts, TF-IDF — the weighting scheme is not the focus of this project and you may pick any standard scheme).

The SVD of $X$ is
$$
X = U \Sigma V^{\top}, \qquad U \in \mathbb{R}^{m \times m},\ V \in \mathbb{R}^{n \times n},\ \Sigma \in \mathbb{R}^{m \times n} \text{ diagonal},
$$
with $U, V$ orthogonal and $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ the singular values on the diagonal of $\Sigma$.

The **rank-$k$ truncated SVD** is
$$
X_k = U_k \Sigma_k V_k^{\top}, \qquad U_k \in \mathbb{R}^{m\times k}, \ \Sigma_k \in \mathbb{R}^{k \times k}, \ V_k \in \mathbb{R}^{n \times k}.
$$

**Theorem (Eckart–Young–Mirsky).** Among all matrices of rank $\le k$, $X_k$ minimizes both $\|X - X_k\|_F$ and $\|X - X_k\|_2$.

You are expected to know how to state this precisely and to be able to justify it (proof or rigorous proof sketch is part of the deliverables, see §4).

### 2.2 Query projection ("folding-in")

Given the latent space defined by $(U_k, \Sigma_k, V_k)$, a new document (or query) vector $q \in \mathbb{R}^m$ (in the same term space as the rows of $X$) is mapped into the $k$-dimensional latent space by
$$
\hat{q} = \Sigma_k^{-1} U_k^{\top} q \in \mathbb{R}^k .
$$
Similarity between the projected query and documents is computed in this reduced space (e.g., cosine similarity between $\hat q$ and the rows of $V_k$, appropriately scaled).

### 2.3 Dynamic setting — the core problem

Documents arrive in batches over time. At step $t$, the accumulated matrix is
$$
X^{(t)} = \big[\, X^{(t-1)} \ \big|\ C^{(t)} \,\big] \in \mathbb{R}^{m \times n_t},
$$
where $C^{(t)} \in \mathbb{R}^{m \times b_t}$ is the new block of $b_t$ document columns appended at step $t$ (assume $m$, the vocabulary, is fixed and known in advance for simplicity — vocabulary growth is out of scope).

You maintain an approximate rank-$k$ factorization $\big(\tilde U^{(t)}, \tilde\Sigma^{(t)}, \tilde V^{(t)}\big)$ intended to approximate the true $X_k^{(t)}$ (the exact best rank-$k$ approximation of $X^{(t)}$ computed from scratch).

At every step $t$ you must choose one of two actions:

- **UPDATE**: cheaply incorporate $C^{(t)}$ into the existing factorization to obtain $\big(\tilde U^{(t)}, \tilde\Sigma^{(t)}, \tilde V^{(t)}\big)$ from $\big(\tilde U^{(t-1)}, \tilde\Sigma^{(t-1)}, \tilde V^{(t-1)}\big)$ and $C^{(t)}$, without touching $X^{(t-1)}$'s columns directly.
- **REBUILD**: compute the exact rank-$k$ SVD of the full $X^{(t)}$ from scratch.

Define the following error/drift measures at each step $t$:

- **Reconstruction drift**: $\big\| X^{(t)} - \tilde U^{(t)} \tilde\Sigma^{(t)} (\tilde V^{(t)})^{\top} \big\|_F$, compared against the optimal $\|X^{(t)} - X_k^{(t)}\|_F$.
- **Spectral drift**: for each $i \le k$, $\big|\sigma_i(X^{(t)}) - \tilde\sigma_i^{(t)}\big|$, to be related to a Weyl-type inequality for singular values.
- **Subspace drift**: the principal angles between $\operatorname{col}(\tilde U^{(t)})$ and $\operatorname{col}(U_k^{(t)})$ (largest principal angle $\theta_{\max}$), to be related to a Davis–Kahan-type $\sin\Theta$ bound.

### 2.4 The scheduling problem (the "interesting" part)

Formally define and study a **policy** $\pi$ that, at every step $t$, chooses UPDATE or REBUILD based only on information available up to step $t$ (batch sizes seen so far, tracked/estimated drift, computational budget), such that:

$$
\max_t \big(\text{drift metric at } t\big) \le \varepsilon \quad \text{(a global error guarantee)}
$$

while minimizing the total computational cost accumulated over a stream of $T$ steps, compared against the two baselines "always REBUILD" and "always UPDATE, never rebuild."

You are asked to:
- Propose at least one non-trivial policy $\pi$.
- Analyze it (worst case and/or amortized cost, in the same spirit as amortized analysis of rebuilding data structures).
- Justify, using the perturbation-theoretic bounds from §2.3, why your policy provides the guarantee it claims to provide (or empirically characterize the gap if you cannot prove it exactly).
- Compare it empirically against the two baselines on a real corpus, in terms of retrieval quality over time, drift, and cumulative computational cost.

No specific update algorithm or scheduling policy is prescribed — designing, justifying and evaluating them is the central intellectual task of this project.

---

## 3. System Requirements

### 3.1 From-scratch SVD

Implement your own routine to compute the SVD (full or thin/economy) of a general real matrix, from first principles (you may use any classical numerical linear algebra technique of your choice; the choice and justification of the method is part of the exercise). Your implementation must be validated against a test suite you design yourself, at minimum checking:

- Orthogonality of $U$ and $V$ (columns orthonormal within a numerical tolerance).
- Reconstruction accuracy $\|X - U\Sigma V^{\top}\|_F$ for random matrices of varying size, rank, and condition number.
- Agreement of singular values with a trusted library implementation (careful: **columns of $U$/$V$ are only unique up to sign, and up to rotation within blocks of equal singular values** — your validation strategy must correctly account for this rather than doing a naive element-wise comparison).
- Behavior on adversarial/edge cases: rank-deficient matrices, near-duplicate rows/columns, ill-conditioned matrices, rectangular matrices with $m \gg n$ and $n \gg m$.
- Empirical runtime scaling vs. matrix size, compared to the theoretical complexity of the method you chose.

### 3.2 Library-based implementation

Reimplement the static pipeline (§2.1–§2.2) using a numerical library, and use this version as your reference oracle and for any experiment where scale makes your own implementation impractical.

Recommended tools (Python ecosystem):

- **`numpy.linalg.svd`** / **`scipy.linalg.svd`** — dense, full/economy SVD; use for validating your from-scratch implementation and for small-to-medium matrices.
- **`scipy.sparse.linalg.svds`** — Lanczos/ARPACK-based partial SVD; appropriate once your term–document matrix is sparse and only the top-$k$ singular triplets are needed.
- **`sklearn.decomposition.TruncatedSVD`** — randomized truncated SVD, well suited to large sparse term–document matrices; useful as a scalable baseline for the "REBUILD" branch of your experiments.

You are free to also consult a production-grade streaming/incremental LSA library purely as an external point of comparison *after* you have your own working system (e.g., to sanity-check retrieval quality on a known corpus) — but the incremental update and scheduling logic themselves should be your own design, not copied from any library's internals.

### 3.3 Corpus and evaluation harness

Build a minimal search engine on top of your factorization:

- Ingest a text corpus as a stream of batches (you control batch size and arrival schedule as an experimental parameter).
- Support arbitrary free-text queries via folding-in (§2.2).
- Return top-$k$ most similar documents by cosine similarity in latent space.
- Evaluate retrieval quality using standard IR metrics (e.g., Precision@k, MAP, or NDCG) against a labeled relevance judgment set.

**Suggested datasets** (classic IR test collections with ground-truth relevance judgments, well suited to LSA-style evaluation and small enough to iterate on quickly):
- Cranfield collection
- CISI collection
- Alternatively, `sklearn.datasets.fetch_20newsgroups` for a larger, less rigorously labeled corpus useful for scale/performance experiments (retrieval-quality evaluation here would need to rely on category labels as a relevance proxy).

You may additionally generate **synthetic random matrices with controlled rank, noise level, and condition number** to test the perturbation-theoretic bounds of §2.3 in a fully controlled setting, independent of any linguistic corpus.

---

## 4. Deliverables

1. **From-scratch SVD module** with its own test suite (§3.1) and a short write-up justifying the chosen numerical method and discussing its numerical stability and complexity.
2. **Library-based static pipeline** (term–document matrix → truncated SVD → folding-in → retrieval), used as validation oracle and scale baseline.
3. **Incremental update mechanism** for appending new document batches, with a clear formal description of what it computes and why it is cheaper than a full rebuild (asymptotically and/or empirically).
4. **Perturbation analysis**: state precisely (and either prove or empirically validate) a Weyl-type bound on singular value drift and a Davis–Kahan-type bound on subspace drift, and use them to justify error guarantees for your incremental scheme.
5. **Scheduling policy** for UPDATE vs. REBUILD (§2.4), with a cost/error analysis and empirical comparison against the two baselines.
6. **End-to-end evaluation**: retrieval quality (IR metrics) and computational cost over a simulated stream of document arrivals, for your policy vs. baselines, plus the controlled synthetic experiments validating the perturbation bounds.
7. **Written report** integrating theory (proofs/derivations) and experiments (plots, tables), explicitly discussing the trade-offs you found and where your theoretical bounds were tight vs. loose in practice.

---

## 5. Theoretical Questions You Should Be Able to Answer by the End

- Prove (or give a rigorous proof sketch of) the Eckart–Young–Mirsky theorem, and explain precisely why it justifies truncating the SVD for compression/denoising/latent-semantic purposes.
- Explain the relationship between the SVD of $X$ and the eigendecompositions of $X^{\top}X$ and $XX^{\top}$, and how this relationship shows up (or is deliberately avoided, for numerical stability reasons) in the method you implemented in §3.1.
- Explain precisely in what sense the SVD is unique, and in what sense it is not (sign ambiguity, rotational ambiguity within repeated singular value blocks), and how this affected your validation strategy.
- Define the condition number of $X$ in terms of its singular values, and discuss how ill-conditioning affects both your from-scratch algorithm and the library implementation differently.
- State Weyl's inequality for singular values and the Davis–Kahan $\sin\Theta$ theorem precisely, and explain exactly how each one is used to certify (or bound the failure of) your incremental update scheme.
- Discuss the analogy (and the disanalogies) between your UPDATE/REBUILD scheduling problem and amortized rebuilding strategies in data structures you are familiar with from competitive programming.

---

## 6. Suggested Report Structure

1. Introduction & motivation (informal, situates the problem).
2. Formal definitions and theoretical background (SVD, truncated SVD, Eckart–Young, perturbation theorems — stated precisely, proofs in appendix if long).
3. From-scratch SVD implementation: method choice, correctness tests, stability/complexity discussion.
4. Library-based pipeline and validation against your implementation.
5. Incremental update design and its analysis.
6. Scheduling policy design and analysis.
7. Experiments: synthetic perturbation validation, retrieval quality over time, cost comparison against baselines.
8. Discussion: where theory and practice agreed/disagreed, limitations, possible extensions (e.g., handling document *removal*/*downdating*, vocabulary growth, weighted re-decay of old documents).

---

## 7. Suggested Extensions (optional, for extra depth)

- **Downdating**: handle removal of documents from the index (harder than appending, since it corresponds to removing rows/columns from an already-factorized matrix rather than adding them).
- **Weighted/decaying corpora**: give more recent documents more influence, and study how this interacts with your drift bounds.
- **Alternative similarity spaces**: compare retrieval quality using the latent space vs. a raw TF-IDF cosine-similarity baseline (no dimensionality reduction) as a sanity-check baseline for "does the SVD step help at all, and by how much."
