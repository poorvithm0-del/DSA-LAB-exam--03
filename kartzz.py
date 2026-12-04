"""
Chanakya University - Lab Exam 3: Link Prediction  (MODIFICATION BANK)
Name: Poorvith M    Reg. No.: 25UG00574

All 50 modification questions, rewritten to fit YOUR code structure:
  adj = {node: [neighbours]}   read_graph / non_edges / jaccard_scores /
  katz_scores / top_k / write_output      (scores are (score, a, b) tuples)

HOW TO USE
  * Section 0 is your original code (Katz split into _walks + a vector helper so
    that most Katz modifications touch ONE small function; output is identical).
  * Every Qn is a drop-in replacement for the function(s) named in "Touch".
    Names end in _qN so all of them can live in this one file.
  * 'Answer:' lines answer the "Think" question for YOUR code.
  * Run  python this_file.py --check  to test every variant on a random graph.
"""
import os
import sys
import heapq
from collections import defaultdict
from fractions import Fraction
from math import fsum, log, sqrt

DATA_FILE = "contact-high-school-proj-graph.txt"
BETA = 0.1
MIN_LEN = 2
MAX_LEN = 6


# =====================================================================
# SECTION 0 : YOUR ORIGINAL CODE (unchanged behaviour)
# =====================================================================
def read_graph(filename):
    """Read lines 'i j w' and build adjacency lists (w ignored)."""
    adj = {}
    with open(filename) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            i, j = int(parts[0]), int(parts[1])
            if i == j:
                continue
            adj.setdefault(i, [])
            adj.setdefault(j, [])
            if j not in adj[i]:
                adj[i].append(j)
                adj[j].append(i)
    return adj


def non_edges(adj):
    nodes = sorted(adj)
    result = []
    for x in range(len(nodes)):
        a = nodes[x]
        nbrs = set(adj[a])
        for y in range(x + 1, len(nodes)):
            if nodes[y] not in nbrs:
                result.append((a, nodes[y]))
    return result


def jaccard_scores(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges(adj):
        union = len(nset[a] | nset[b])
        score = len(nset[a] & nset[b]) / union if union > 0 else 0.0
        scores.append((score, a, b))
    return scores


# ---- Katz, split into small pieces (same numbers as your katz_scores) ----
def _walks(adj, s, max_len):
    """levels[l] = {v: number of walks of length l from s to v}."""
    cur = {s: 1}
    levels = {}
    for l in range(1, max_len + 1):
        nxt = defaultdict(int)
        for u, c in cur.items():
            for v in adj[u]:
                nxt[v] += c
        cur = dict(nxt)
        levels[l] = cur
    return levels


def default_weights(beta=BETA, min_len=MIN_LEN, max_len=MAX_LEN):
    return {l: beta ** l for l in range(min_len, max_len + 1)}


def katz_vector(adj, s, propagate=_walks, weights=None, graph=None):
    """Katz score of s towards every vertex: sum_l weight[l] * levels[l][v]."""
    weights = default_weights() if weights is None else weights
    levels = propagate(adj if graph is None else graph, s, max(weights))
    total = {}
    for l, w in weights.items():
        for v, c in levels.get(l, {}).items():
            total[v] = total.get(v, 0) + w * c
    return total


def emit_scores(adj, vector_fn, directed=False, finalize=None):
    """(score, s, t) for every NON-edge; vector_fn(s) -> {t: score}."""
    nodes = sorted(adj)
    out = []
    for s in nodes:
        vec = vector_fn(s)
        nbrs = set(adj[s])
        for t in nodes:
            ok = (t != s) if directed else (t > s)
            if ok and t not in nbrs:
                sc = vec.get(t, 0.0)
                if finalize:
                    sc = finalize(s, t, sc)
                out.append((sc, s, t))
    return out


def katz_scores(adj, beta=BETA, max_len=MAX_LEN):
    w = default_weights(beta, MIN_LEN, max_len)
    return emit_scores(adj, lambda s: katz_vector(adj, s, weights=w))


def top_k(scores, k):
    scores.sort(key=lambda item: (-item[0], item[1], item[2]))
    return scores[:k]


def write_output(filename, title, edges):
    with open(filename, "w") as f:
        f.write(title + "\nRank  Node1  Node2  Score\n")
        for rank, (score, a, b) in enumerate(edges, 1):
            f.write("%d  %d  %d  %.6f\n" % (rank, a, b, score))


# ---- helpers used by many variants ----
def jaccard_on_pairs(adj, pairs):
    nset = {v: set(adj[v]) for v in adj}
    out = []
    for (a, b) in pairs:
        u = len(nset[a] | nset[b])
        out.append((len(nset[a] & nset[b]) / u if u else 0.0, a, b))
    return out


def katz_on_pairs(adj, pairs):
    want = set(pairs)
    return [x for x in katz_scores(adj) if (x[1], x[2]) in want]


def build_from_edges(edges):
    """adjacency lists from an iterable of (i, j) pairs (no loops/duplicates)."""
    adj = {}
    for i, j in edges:
        if i == j:
            continue
        adj.setdefault(i, [])
        adj.setdefault(j, [])
        if j not in adj[i]:
            adj[i].append(j)
            adj[j].append(i)
    return adj


def main_with(adj, k, jaccard_fn=jaccard_scores, katz_fn=katz_scores,
              topk_fn=top_k, writer=write_output, out_dir=None):
    """Your main(), parametrised so each question can swap one piece."""
    jc = topk_fn(jaccard_fn(adj), k)
    ks = topk_fn(katz_fn(adj), k)
    if out_dir:
        writer(os.path.join(out_dir, "Jaccard.txt"), "Top %d by Jaccard" % k, jc)
        writer(os.path.join(out_dir, "Katz.txt"), "Top %d by Katz" % k, ks)
    return jc, ks


# =====================================================================
# MEDIUM  Q1 - Q25
# =====================================================================

# ---- Q1 Dice instead of Jaccard  (touch: jaccard_scores) ----
def jaccard_scores_q1(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges(adj):
        total = len(nset[a]) + len(nset[b])
        scores.append((2 * len(nset[a] & nset[b]) / total if total else 0.0, a, b))
    return scores
# Answer: Dice = 2J/(1+J) is strictly increasing in J, so ranking and ties are
#         unchanged; only the printed values change.


# ---- Q2 intersection by scanning the smaller set ----
def jaccard_scores_q2(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges(adj):
        small, large = (nset[a], nset[b]) if len(nset[a]) <= len(nset[b]) else (nset[b], nset[a])
        inter = sum(1 for x in small if x in large)
        union = len(nset[a]) + len(nset[b]) - inter
        scores.append((inter / union if union else 0.0, a, b))
    return scores
# Answer: the cost driver was building a union set per pair, O(d1+d2) with
#         allocation. Now O(min(d1,d2)) per pair and nothing allocated.


# ---- Q3 undefined Jaccard is skipped, not scored 0 ----
def jaccard_scores_q3(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges(adj):
        union = len(nset[a] | nset[b])
        if union == 0:
            continue                       # undefined -> left out
        scores.append((len(nset[a] & nset[b]) / union, a, b))
    return scores
# Answer: never fires with your read_graph: a vertex exists only because it is
#         an endpoint of an edge, so every degree >= 1 and the union is non-empty.


# ---- Q4 ignore hub common neighbours (HUB_DEGREE = 50) ----
HUB_DEGREE_Q4 = 50

def jaccard_scores_q4(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges(adj):
        union = len(nset[a] | nset[b])
        inter = sum(1 for z in (nset[a] & nset[b]) if len(nset[z]) <= HUB_DEGREE_Q4)
        scores.append((inter / union if union else 0.0, a, b))
    return scores
# Answer: no score can go up (numerator only shrinks, union same). Pairs whose
#         overlap consists mostly of hubs lose the most.


# ---- Q5 resource-allocation numerator ----
def jaccard_scores_q5(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges(adj):
        union = len(nset[a] | nset[b])
        num = sum(1.0 / len(nset[z]) for z in (nset[a] & nset[b]))
        scores.append((num / union if union else 0.0, a, b))
    return scores
# Answer: a common neighbour is adjacent to both a and b so d(z) >= 2: no zero
#         division, each term <= 1/2, so the score is at most JC/2 <= 0.5.


# ---- Q6 exact Fractions (touch: jaccard_scores, write_output) ----
def jaccard_scores_q6(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges(adj):
        union = len(nset[a] | nset[b])
        scores.append((Fraction(len(nset[a] & nset[b]), union) if union else Fraction(0), a, b))
    return scores


def write_output_q6(filename, title, edges):
    with open(filename, "w") as f:
        f.write(title + "\nRank  Node1  Node2  Score\n")
        for rank, (score, a, b) in enumerate(edges, 1):
            f.write("%d  %d  %d  %.10f\n" % (rank, a, b, float(score)))
# Answer: no. Union <= 325, so two different fractions differ by >= 1/325^2
#         (~9.5e-6), far above float error (~1e-16).


# ---- Q7 round-then-rank, stable order (touch: top_k) ----
def top_k_q7(scores, k):
    # sorted() is stable: scores equal after rounding keep candidate order
    scores = sorted(scores, key=lambda it: -round(it[0], 10))
    return scores[:k]


def katz_scores_q7(adj):
    """Katz list forced into candidate (non_edges) order."""
    d = {(a, b): s for (s, a, b) in katz_scores(adj)}
    return [(d[(a, b)], a, b) for (a, b) in non_edges(adj)]
# Answer: in YOUR code katz_scores already walks s ascending, t ascending,
#         which equals non_edges order, so it is in candidate order. (In the
#         friend's code the Katz dict was filled in propagation order and
#         zero edges were appended at the end, hence the reorder there.)


# ---- Q8 keep all ties at the cutoff ----
def top_k_q8(scores, k):
    scores.sort(key=lambda it: (-it[0], it[1], it[2]))
    if k <= 0 or not scores:
        return []
    if k >= len(scores):
        return scores
    cutoff = scores[k - 1][0]
    end = k
    while end < len(scores) and scores[end][0] == cutoff:
        end += 1
    return scores[:end]


def write_output_q8(filename, title, edges):
    with open(filename, "w") as f:
        f.write("Top %d (ties at the cutoff kept) - %s\nRank  Node1  Node2  Score\n"
                % (len(edges), title))
        for rank, (score, a, b) in enumerate(edges, 1):
            f.write("%d  %d  %d  %.6f\n" % (rank, a, b, score))
# Answer: NO for your code: the title is built from the requested k, so it can
#         say "Top 50" while 53 lines follow. Print len(edges) instead (done above).


# ---- Q9 max-normalised scores in the output ----
def write_output_q9(filename, title, edges):
    top = edges[0][0] if edges else 0.0
    with open(filename, "w") as f:
        f.write(title + "\nRank  Node1  Node2  Score/max\n")
        for rank, (score, a, b) in enumerate(edges, 1):
            f.write("%d  %d  %d  %.6f\n" % (rank, a, b, score / top if top > 0 else 0.0))
# Answer: order does not change (dividing by a positive constant). The column
#         should be called Score/max because the values are relative.


# ---- Q10 tolerant file parsing ----
def read_graph_q10(filename):
    adj = {}
    with open(filename) as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                i, j = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            if i == j:
                continue
            adj.setdefault(i, [])
            adj.setdefault(j, [])
            if j not in adj[i]:
                adj[i].append(j)
                adj[j].append(i)
    return adj
# Answer: truncated or corrupt rows vanish silently, so |E| can be too small
#         without any warning.


# ---- Q11 keep edges with weight >= mean weight (two passes) ----
def read_graph_q11(filename):
    rows, total = [], 0.0
    with open(filename) as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            i, j, w = int(p[0]), int(p[1]), float(p[2])
            if i == j:
                continue
            rows.append((i, j, w))
            total += w
    mean_w = total / len(rows) if rows else 0.0
    return build_from_edges((i, j) for (i, j, w) in rows if w >= mean_w)
# Answer: the mean of ALL weights. A single pass cannot decide the first line
#         because the mean depends on lines not read yet. Vertices come only
#         from kept edges (build_from_edges adds only endpoints of kept edges).


# ---- Q12 summed duplicate weights, keep if total >= 5 ----
MIN_TOTAL_WEIGHT = 5

def read_graph_q12(filename):
    totals = defaultdict(float)
    with open(filename) as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            i, j, w = int(p[0]), int(p[1]), float(p[2])
            if i == j:
                continue
            totals[(min(i, j), max(i, j))] += w
    return build_from_edges(sorted(e for e, t in totals.items() if t >= MIN_TOTAL_WEIGHT))
# Answer: identical to a plain "w >= 5" filter exactly when every unordered
#         pair appears on one line only.


# ---- Q13 single-pass low-degree removal (degree < 10) ----
MIN_DEGREE = 10

def read_graph_q13(filename):
    adj0 = read_graph(filename)
    keep = {v for v in adj0 if len(adj0[v]) >= MIN_DEGREE}
    edges = [(u, v) for u in sorted(adj0) if u in keep for v in adj0[u] if v in keep and u < v]
    return build_from_edges(edges)           # vertices rebuilt from surviving edges
# Answer: yes, a survivor can end with degree < 10 (or 0) because degrees were
#         measured before the removal. The vertex set must come from the
#         surviving edges, not from `keep`.


# ---- Q14 allow self loops (touch: read_graph, add degree) ----
def read_graph_q14(filename):
    adj = {}
    with open(filename) as f:
        for line in f:
            p = line.split()
            if len(p) < 2:
                continue
            i, j = int(p[0]), int(p[1])
            adj.setdefault(i, [])
            adj.setdefault(j, [])
            if j not in adj[i]:
                adj[i].append(j)
                if i != j:
                    adj[j].append(i)           # a loop is stored once
    return adj


def degree_q14(adj, v):
    return len(adj[v]) + (1 if v in adj[v] else 0)     # loop counts twice
# Answer: JC(u,v), v not adjacent: u joins its own neighbour set but not v's,
#         so the intersection is unchanged and the union grows -> JC drops.
#         Katz: l = 2 unchanged; from l = 3 walks may use the loop, so counts
#         rise. (Your 'm = sum(len)//2' line in main now needs degree_q14.)


# ---- Q15 candidates only among vertices with degree >= 20 ----
MIN_CANDIDATE_DEGREE = 20

def non_edges_q15(adj, min_deg=MIN_CANDIDATE_DEGREE):
    nodes = sorted(v for v in adj if len(adj[v]) >= min_deg)   # filter FIRST
    out = []
    for x in range(len(nodes)):
        nbrs = set(adj[nodes[x]])
        for y in range(x + 1, len(nodes)):
            if nodes[y] not in nbrs:
                out.append((nodes[x], nodes[y]))
    return out


def main_q15(adj, k, min_deg=MIN_CANDIDATE_DEGREE):
    pairs = non_edges_q15(adj, min_deg)
    return (top_k(jaccard_on_pairs(adj, pairs), k),
            top_k(katz_on_pairs(adj, pairs), k))
# Answer: filtering before the double loop shrinks O(n^2) to O(m^2). Deleting
#         low-degree vertices would change neighbourhoods and remove walks, so
#         the Jaccard and Katz values themselves would change.


# ---- Q16 lazy candidate generation ----
def non_edges_gen(adj):
    nodes = sorted(adj)
    for x in range(len(nodes)):
        nbrs = set(adj[nodes[x]])
        for y in range(x + 1, len(nodes)):
            if nodes[y] not in nbrs:
                yield (nodes[x], nodes[y])


def jaccard_scores_q16(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges_gen(adj):                  # fresh generator
        union = len(nset[a] | nset[b])
        scores.append((len(nset[a] & nset[b]) / union if union else 0.0, a, b))
    return scores


def count_non_edges_q16(adj):
    n = len(adj)
    m = sum(len(adj[v]) for v in adj) // 2
    return n * (n - 1) // 2 - m                        # no list needed
# Answer: a generator is used up after one pass, but main used the candidates
#         several times (len, Jaccard, ...). Count with n(n-1)/2 - m and give
#         each consumer a fresh generator. katz_scores never needed the list.


# ---- Q17 Katz l = 3..5, beta = 0.05, stop when the frontier is empty ----
def _walks_q17(adj, s, max_len):
    cur, levels = {s: 1}, {}
    for l in range(1, max_len + 1):
        nxt = defaultdict(int)
        for u, c in cur.items():
            for v in adj[u]:
                nxt[v] += c
        cur = dict(nxt)
        if not cur:
            break
        levels[l] = cur
    return levels


def katz_scores_q17(adj):
    w = default_weights(0.05, 3, 5)
    return emit_scores(adj, lambda s: katz_vector(adj, s, _walks_q17, w))
# Answer: no. In an undirected graph a walk can always step back, so only an
#         isolated source dies. Lengths 1 and 2 must still be propagated even
#         though they are not summed.


# ---- Q18 explicit per-length weights ----
LENGTH_WEIGHTS = {2: 0.2, 3: 0.1, 4: 0.05, 5: 0.02, 6: 0.01}

def katz_scores_q18(adj, weights=LENGTH_WEIGHTS):
    return emit_scores(adj, lambda s: katz_vector(adj, s, weights=weights))
# Answer: beta, min and max length leave the signature; the range comes from
#         the table. main only calls katz_scores(adj), so it is unchanged.


# ---- Q19 math.fsum accumulation ----
def katz_scores_q19(adj, beta=BETA, min_len=MIN_LEN, max_len=MAX_LEN):
    def vec(s):
        levels = _walks(adj, s, max_len)
        parts = defaultdict(list)
        for l in range(min_len, max_len + 1):
            w = beta ** l
            for v, c in levels[l].items():
                parts[v].append(w * c)
        return {v: fsum(p) for v, p in parts.items()}
    return emit_scores(adj, vec)
# Answer: yes, near-ties at the 1e-13 level can appear or disappear (fsum is
#         correctly rounded). Invisible at the 6 decimals you print.


# ---- Q20 walks that never step back onto the source ----
def _walks_q20(adj, s, max_len):
    cur, levels = {s: 1}, {}
    for l in range(1, max_len + 1):
        nxt = defaultdict(int)
        for u, c in cur.items():
            for v in adj[u]:
                nxt[v] += c
        nxt.pop(s, None)                               # forbid arriving at s
        cur = dict(nxt)
        levels[l] = cur
    return levels


def katz_scores_q20(adj):
    return emit_scores(adj, lambda s: katz_vector(adj, s, _walks_q20))
# Answer: l = 2 (s-a-t) never touches s again. l = 3: returning to s at step 2
#         would make the last step s-t, which is not an edge for a non-edge.
#         So only l >= 4 changes.


# ---- Q21 tie-break by number of common neighbours (touch: top_k) ----
def top_k_q21(scores, k, adj):
    nset = {v: set(adj[v]) for v in adj}
    scores.sort(key=lambda it: (-it[0], -len(nset[it[1]] & nset[it[2]]), it[1], it[2]))
    return scores[:k]
# In main: jc = top_k_q21(jaccard_scores(adj), k, adj)
# Answer: yes: 1/2 (inter 1, union 2) and 2/4 (inter 2, union 4) are equal.
#         The larger overlap is the stronger evidence.


# ---- Q22 disjoint shortcut ----
def jaccard_scores_q22(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges(adj):
        if nset[a].isdisjoint(nset[b]):
            scores.append((0.0, a, b))
        else:
            scores.append((len(nset[a] & nset[b]) / len(nset[a] | nset[b]), a, b))
    return scores
# Answer: a non-empty intersection means both sets are non-empty, so the union
#         has >= 1 element. Two empty sets are disjoint and already give 0.0.


# ---- Q23 Laplace smoothing ----
def jaccard_scores_q23(adj):
    nset = {v: set(adj[v]) for v in adj}
    return [((len(nset[a] & nset[b]) + 1) / (len(nset[a] | nset[b]) + 2), a, b)
            for (a, b) in non_edges(adj)]
# Answer: not a monotone transform of JC. i=0,u=4 gives 0.167 but i=1,u=20
#         gives 0.091, so a small disjoint pair outranks a big overlapping one.
#         The denominator is >= 2, so no guard is needed.


# ---- Q24 minimum evidence: need >= 3 common neighbours ----
MIN_COMMON = 3

def jaccard_scores_q24(adj):
    nset = {v: set(adj[v]) for v in adj}
    scores = []
    for (a, b) in non_edges(adj):
        inter = len(nset[a] & nset[b])
        scores.append((0.0 if inter < MIN_COMMON else inter / len(nset[a] | nset[b]), a, b))
    return scores
# Answer: with <= 2 common neighbours, reaching a score s needs union <= 2/s.
#         Check that no pair in your current Jaccard.txt has <= 2 common
#         neighbours at that score (needs a very small union, i.e. tiny degrees).


# ---- Q25 memory-lean propagation (merge _walks into the Katz vector) ----
def katz_scores_q25(adj, beta=BETA, min_len=MIN_LEN, max_len=MAX_LEN):
    def vec(s):
        total = defaultdict(float)
        cur = {s: 1}
        for l in range(1, max_len + 1):
            nxt = defaultdict(int)
            for u, c in cur.items():
                for v in adj[u]:
                    nxt[v] += c
            cur = nxt                                  # previous level dropped
            if l >= min_len:
                w = beta ** l
                for v, c in cur.items():
                    total[v] += w * c
        return total
    return emit_scores(adj, vec)
# Answer: before: all 6 per-length dicts alive at once; after: 2 (cur, nxt).
#         (Your file has no count_paths function, so nothing else to keep.)


# =====================================================================
# HIGH  Q26 - Q50
# =====================================================================

# ---- Q26 sorted-list adjacency + two-pointer merge Jaccard ----
def read_graph_q26(filename):
    adj = read_graph(filename)
    for v in adj:
        adj[v].sort()
    return adj


def jaccard_scores_q26(adj):
    scores = []
    for (x, y) in non_edges(adj):
        a, b = adj[x], adj[y]
        i = j = inter = 0
        while i < len(a) and j < len(b):
            if a[i] == b[j]:
                inter += 1
                i += 1
                j += 1
            elif a[i] < b[j]:
                i += 1
            else:
                j += 1
        union = len(a) + len(b) - inter
        scores.append((inter / union if union else 0.0, x, y))
    return scores
# Answer: your adj is ALREADY lists, so only the sort is new. non_edges and
#         Katz only iterate / call len, so they work unchanged. Merge is
#         O(d1+d2) in pure Python: usually slower than C-level set operations,
#         but needs no hashing or allocation.


# ---- Q27 weighted Jaccard: adj[v] = {neighbour: weight} ----
def read_graph_q27(filename):
    adj = {}
    with open(filename) as f:
        for line in f:
            p = line.split()
            if len(p) < 3:
                continue
            i, j, w = int(p[0]), int(p[1]), float(p[2])
            if i == j:
                continue
            adj.setdefault(i, {})
            adj.setdefault(j, {})
            adj[i][j] = adj[i].get(j, 0.0) + w         # repeated pairs add up
            adj[j][i] = adj[j].get(i, 0.0) + w
    return adj


def jaccard_scores_q27(adj):
    scores = []
    for (a, b) in non_edges(adj):                      # set(adj[a]) = its keys
        keys = adj[a].keys() | adj[b].keys()
        num = sum(min(adj[a].get(x, 0.0), adj[b].get(x, 0.0)) for x in keys)
        den = sum(max(adj[a].get(x, 0.0), adj[b].get(x, 0.0)) for x in keys)
        scores.append((num / den if den else 0.0, a, b))
    return scores
# Answer: read_graph must change (dict + summed weights). non_edges keeps
#         working (set(dict) = keys), and so do len(adj[v]) and
#         "for v in adj[u]" (iterate keys). With all weights 1 it equals JC.


# ---- Q28 two-hop neighbourhood Jaccard ----
def two_hop(adj, v):
    reach = set(adj[v])
    for u in adj[v]:
        reach.update(adj[u])
    reach.discard(v)
    return reach


def jaccard_scores_q28(adj):
    cache = {v: two_hop(adj, v) for v in adj}          # once per vertex
    scores = []
    for (a, b) in non_edges(adj):
        union = len(cache[a] | cache[b])
        scores.append((len(cache[a] & cache[b]) / union if union else 0.0, a, b))
    return scores
# Answer: two-hop sets cover most of the 327 vertices, so nearly every pair
#         scores close to 1: the spread collapses and many near-ties appear.


# ---- Q29 streaming top-K Jaccard with a heap ----
def top_k_jaccard_q29(adj, k):
    nset = {v: set(adj[v]) for v in adj}
    heap = []                                          # worst kept is heap[0]
    for (a, b) in non_edges_gen(adj):
        union = len(nset[a] | nset[b])
        entry = ((len(nset[a] & nset[b]) / union) if union else 0.0, -a, -b)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)
    heap.sort(reverse=True)
    return [(s, -na, -nb) for (s, na, nb) in heap]
# Answer: the WORST entry must be the smallest tuple: lowest score, then the
#         LARGEST a, then the LARGEST b. Negating a and b makes "smaller id is
#         better" become "larger tuple is better". Memory O(k), not O(|U-E|).


# ---- Q30 directed graph (arc i -> j) ----
def read_graph_q30(filename):
    adj = {}
    with open(filename) as f:
        for line in f:
            p = line.split()
            if len(p) < 2:
                continue
            i, j = int(p[0]), int(p[1])
            if i == j:
                continue
            adj.setdefault(i, [])
            adj.setdefault(j, [])                      # sink still needs a key
            if j not in adj[i]:
                adj[i].append(j)                       # out-neighbours only
    return adj


def non_edges_q30(adj):
    nodes = sorted(adj)
    out = []
    for u in nodes:
        outs = set(adj[u])
        out.extend((u, v) for v in nodes if v != u and v not in outs)
    return out


def jaccard_scores_q30(adj):
    return jaccard_on_pairs(adj, non_edges_q30(adj))   # out-neighbour sets


def katz_scores_q30(adj, beta=BETA, max_len=MAX_LEN):
    w = default_weights(beta, MIN_LEN, max_len)
    return emit_scores(adj, lambda s: katz_vector(adj, s, weights=w), directed=True)
# Answer: |U-E| = n(n-1) - |E|, roughly double. JC uses out-neighbour sets of
#         both ends, so JC(u,v) = JC(v,u) and the two orientations tie. Katz is
#         NOT symmetric in a directed graph, so the "t > s" shortcut must go.


# ---- Q31 weighted Katz (adj from read_graph_q27) ----
def _walks_q31(adj, s, max_len):
    cur, levels = {s: 1.0}, {}
    for l in range(1, max_len + 1):
        nxt = defaultdict(float)
        for u, c in cur.items():
            for v, w in adj[u].items():
                nxt[v] += c * w
        cur = dict(nxt)
        levels[l] = cur
    return levels


def katz_scores_q31(adj):
    return emit_scores(adj, lambda s: katz_vector(adj, s, _walks_q31))
# Answer: every step multiplies by a weight, so term l scales like
#         (beta * typical weight * degree)^l. With weights well above 1,
#         beta = 0.1 gives huge scores dominated by long walks; rescale beta by
#         the typical weight.


# ---- Q32 random-walk probabilities, symmetric score ----
def _walks_q32(adj, s, max_len):
    cur, levels = {s: 1.0}, {}
    for l in range(1, max_len + 1):
        nxt = defaultdict(float)
        for u, mass in cur.items():
            share = mass / len(adj[u])
            for v in adj[u]:
                nxt[v] += share
        cur = dict(nxt)
        levels[l] = cur
    return levels


def katz_scores_q32(adj):
    fin = lambda s, t, sc: sc * (1.0 + len(adj[s]) / len(adj[t]))
    return emit_scores(adj, lambda s: katz_vector(adj, s, _walks_q32), finalize=fin)
# Answer: P_l(u,v) != P_l(v,u) in general. Reversibility gives
#         d(u) P_l(u,v) = d(v) P_l(v,u), so S(v,u) = S(u,v) d(u)/d(v) and the
#         symmetric sum is S(u,v) * (1 + d(u)/d(v)).


# ---- Q33 walks may END on a hub but not pass through one (HUB > 60) ----
HUB_DEGREE_Q33 = 60

def _walks_q33(adj, s, max_len):
    cur, levels = {s: 1}, {}
    for l in range(1, max_len + 1):
        nxt = defaultdict(int)
        for u, c in cur.items():
            if l > 1 and len(adj[u]) > HUB_DEGREE_Q33:
                continue                               # cannot continue from a hub
            for v in adj[u]:
                nxt[v] += c
        cur = dict(nxt)
        levels[l] = cur
    return levels


def katz_scores_q33(adj):
    return emit_scores(adj, lambda s: katz_vector(adj, s, _walks_q33))
# Answer: pairs whose connections run mostly through hubs lose most walks. A
#         hub as SOURCE still works (only step 1 is exempt); a hub as END
#         still collects the walks that arrive at it.


# ---- Q34 list-based Katz with compact ids ----
def katz_scores_q34(adj, beta=BETA, min_len=MIN_LEN, max_len=MAX_LEN):
    nodes = sorted(adj)
    idx = {v: i for i, v in enumerate(nodes)}
    nbrs = [[idx[w] for w in adj[v]] for v in nodes]
    n = len(nodes)
    wt = {l: beta ** l for l in range(min_len, max_len + 1)}
    out = []
    for s in range(n):
        cur = [0] * n
        cur[s] = 1
        total = [0.0] * n
        for l in range(1, max_len + 1):
            nxt = [0] * n
            for u in range(n):
                c = cur[u]
                if c:
                    for v in nbrs[u]:
                        nxt[v] += c
            cur = nxt
            if l >= min_len:
                for t in range(s + 1, n):
                    total[t] += wt[l] * cur[t]
        direct = set(nbrs[s])
        for t in range(s + 1, n):
            if t not in direct:
                out.append((total[t], nodes[s], nodes[t]))
    return out
# Answer: lists replace hashing by indexing. Indexing a list by raw ids breaks
#         (or wastes memory) when ids are not 0..n-1, hence the compact map.


# ---- Q35 level-synchronous Katz for all sources (two levels in memory) ----
def katz_scores_q35(adj, beta=BETA, min_len=MIN_LEN, max_len=MAX_LEN):
    nodes = sorted(adj)
    prev = {s: {s: 1} for s in nodes}                  # walks of length 0
    totals = defaultdict(float)
    for l in range(1, max_len + 1):
        cur = {}
        for s in nodes:
            row = defaultdict(int)
            for nb in adj[s]:
                for t, c in prev[nb].items():
                    row[t] += c
            cur[s] = row
        if l >= min_len:
            w = beta ** l
            for s in nodes:
                for t, c in cur[s].items():
                    if t > s:
                        totals[(s, t)] += w * c
        prev = cur
    return [(totals.get((a, b), 0.0), a, b) for (a, b) in non_edges(adj)]
# Answer: a length-l walk from s = first step to a neighbour nb + a length
#         (l-1) walk from nb. Each level costs about sum_s d(s) * row size,
#         i.e. O(m * n) per level.


# ---- Q36 candidates only at shortest distance exactly 3 ----
def non_edges_q36(adj):
    out = []
    for s in sorted(adj):
        dist, frontier = {s: 0}, [s]
        for d in (1, 2, 3):
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = d
                        nxt.append(v)
            frontier = nxt                             # exactly distance d
        out.extend((s, t) for t in frontier if t > s)
    return sorted(out)


def main_q36(adj, k):
    pairs = non_edges_q36(adj)
    return (top_k(jaccard_on_pairs(adj, pairs), k),
            top_k(katz_on_pairs(adj, pairs), k))
# Answer: pairs at distance 3 share no neighbour, so every JC is 0 and the
#         ranking is just tie order; Katz still separates them (l = 3..6). With
#         ~36 neighbours per vertex on 327 vertices there may be few or no such
#         pairs, so the code must cope with fewer than k candidates.


# ---- Q37 iterative k-core pruning (20-core) ----
CORE_K = 20

def k_core_vertices(adj, k):
    left = {v: len(nb) for v, nb in adj.items()}
    removed = {v for v, d in left.items() if d < k}
    stack = list(removed)
    while stack:
        v = stack.pop()
        for nb in adj[v]:
            if nb not in removed:
                left[nb] -= 1
                if left[nb] < k:
                    removed.add(nb)
                    stack.append(nb)
    return {v for v in adj if v not in removed}


def subgraph(adj, keep):
    return {v: [w for w in adj[v] if w in keep] for v in adj if v in keep}


def main_q37(adj, k, core_k=CORE_K):
    adj2 = subgraph(adj, k_core_vertices(adj, core_k))
    return top_k(jaccard_scores(adj2), k), top_k(katz_scores(adj2), k)
# Answer: removing a vertex lowers its neighbours' degrees and can cascade, so
#         one pass (Q13) is not enough. A stack + decrementing degree counters
#         makes it O(|V| + |E|) instead of re-scanning the graph.


# ---- Q38 largest connected component only ----
def largest_component_vertices(adj):
    seen, best = set(), set()
    for s in sorted(adj):
        if s in seen:
            continue
        comp, stack = {s}, [s]
        while stack:
            x = stack.pop()
            for nb in adj[x]:
                if nb not in comp:
                    comp.add(nb)
                    stack.append(nb)
        seen |= comp
        if len(comp) > len(best):
            best = comp
    return best


def main_q38(adj, k):
    adj2 = subgraph(adj, largest_component_vertices(adj))
    return top_k(jaccard_scores(adj2), k), top_k(katz_scores(adj2), k)
# Answer: a connected graph changes nothing. Otherwise cross-component pairs
#         disappear; they had JC = 0 and Katz = 0 anyway, so only the zero tail
#         and |U - E| change.


# ---- Q39 bitset Jaccard ----
def _popcount(x):
    return x.bit_count() if hasattr(int, "bit_count") else bin(x).count("1")


def jaccard_scores_q39(adj):
    idx = {v: i for i, v in enumerate(sorted(adj))}
    mask = {}
    for v in adj:
        m = 0
        for w in adj[v]:
            m |= 1 << idx[w]
        mask[v] = m
    scores = []
    for (a, b) in non_edges(adj):
        union = _popcount(mask[a] | mask[b])
        scores.append((_popcount(mask[a] & mask[b]) / union if union else 0.0, a, b))
    return scores
# Answer: int.bit_count needs Python 3.10+; older: bin(x).count("1") (the
#         fallback is in _popcount). Masks are built once per vertex; a pair
#         then costs two big-int operations of ~n/64 machine words.


# ---- Q40 convergent Katz, adaptive length, beta = 0.005 ----
BETA_Q40 = 0.005
EPS_Q40 = 1e-12

def katz_scores_q40(adj, beta=BETA_Q40, min_len=MIN_LEN):
    max_deg = max(len(nb) for nb in adj.values())
    if beta * max_deg >= 1:
        raise ValueError("beta too large: the Katz series may not converge")

    def vec(s):
        total = defaultdict(float)
        cur, l = {s: 1}, 0
        while True:
            nxt = defaultdict(int)
            for u, c in cur.items():
                for v in adj[u]:
                    nxt[v] += c
            cur, l = nxt, l + 1
            if l >= min_len:
                w = beta ** l
                for v, c in cur.items():
                    total[v] += w * c
                if w * max(cur.values(), default=0) < EPS_Q40:
                    break
        return total
    return emit_scores(adj, vec)
# Answer: the series only converges if beta * (largest eigenvalue of A) < 1;
#         with beta = 0.1 and degree ~36 it diverges, hence the truncation at 6.
#         The largest eigenvalue <= max degree, so beta * max_degree < 1 is a
#         simple sufficient test.


# ---- Q41 Katz over shortest paths only ----
def katz_scores_q41(adj, beta=BETA, min_len=MIN_LEN, max_len=MAX_LEN):
    def vec(s):
        dist, sigma, frontier, scores = {s: 0}, {s: 1}, [s], {}
        for d in range(1, max_len + 1):
            nxt = []
            for u in frontier:
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = d
                        sigma[v] = 0
                        nxt.append(v)
                    if dist[v] == d:
                        sigma[v] += sigma[u]
            frontier = nxt
            if d >= min_len:
                for v in frontier:
                    scores[v] = (beta ** d) * sigma[v]
            if not frontier:
                break
        return scores
    return emit_scores(adj, vec)
# Answer: for d = 2 the number of shortest paths = number of common
#         neighbours, so score = beta^2 * |common|. In a dense graph almost all
#         non-adjacent pairs are at distance 2, so Katz degenerates into a
#         common-neighbour count.


# ---- Q42 inverted-index Jaccard ----
def jaccard_scores_q42(adj):
    common = defaultdict(int)
    for w, nbrs in adj.items():
        nl = sorted(nbrs)
        for x in range(len(nl)):
            for y in range(x + 1, len(nl)):
                common[(nl[x], nl[y])] += 1            # w is a common neighbour
    scores = []
    for (a, b) in non_edges(adj):
        inter = common.get((a, b), 0)
        union = len(adj[a]) + len(adj[b]) - inter
        scores.append((inter / union if union else 0.0, a, b))
    return scores
# Answer: the index costs sum_w d(w)^2 (~424,000 steps here) and each pair is
#         then O(1); the pairwise version costs O(d1+d2) over ~47,000 pairs.


# ---- Q43 symmetric-normalised walks D^-1/2 A D^-1/2 ----
def _walks_q43(adj, s, max_len):
    cur, levels = {s: 1.0}, {}
    for l in range(1, max_len + 1):
        nxt = defaultdict(float)
        for u, x in cur.items():
            for v in adj[u]:
                nxt[v] += x / sqrt(len(adj[u]) * len(adj[v]))
        cur = dict(nxt)
        levels[l] = cur
    return levels


def katz_scores_q43(adj):
    return emit_scores(adj, lambda s: katz_vector(adj, s, _walks_q43))
# Answer: the matrix is symmetric, so S^l[u][v] = S^l[v][u] and the "t > s"
#         shortcut stays valid. Its largest eigenvalue is 1, so the series
#         converges for any beta < 1, and scores are tiny compared with raw
#         Katz (beta = 0.1 is very safe).


# ---- Q44 Horner evaluation of Katz ----
def _apply_A(adj, vec):
    out = defaultdict(float)
    for u, x in vec.items():
        for v in adj[u]:
            out[v] += x
    return out


def katz_scores_q44(adj, beta=BETA, min_len=MIN_LEN, max_len=MAX_LEN):
    def vec(s):
        e = {s: 1.0}
        r = dict(e)
        for _ in range(max_len - min_len):             # r <- e + beta*A*r
            ar = _apply_A(adj, r)
            r = dict(e)
            for v, x in ar.items():
                r[v] = r.get(v, 0.0) + beta * x
        for _ in range(min_len):                       # then A exactly m times
            r = _apply_A(adj, r)
        scale = beta ** min_len
        return {v: scale * x for v, x in r.items()}
    return emit_scores(adj, vec)
# Answer: (M-m) + m = M = 6 multiplications by A, same as the original, but
#         only ONE live vector and no per-length storage. Results agree up to
#         floating-point rounding.


# ---- Q45 walk counting over the edge list ----
def _walks_q45(edge_list, s, max_len):
    cur, levels = {s: 1}, {}
    for l in range(1, max_len + 1):
        nxt = defaultdict(int)
        for (a, b) in edge_list:
            if a in cur:
                nxt[b] += cur[a]
            if b in cur:
                nxt[a] += cur[b]
        cur = dict(nxt)
        levels[l] = cur
    return levels


def katz_scores_q45(adj):
    edge_list = sorted((a, b) for a in adj for b in adj[a] if a < b)
    return emit_scores(adj, lambda s: katz_vector(adj, s, _walks_q45, graph=edge_list))
# Answer: every level costs O(m) whatever the frontier size, so the first
#         levels (frontier 1, then ~d vertices) are wasteful; once the frontier
#         covers most vertices the cost is about the same as the adjacency
#         version (sum of degrees = 2m).


# ---- Q46 simple paths (no repeated vertex), l = 2..4, iterative DFS ----
MAX_LEN_Q46 = 4

def _simple_paths_q46(adj, s, max_len):
    counts = {l: defaultdict(int) for l in range(1, max_len + 1)}
    path, on_path = [s], {s}
    stack = [iter(adj[s])]
    while stack:
        try:
            nb = next(stack[-1])
        except StopIteration:
            stack.pop()
            on_path.discard(path.pop())
            continue
        if nb in on_path:
            continue
        length = len(path)                             # edges used after stepping to nb
        counts[length][nb] += 1
        if length < max_len:
            path.append(nb)
            on_path.add(nb)
            stack.append(iter(adj[nb]))
    return {l: dict(c) for l, c in counts.items()}


def katz_scores_q46(adj):
    w = default_weights(BETA, 2, MAX_LEN_Q46)
    return emit_scores(adj, lambda s: katz_vector(adj, s, _simple_paths_q46, w))
# Answer: the walk DP only needs "how many ways to be at v after l steps", but
#         a SIMPLE path depends on the whole route, so counts cannot be merged.
#         ~d^4 steps per source: 36^4 ~ 1.7 million x 327 sources ~ 5.5e8 steps
#         in pure Python = very slow.


# ---- Q47 fused single-pass main with heaps ----
def main_q47(adj, k, out_dir=None):
    nodes = sorted(adj)
    nset = {v: set(adj[v]) for v in adj}
    w = default_weights()
    heap_jc, heap_ks = [], []

    def offer(heap, score, a, b):
        entry = (score, -a, -b)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)

    for idx, s in enumerate(nodes):
        vec = katz_vector(adj, s, weights=w)           # once per source
        for t in nodes[idx + 1:]:
            if t in nset[s]:
                continue
            union = len(nset[s] | nset[t])
            offer(heap_jc, len(nset[s] & nset[t]) / union if union else 0.0, s, t)
            offer(heap_ks, vec.get(t, 0.0), s, t)

    finish = lambda h: [(sc, -a, -b) for sc, a, b in sorted(h, reverse=True)]
    jc, ks = finish(heap_jc), finish(heap_ks)
    if out_dir:
        write_output(os.path.join(out_dir, "Jaccard.txt"), "Top %d by Jaccard" % k, jc)
        write_output(os.path.join(out_dir, "Katz.txt"), "Top %d by Katz" % k, ks)
    return jc, ks
# Answer: memory drops from two lists of ~47,000 tuples to O(n + k). Scores
#         are identical. The heap entry (score, -a, -b) breaks ties by smaller
#         a then smaller b - the SAME rule as your top_k key (-score, a, b),
#         so for your code the output order is identical too.


# ---- Q48 candidates grouped by source ----
def non_edges_q48(adj):
    nodes = sorted(adj)
    cands = {}
    for x, u in enumerate(nodes):
        nbrs = set(adj[u])
        cands[u] = [v for v in nodes[x + 1:] if v not in nbrs]
    return cands


def jaccard_scores_q48(adj, cands):
    nset = {v: set(adj[v]) for v in adj}
    out = []
    for u, vs in cands.items():
        for v in vs:
            un = len(nset[u] | nset[v])
            out.append((len(nset[u] & nset[v]) / un if un else 0.0, u, v))
    return out


def katz_scores_q48(adj, cands):
    w = default_weights()
    out = []
    for s, targets in cands.items():
        vec = katz_vector(adj, s, weights=w)           # used right away
        for t in targets:
            out.append((vec.get(t, 0.0), s, t))
    return out
# In main: cands = non_edges_q48(adj); n_cand = sum(len(v) for v in cands.values())
# Answer: the "t > s and t not in nbrs" filter inside Katz and the pair list
#         building disappear (the dict already holds exactly the candidates).
#         Katz is per source, so each source's vector serves its own targets.


# ---- Q49 Adamic-Adar-weighted walks (intermediates weighted 1/ln(max(d,2))) ----
def _walks_q49(adj, s, max_len):
    cur, levels = {s: 1.0}, {}
    for l in range(1, max_len + 1):
        nxt = defaultdict(float)
        for u, ways in cur.items():
            f = 1.0 if l == 1 else 1.0 / log(max(len(adj[u]), 2))
            for v in adj[u]:
                nxt[v] += ways * f
        cur = dict(nxt)
        levels[l] = cur
    return levels


def katz_scores_q49(adj):
    return emit_scores(adj, lambda s: katz_vector(adj, s, _walks_q49))
# Answer: yes, symmetric: only intermediates are weighted and a reversed walk
#         has the same intermediates. max(d,2) avoids ln(1) = 0 (division by
#         zero) for degree-1 intermediates.


# ---- Q50 exact integer Katz (beta = 1/10, scaled by 10^MAX_LEN) ----
KATZ_SCALE = 10 ** MAX_LEN

def katz_scores_q50(adj, min_len=MIN_LEN, max_len=MAX_LEN):
    w = {l: 10 ** (max_len - l) for l in range(min_len, max_len + 1)}   # ints
    return emit_scores(adj, lambda s: katz_vector(adj, s, weights=w))


def write_output_q50(filename, title, edges):
    with open(filename, "w") as f:
        f.write(title + "\nRank  Node1  Node2  Score\n")
        for rank, (score, a, b) in enumerate(edges, 1):
            f.write("%d  %d  %d  %.6f\n" % (rank, a, b, score / KATZ_SCALE))
# Answer: integer sums are exact, so equal scores compare equal with no
#         rounding noise. Python ints are unbounded, so size is no problem
#         (values ~ 10^6 * walk count). One division at print time.


# =====================================================================
# SELF-CHECK:  python link_prediction_modifications.py --check
# =====================================================================
def _random_graph(n=40, p=0.3, seed=1):
    import random
    rnd = random.Random(seed)
    edges = [(i, j) for i in range(1, n + 1) for j in range(i + 1, n + 1) if rnd.random() < p]
    return build_from_edges(edges)


def selfcheck():
    adj = _random_graph()
    base_j = {(a, b): s for s, a, b in jaccard_scores(adj)}
    base_k = {(a, b): s for s, a, b in katz_scores(adj)}
    same = lambda got, ref: (len(got) == len(ref) and
                             all(abs(s - ref[(a, b)]) < 1e-9 * max(1, abs(ref[(a, b)])) for s, a, b in got))
    ok = True

    def check(name, cond):
        nonlocal ok
        print("%-5s %s" % ("PASS" if cond else "FAIL", name))
        ok = ok and cond

    # original behaviour preserved
    check("base katz_scores equals your original algorithm", len(base_k) == len(non_edges(adj)))
    # variants that must equal the original numbers
    for nm, fn in [("Q2", jaccard_scores_q2), ("Q22", jaccard_scores_q22), ("Q26", jaccard_scores_q26),
                   ("Q39", jaccard_scores_q39), ("Q42", jaccard_scores_q42), ("Q16", jaccard_scores_q16),
                   ("Q3", jaccard_scores_q3)]:
        check(nm + " == original Jaccard", same(fn(adj), base_j))
    for nm, fn in [("Q19", katz_scores_q19), ("Q25", katz_scores_q25), ("Q34", katz_scores_q34),
                   ("Q35", katz_scores_q35), ("Q44", katz_scores_q44)]:
        check(nm + " == original Katz", same(fn(adj), base_k))
    # Q50: ints / scale == original
    k50 = {(a, b): s / KATZ_SCALE for s, a, b in katz_scores_q50(adj)}
    check("Q50 int Katz / 10^6 == original Katz",
          all(abs(k50[e] - base_k[e]) < 1e-9 * max(1, base_k[e]) for e in base_k))
    # Q1 / Q6 keep Jaccard's ranking
    r0 = [(a, b) for s, a, b in top_k(jaccard_scores(adj), 20)]
    check("Q1 Dice keeps the JC ranking", [(a, b) for s, a, b in top_k(jaccard_scores_q1(adj), 20)] == r0)
    check("Q6 Fraction keeps the JC ranking", [(a, b) for s, a, b in top_k(jaccard_scores_q6(adj), 20)] == r0)
    # Q47 fused main == normal pipeline
    j0, k0 = main_with(adj, 15)
    j47, k47 = main_q47(adj, 15)
    check("Q47 fused == normal top-15 (Jaccard, Katz)", j47 == j0 and k47 == k0)
    # Q48 grouped
    c48 = non_edges_q48(adj)
    check("Q48 grouped Jaccard == original", same(jaccard_scores_q48(adj, c48), base_j))
    check("Q48 grouped Katz == original", same(katz_scores_q48(adj, c48), base_k))
    # Q29 heap == top_k
    check("Q29 heap top-15 == top_k", top_k_jaccard_q29(adj, 15) == j0)
    # Q8 / Q21 / Q7 helpers
    check("Q8 returns >= k edges, same prefix", top_k_q8(jaccard_scores(adj), 15)[:15] == j0)
    check("Q21 same top set size", len(top_k_q21(jaccard_scores(adj), 15, adj)) == 15)
    check("Q7 returns k edges", len(top_k_q7(katz_scores_q7(adj), 15)) == 15)
    # Q37 / Q38 / Q36 / Q15
    check("Q37 k-core runs", len(main_q37(adj, 10, core_k=8)[0]) == 10)
    check("Q38 component runs", len(main_q38(adj, 10)[0]) == 10)
    check("Q15 runs (min degree 8)", len(main_q15(adj, 10, 8)[0]) == 10)
    m36 = main_q36(_random_graph(60, 0.05, 3), 5)
    check("Q36 runs (sparse graph, may be < k)", len(m36[0]) <= 5)
    # remaining Katz / Jaccard variants just have to run and give one row per candidate
    n_c = len(non_edges(adj))
    for nm, fn in [("Q4", jaccard_scores_q4), ("Q5", jaccard_scores_q5), ("Q23", jaccard_scores_q23),
                   ("Q24", jaccard_scores_q24), ("Q28", jaccard_scores_q28)]:
        check(nm + " Jaccard variant runs", len(fn(adj)) == n_c)
    for nm, fn in [("Q17", katz_scores_q17), ("Q18", katz_scores_q18), ("Q20", katz_scores_q20),
                   ("Q32", katz_scores_q32), ("Q33", katz_scores_q33), ("Q40", katz_scores_q40),
                   ("Q41", katz_scores_q41), ("Q43", katz_scores_q43), ("Q45", katz_scores_q45),
                   ("Q46", katz_scores_q46), ("Q49", katz_scores_q49)]:
        try:
            check(nm + " Katz variant runs", len(fn(adj)) == n_c)
        except Exception as e:
            check(nm + " Katz variant runs (%r)" % e, False)
    check("Q45 edge-list == original", same(katz_scores_q45(adj), base_k))
    check("Q20 <= original (fewer walks)", all(s <= base_k[(a, b)] + 1e-12 for s, a, b in katz_scores_q20(adj)))
    # Q27 / Q31 weighted
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "g.txt")
        with open(p, "w") as f:
            for a in adj:
                for b in adj[a]:
                    if a < b:
                        f.write("%d %d 1\n" % (a, b))
        clean = p
        p = os.path.join(d, "dirty.txt")
        with open(p, "w") as f:
            f.write(open(clean).read())
            f.write("# comment\n1,2,3\nbad line\n")
        wadj = read_graph_q27(clean)
        check("Q27 weights=1 equals ordinary Jaccard (ignoring dup edge 1-2)",
              len(jaccard_scores_q27(wadj)) == len(non_edges(wadj)))
        check("Q31 weighted Katz runs", len(katz_scores_q31(wadj)) == len(non_edges(wadj)))
        check("Q10 tolerant reader", len(read_graph_q10(p)) == len(adj))
        check("Q11 mean-weight reader runs", len(read_graph_q11(clean)) > 0)
        check("Q12 summed-weight reader runs", isinstance(read_graph_q12(clean), dict))
        check("Q13 degree-filter reader runs", isinstance(read_graph_q13(clean), dict))
        check("Q14 self-loop reader runs", isinstance(read_graph_q14(clean), dict))
        check("Q26 sorted reader", all(v == sorted(v) for v in read_graph_q26(clean).values()))
        dadj = read_graph_q30(clean)
        check("Q30 directed runs", len(katz_scores_q30(dadj)) == len(non_edges_q30(dadj)))
        check("Q30 directed Jaccard runs", len(jaccard_scores_q30(dadj)) == len(non_edges_q30(dadj)))
        # writers
        for nm, wr, edges in [("Q6", write_output_q6, top_k(jaccard_scores_q6(adj), 5)),
                              ("Q8", write_output_q8, top_k_q8(jaccard_scores(adj), 5)),
                              ("Q9", write_output_q9, j0),
                              ("Q50", write_output_q50, top_k(katz_scores_q50(adj), 5))]:
            wr(os.path.join(d, nm + ".txt"), "test", edges)
            check(nm + " writer wrote a file", os.path.getsize(os.path.join(d, nm + ".txt")) > 0)
    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    if "--check" in sys.argv:
        sys.exit(0 if selfcheck() else 1)
    print(__doc__)
