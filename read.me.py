"""
LINK PREDICTION LAB EXAM 3
100 QUESTIONS AND PYTHON CODE
Adapted to link_prediction_single_file.py

Base project:
- read_graph(filename)
- non_edges(adj)
- jaccard_scores(adj)
- katz_scores(adj, beta=BETA, max_len=MAX_LEN)
- top_k(scores, k)
- write_output(filename, title, edges)

Each question is written above its function. Run this file only after
placing link_prediction_single_file.py and contact-high-school-proj-graph.txt
in the same folder, or import your project module and pass its adj dictionary.
"""

import math
import os
import random
import time
import heapq
from collections import defaultdict, deque

BETA = 0.1
MAX_LEN = 6


# ============================================================
# A. GRAPH BASICS (Q01-Q15)
# ============================================================

# Q01. How do you count the number of nodes in the graph?
def q01_count_nodes(adj):
    return len(adj)


# Q02. How do you count the number of undirected edges?
def q02_count_edges(adj):
    return sum(len(adj[u]) for u in adj) // 2


# Q03. How do you count all non-existent edges?
def q03_count_non_edges(adj):
    n = len(adj)
    return n * (n - 1) // 2 - q02_count_edges(adj)


# Q04. How do you return all node IDs in sorted order?
def q04_sorted_nodes(adj):
    return sorted(adj)


# Q05. How do you calculate the degree of a node?
def q05_degree(adj, node):
    return len(adj[node])


# Q06. How do you find the node with the highest degree?
def q06_highest_degree_node(adj):
    return max(adj, key=lambda node: len(adj[node]))


# Q07. How do you return the top five nodes by degree?
def q07_top_five_degree_nodes(adj):
    return sorted(((len(adj[u]), u) for u in adj), reverse=True)[:5]


# Q08. How do you check whether two nodes are directly connected?
def q08_is_edge(adj, u, v):
    return v in adj[u]


# Q09. How do you build an adjacency set for faster membership checks?
def q09_adjacency_sets(adj):
    return {u: set(adj[u]) for u in adj}


# Q10. How do you get all unique undirected edges?
def q10_all_edges(adj):
    return [(u, v) for u in sorted(adj) for v in adj[u] if u < v]


# Q11. How do you calculate the average degree?
def q11_average_degree(adj):
    return sum(len(adj[u]) for u in adj) / len(adj) if adj else 0.0


# Q12. How do you calculate graph density?
def q12_graph_density(adj):
    n = len(adj)
    return (2 * q02_count_edges(adj) / (n * (n - 1))) if n > 1 else 0.0


# Q13. How do you find isolated nodes?
def q13_isolated_nodes(adj):
    return [u for u in adj if len(adj[u]) == 0]


# Q14. How do you find leaf nodes (degree equal to one)?
def q14_leaf_nodes(adj):
    return [u for u in adj if len(adj[u]) == 1]


# Q15. How do you check whether the graph is undirected?
def q15_is_undirected(adj):
    return all(u in adj[v] for u in adj for v in adj[u])


# ============================================================
# B. NON-EDGES AND JACCARD (Q16-Q30)
# ============================================================

# Q16. How do you get all non-existent node pairs?
def q16_all_non_edges(adj):
    return non_edges_local(adj)


def non_edges_local(adj):
    nodes = sorted(adj)
    out = []
    for i, u in enumerate(nodes):
        nbrs = set(adj[u])
        for v in nodes[i + 1:]:
            if v not in nbrs:
                out.append((u, v))
    return out


# Q17. How do you find common neighbours of two nodes?
def q17_common_neighbours(adj, u, v):
    return sorted(set(adj[u]) & set(adj[v]))


# Q18. How do you count common neighbours?
def q18_count_common_neighbours(adj, u, v):
    return len(set(adj[u]) & set(adj[v]))


# Q19. How do you calculate the union of two neighbour sets?
def q19_neighbour_union(adj, u, v):
    return set(adj[u]) | set(adj[v])


# Q20. How do you calculate Jaccard score for one pair?
def q20_jaccard_pair(adj, u, v):
    a, b = set(adj[u]), set(adj[v])
    union = len(a | b)
    return len(a & b) / union if union else 0.0


# Q21. How do you calculate Jaccard scores for every non-edge?
def q21_all_jaccard_scores(adj):
    return jaccard_scores_local(adj)


def jaccard_scores_local(adj):
    nbr = {u: set(adj[u]) for u in adj}
    out = []
    for u, v in non_edges_local(adj):
        union = len(nbr[u] | nbr[v])
        score = len(nbr[u] & nbr[v]) / union if union else 0.0
        out.append((score, u, v))
    return out


# Q22. How do you find the highest Jaccard score?
def q22_max_jaccard(adj):
    scores = jaccard_scores_local(adj)
    return max(scores, default=(0.0, None, None))


# Q23. How do you find the minimum Jaccard score?
def q23_min_jaccard(adj):
    scores = jaccard_scores_local(adj)
    return min(scores, default=(0.0, None, None))


# Q24. How do you count non-edges with zero Jaccard score?
def q24_zero_jaccard_count(adj):
    return sum(score == 0 for score, u, v in jaccard_scores_local(adj))


# Q25. How do you return only non-edges with positive Jaccard scores?
def q25_positive_jaccard(adj):
    return [x for x in jaccard_scores_local(adj) if x[0] > 0]


# Q26. How do you sort Jaccard scores in descending order?
def q26_sort_jaccard(adj):
    return sorted(jaccard_scores_local(adj), key=lambda x: (-x[0], x[1], x[2]))


# Q27. How do you return the top K Jaccard predictions?
def q27_top_k_jaccard(adj, k=10):
    return q26_sort_jaccard(adj)[:k]


# Q28. How do you return the bottom K Jaccard predictions?
def q28_bottom_k_jaccard(adj, k=10):
    return q26_sort_jaccard(adj)[-k:]


# Q29. How do you calculate Jaccard score only if two nodes share at least m neighbours?
def q29_jaccard_min_common(adj, m=2):
    out = []
    for score, u, v in jaccard_scores_local(adj):
        if len(set(adj[u]) & set(adj[v])) >= m:
            out.append((score, u, v))
    return out


# Q30. How do you get Jaccard scores for pairs involving one selected node?
def q30_jaccard_for_node(adj, node, k=5):
    scores = q26_sort_jaccard(adj)
    return [x for x in scores if x[1] == node or x[2] == node][:k]


# ============================================================
# C. KATZ (Q31-Q45)
# ============================================================

# Q31. How do you calculate Katz score for one pair?
def q31_katz_pair(adj, source, target, beta=BETA, max_len=MAX_LEN):
    count = {u: 0 for u in adj}
    count[source] = 1
    total = 0.0
    for length in range(1, max_len + 1):
        nxt = {u: 0 for u in adj}
        for u in adj:
            if count[u]:
                for v in adj[u]:
                    nxt[v] += count[u]
        count = nxt
        if length >= 2:
            total += (beta ** length) * count[target]
    return total


# Q32. How do you calculate Katz scores for every non-edge?
def q32_all_katz_scores(adj, beta=BETA, max_len=MAX_LEN):
    return katz_scores_local(adj, beta, max_len)


def katz_scores_local(adj, beta=BETA, max_len=MAX_LEN):
    nodes = sorted(adj)
    out = []
    for source in nodes:
        count = {u: 0 for u in nodes}
        count[source] = 1
        total = {u: 0.0 for u in nodes}
        for length in range(1, max_len + 1):
            nxt = {u: 0 for u in nodes}
            for u in nodes:
                if count[u]:
                    for v in adj[u]:
                        nxt[v] += count[u]
            count = nxt
            if length >= 2:
                for v in nodes:
                    total[v] += (beta ** length) * count[v]
        nbrs = set(adj[source])
        for target in nodes:
            if target > source and target not in nbrs:
                out.append((total[target], source, target))
    return out


# Q33. How do you change beta to 0.05?
def q33_katz_beta_005(adj):
    return katz_scores_local(adj, beta=0.05)


# Q34. How do you calculate Katz score using path lengths only up to four?
def q34_katz_max_length_4(adj):
    return katz_scores_local(adj, max_len=4)


# Q35. How do you calculate Katz score using path lengths 2 to 3?
def q35_katz_lengths_2_to_3(adj, beta=BETA):
    return katz_scores_local(adj, beta=beta, max_len=3)


# Q36. How do you return the top K Katz predictions?
def q36_top_k_katz(adj, k=10):
    return sorted(katz_scores_local(adj), key=lambda x: (-x[0], x[1], x[2]))[:k]


# Q37. How do you return the largest Katz score?
def q37_max_katz(adj):
    scores = katz_scores_local(adj)
    return max(scores, default=(0.0, None, None))


# Q38. How do you count zero Katz scores?
def q38_zero_katz_count(adj):
    return sum(score == 0 for score, u, v in katz_scores_local(adj))


# Q39. How do you get walk counts from one source for each length?
def q39_walk_counts(adj, source, max_len=MAX_LEN):
    count = {u: 0 for u in adj}
    count[source] = 1
    levels = {}
    for length in range(1, max_len + 1):
        nxt = {u: 0 for u in adj}
        for u in adj:
            for v in adj[u]:
                nxt[v] += count[u]
        count = nxt
        levels[length] = dict(count)
    return levels


# Q40. How do you get the Katz contribution for each path length?
def q40_katz_breakdown(adj, u, v, beta=BETA, max_len=MAX_LEN):
    levels = q39_walk_counts(adj, u, max_len)
    return {length: (levels[length][v], beta ** length * levels[length][v])
            for length in range(2, max_len + 1)}


# Q41. How do you calculate Katz using only length-three walks?
def q41_katz_length_3(adj, beta=BETA):
    out = []
    nodes = sorted(adj)
    for u in nodes:
        counts = q39_walk_counts(adj, u, 3)[3]
        for v in nodes:
            if v > u and v not in adj[u]:
                out.append((beta ** 3 * counts[v], u, v))
    return out


# Q42. How do you find the Katz score for a list of selected pairs?
def q42_katz_selected_pairs(adj, pairs, beta=BETA, max_len=MAX_LEN):
    return [(q31_katz_pair(adj, u, v, beta, max_len), u, v) for u, v in pairs]


# Q43. How do you normalize Katz scores between zero and one?
def q43_normalize_katz(adj):
    scores = sorted(katz_scores_local(adj), key=lambda x: (-x[0], x[1], x[2]))
    maximum = scores[0][0] if scores else 0
    return [(s / maximum if maximum else 0.0, u, v) for s, u, v in scores]


# Q44. How do you compare the top Jaccard and Katz predictions?
def q44_compare_top_predictions(adj, k=10):
    jc = q27_top_k_jaccard(adj, k)
    ks = q36_top_k_katz(adj, k)
    return jc, ks


# Q45. How do you find pairs appearing in both top-K lists?
def q45_common_top_predictions(adj, k=10):
    jc = {(u, v) for s, u, v in q27_top_k_jaccard(adj, k)}
    ks = {(u, v) for s, u, v in q36_top_k_katz(adj, k)}
    return sorted(jc & ks)


# ============================================================
# D. PYTHON AND PROJECT CODE DETAILS (Q46-Q55)
# ============================================================

# Q46. How do you sort scores with ties resolved by smaller node IDs?
def q46_deterministic_sort(scores):
    return sorted(scores, key=lambda item: (-item[0], item[1], item[2]))


# Q47. How do you select exactly K results from a sorted list?
def q47_select_k(scores, k):
    return scores[:k]


# Q48. How do you write ranked predictions to a text file?
def q48_write_predictions(filename, title, edges):
    with open(filename, "w") as f:
        f.write(title + "\nRank  Node1  Node2  Score\n")
        for rank, (score, u, v) in enumerate(edges, 1):
            f.write("%d  %d  %d  %.6f\n" % (rank, u, v, score))


# Q49. How do you print the score with six decimal places?
def q49_six_decimal_places(score):
    return "%.6f" % score


# Q50. How do you safely read an edge line and ignore its weight?
def q50_read_edge_line(line):
    parts = line.split()
    if len(parts) < 2:
        return None
    u, v = int(parts[0]), int(parts[1])
    return u, v


# Q51. How do you skip self-loops while reading an edge?
def q51_skip_self_loop(u, v):
    return None if u == v else (u, v)


# Q52. How do you remove duplicate edges from a list?
def q52_remove_duplicate_edges(edges):
    seen, result = set(), []
    for u, v in edges:
        if u == v:
            continue
        edge = (min(u, v), max(u, v))
        if edge not in seen:
            seen.add(edge)
            result.append(edge)
    return result


# Q53. How do you create an undirected adjacency list from edge pairs?
def q53_build_adjacency(edges):
    adj = {}
    for u, v in edges:
        if u == v:
            continue
        adj.setdefault(u, [])
        adj.setdefault(v, [])
        if v not in adj[u]:
            adj[u].append(v)
            adj[v].append(u)
    return adj


# Q54. How do you check whether a node exists in the graph?
def q54_node_exists(adj, node):
    return node in adj


# Q55. How do you return a copy of the adjacency list?
def q55_copy_graph(adj):
    return {u: list(adj[u]) for u in adj}


# ============================================================
# E. LIKELY MODIFICATIONS (Q56-Q75)
# ============================================================

# Q56. How do you calculate the Common Neighbours score for all non-edges?
def q56_common_neighbours_score(adj):
    return [(len(set(adj[u]) & set(adj[v])), u, v) for u, v in non_edges_local(adj)]


# Q57. How do you calculate Preferential Attachment score?
def q57_preferential_attachment(adj):
    return [(len(adj[u]) * len(adj[v]), u, v) for u, v in non_edges_local(adj)]


# Q58. How do you calculate Adamic-Adar score?
def q58_adamic_adar(adj):
    out = []
    for u, v in non_edges_local(adj):
        common = set(adj[u]) & set(adj[v])
        score = sum(1 / math.log(len(adj[z])) for z in common if len(adj[z]) > 1)
        out.append((score, u, v))
    return out


# Q59. How do you calculate Resource Allocation score?
def q59_resource_allocation(adj):
    out = []
    for u, v in non_edges_local(adj):
        common = set(adj[u]) & set(adj[v])
        score = sum(1 / len(adj[z]) for z in common if len(adj[z]) > 0)
        out.append((score, u, v))
    return out


# Q60. How do you filter predictions to keep only positive scores?
def q60_positive_scores(scores):
    return [x for x in scores if x[0] > 0]


# Q61. How do you filter predictions above a score threshold?
def q61_score_threshold(scores, threshold=0.5):
    return [x for x in scores if x[0] >= threshold]


# Q62. How do you return the top predictions excluding selected nodes?
def q62_exclude_nodes(scores, excluded, k=10):
    excluded = set(excluded)
    filtered = [x for x in scores if x[1] not in excluded and x[2] not in excluded]
    return sorted(filtered, key=lambda x: (-x[0], x[1], x[2]))[:k]


# Q63. How do you return the bottom K predictions?
def q63_bottom_k(scores, k=10):
    return sorted(scores, key=lambda x: (x[0], x[1], x[2]))[:k]


# Q64. How do you find the rank of a particular pair?
def q64_rank_of_pair(scores, u, v):
    pair = (min(u, v), max(u, v))
    ranked = sorted(scores, key=lambda x: (-x[0], x[1], x[2]))
    for position, (score, a, b) in enumerate(ranked, 1):
        if (a, b) == pair:
            return position
    return None


# Q65. How do you get the top K predictions for every node?
def q65_top_k_per_node(scores, k=3):
    best = {u: [] for _, u, v in scores}
    for _, u, v in scores:
        best.setdefault(v, [])
    ranked = sorted(scores, key=lambda x: (-x[0], x[1], x[2]))
    for score, u, v in ranked:
        if len(best[u]) < k:
            best[u].append((v, score))
        if len(best[v]) < k:
            best[v].append((u, score))
    return best


# Q66. How do you calculate the degree histogram?
def q66_degree_histogram(adj):
    hist = {}
    for u in adj:
        degree = len(adj[u])
        hist[degree] = hist.get(degree, 0) + 1
    return dict(sorted(hist.items()))


# Q67. How do you find the percentage of non-edges with positive scores?
def q67_positive_percentage(scores):
    return 100 * sum(1 for s, u, v in scores if s > 0) / len(scores) if scores else 0.0


# Q68. How do you calculate the number of triangles?
def q68_triangle_count(adj):
    nbr = {u: set(adj[u]) for u in adj}
    total = sum(len(nbr[u] & nbr[v]) for u in adj for v in adj[u] if u < v)
    return total // 3


# Q69. How do you calculate the clustering coefficient of one node?
def q69_clustering_coefficient(adj, node):
    neighbours = set(adj[node])
    degree = len(neighbours)
    if degree < 2:
        return 0.0
    links = sum(1 for u in neighbours for v in adj[u] if v in neighbours) // 2
    return links / (degree * (degree - 1) / 2)


# Q70. How do you calculate Sorensen similarity?
def q70_sorensen(adj, u, v):
    a, b = set(adj[u]), set(adj[v])
    den = len(a) + len(b)
    return 2 * len(a & b) / den if den else 0.0


# Q71. How do you calculate Salton (cosine) similarity?
def q71_salton_similarity(adj, u, v):
    a, b = set(adj[u]), set(adj[v])
    den = math.sqrt(len(a) * len(b))
    return len(a & b) / den if den else 0.0


# Q72. How do you calculate Hub Promoted similarity?
def q72_hub_promoted(adj, u, v):
    a, b = set(adj[u]), set(adj[v])
    den = min(len(a), len(b))
    return len(a & b) / den if den else 0.0


# Q73. How do you find shortest distance between two nodes using BFS?
def q73_bfs_distance(adj, source, target):
    distance = {source: 0}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        if u == target:
            return distance[u]
        for v in adj[u]:
            if v not in distance:
                distance[v] = distance[u] + 1
                queue.append(v)
    return -1


# Q74. How do you find all nodes reachable from a source using BFS?
def q74_bfs_all_distances(adj, source):
    distance = {source: 0}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in distance:
                distance[v] = distance[u] + 1
                queue.append(v)
    return distance


# Q75. How do you count connected components?
def q75_connected_components(adj):
    visited = set()
    count = 0
    for source in adj:
        if source in visited:
            continue
        count += 1
        stack = [source]
        visited.add(source)
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
    return count


# ============================================================
# F. MORE PROJECT MODIFICATIONS (Q76-Q90)
# ============================================================

# Q76. How do you find the largest connected component?
def q76_largest_component(adj):
    visited, largest = set(), []
    for source in adj:
        if source in visited:
            continue
        component = q74_bfs_all_distances(adj, source)
        visited.update(component)
        if len(component) > len(largest):
            largest = list(component)
    return sorted(largest)


# Q77. How do you calculate the diameter of a connected graph?
def q77_graph_diameter(adj):
    return max((max(q74_bfs_all_distances(adj, u).values()) for u in adj), default=0)


# Q78. How do you calculate average shortest path length over reachable pairs?
def q78_average_path_length(adj):
    total = count = 0
    for u in adj:
        distances = q74_bfs_all_distances(adj, u)
        for v, distance in distances.items():
            if v != u:
                total += distance
                count += 1
    return total / count if count else 0.0


# Q79. How do you find the center node of a connected graph?
def q79_graph_center(adj):
    eccentricity = {u: max(q74_bfs_all_distances(adj, u).values()) for u in adj}
    return min(eccentricity, key=lambda u: (eccentricity[u], u))


# Q80. How do you remove a node from a copied graph?
def q80_remove_node(adj, node):
    return {u: [v for v in adj[u] if v != node] for u in adj if u != node}


# Q81. How do you remove an edge from a copied undirected graph?
def q81_remove_edge(adj, u, v):
    new_adj = q55_copy_graph(adj)
    if v in new_adj.get(u, []):
        new_adj[u].remove(v)
    if u in new_adj.get(v, []):
        new_adj[v].remove(u)
    return new_adj


# Q82. How do you calculate Jaccard score after temporarily removing an edge?
def q82_rescore_removed_edge(adj, u, v):
    new_adj = q81_remove_edge(adj, u, v)
    return q20_jaccard_pair(new_adj, u, v)


# Q83. How do you add the top K predicted edges to a copied graph?
def q83_add_top_k_edges(adj, scores, k=10):
    new_adj = q55_copy_graph(adj)
    ranked = sorted(scores, key=lambda x: (-x[0], x[1], x[2]))
    for score, u, v in ranked[:k]:
        if v not in new_adj[u]:
            new_adj[u].append(v)
            new_adj[v].append(u)
    return new_adj


# Q84. How do you count edges after adding predicted edges?
def q84_edge_count_after_prediction(adj, scores, k=10):
    return q02_count_edges(q83_add_top_k_edges(adj, scores, k))


# Q85. How do you write predictions in CSV format?
def q85_write_csv(filename, scores, k=10):
    ranked = sorted(scores, key=lambda x: (-x[0], x[1], x[2]))[:k]
    with open(filename, "w") as f:
        f.write("rank,node1,node2,score\n")
        for rank, (score, u, v) in enumerate(ranked, 1):
            f.write(f"{rank},{u},{v},{score:.6f}\n")


# Q86. How do you write Jaccard and Katz results into one file?
def q86_write_both(filename, jc, ks, k=10):
    with open(filename, "w") as f:
        f.write("method,node1,node2,score\n")
        for score, u, v in sorted(jc, key=lambda x: (-x[0], x[1], x[2]))[:k]:
            f.write(f"Jaccard,{u},{v},{score:.6f}\n")
        for score, u, v in sorted(ks, key=lambda x: (-x[0], x[1], x[2]))[:k]:
            f.write(f"Katz,{u},{v},{score:.6f}\n")


# Q87. How do you add a rank column to output?
def q87_ranked_output(filename, scores, k=10):
    ranked = sorted(scores, key=lambda x: (-x[0], x[1], x[2]))[:k]
    with open(filename, "w") as f:
        f.write("Rank Node1 Node2 Score\n")
        for rank, (score, u, v) in enumerate(ranked, 1):
            f.write(f"{rank} {u} {v} {score:.6f}\n")


# Q88. How do you sort selected predictions by node IDs?
def q88_sort_by_node_id(scores, k=10):
    top = sorted(scores, key=lambda x: (-x[0], x[1], x[2]))[:k]
    return sorted(top, key=lambda x: (x[1], x[2]))


# Q89. How do you calculate and compare execution time of Jaccard and Katz?
def q89_compare_execution_time(adj):
    start = time.perf_counter()
    jaccard_scores_local(adj)
    jaccard_time = time.perf_counter() - start
    start = time.perf_counter()
    katz_scores_local(adj)
    katz_time = time.perf_counter() - start
    return jaccard_time, katz_time


# Q90. How do you combine normalized Jaccard and Katz scores?
def q90_combined_normalized_scores(adj):
    jc = {(u, v): s for s, u, v in jaccard_scores_local(adj)}
    ks = {(u, v): s for s, u, v in katz_scores_local(adj)}
    max_j = max(jc.values(), default=0) or 1
    max_k = max(ks.values(), default=0) or 1
    result = [((jc[p] / max_j + ks[p] / max_k) / 2, p[0], p[1]) for p in jc]
    return sorted(result, key=lambda x: (-x[0], x[1], x[2]))


# ============================================================
# G. ADVANCED QUESTIONS (Q91-Q100)
# ============================================================

# Q91. How do you count simple paths of exact length L between two nodes?
def q91_count_simple_paths(adj, source, target, length):
    def dfs(node, depth, visited):
        if depth == length:
            return int(node == target)
        total = 0
        for nxt in adj[node]:
            if nxt not in visited:
                visited.add(nxt)
                total += dfs(nxt, depth + 1, visited)
                visited.remove(nxt)
        return total
    return dfs(source, 0, {source})


# Q92. How do you calculate Katz score using simple paths instead of walks?
def q92_katz_simple_paths(adj, beta=0.1, max_len=3):
    nodes = sorted(adj)
    result = []
    for source in nodes:
        scores = {v: 0.0 for v in nodes}
        def dfs(u, depth, visited):
            for v in adj[u]:
                if v in visited:
                    continue
                length = depth + 1
                if length >= 2:
                    scores[v] += beta ** length
                if length < max_len:
                    visited.add(v)
                    dfs(v, length, visited)
                    visited.remove(v)
        dfs(source, 0, {source})
        for target in nodes:
            if target > source and target not in adj[source]:
                result.append((scores[target], source, target))
    return sorted(result, key=lambda x: (-x[0], x[1], x[2]))


# Q93. How do you calculate degree-normalized Katz scores?
def q93_degree_normalized_katz(adj):
    result = []
    for score, u, v in katz_scores_local(adj):
        denominator = len(adj[u]) * len(adj[v])
        result.append((score / denominator if denominator else 0.0, u, v))
    return sorted(result, key=lambda x: (-x[0], x[1], x[2]))


# Q94. How do you find predictions only for pairs at distance exactly three?
def q94_distance_three_predictions(adj, k=10):
    scores = {(u, v): s for s, u, v in katz_scores_local(adj)}
    result = []
    nodes = sorted(adj)
    for u in nodes:
        distances = q74_bfs_all_distances(adj, u)
        for v, distance in distances.items():
            if u < v and distance == 3:
                result.append((scores.get((u, v), 0.0), u, v))
    return sorted(result, key=lambda x: (-x[0], x[1], x[2]))[:k]


# Q95. How do you calculate the Local Path index?
def q95_local_path_index(adj, epsilon=0.01):
    nodes = sorted(adj)
    nbr = {u: set(adj[u]) for u in nodes}
    result = []
    for u in nodes:
        levels = q39_walk_counts(adj, u, 3)
        for v in nodes:
            if v > u and v not in nbr[u]:
                score = levels[2][v] + epsilon * levels[3][v]
                result.append((score, u, v))
    return sorted(result, key=lambda x: (-x[0], x[1], x[2]))


# Q96. How do you find pairs that have at least one common neighbour efficiently?
def q96_distance_two_candidates(adj):
    nbr = {u: set(adj[u]) for u in adj}
    candidates = set()
    for middle in adj:
        neighbours = sorted(nbr[middle])
        for i, u in enumerate(neighbours):
            for v in neighbours[i + 1:]:
                if v not in nbr[u]:
                    candidates.add((u, v))
    result = []
    for u, v in candidates:
        union = len(nbr[u] | nbr[v])
        score = len(nbr[u] & nbr[v]) / union if union else 0.0
        result.append((score, u, v))
    return sorted(result, key=lambda x: (-x[0], x[1], x[2]))


# Q97. How do you find the weakest existing edges by common-neighbour Jaccard score?
def q97_weakest_existing_edges(adj, k=10):
    nbr = {u: set(adj[u]) for u in adj}
    result = []
    for u in sorted(adj):
        for v in adj[u]:
            if u < v:
                union = len(nbr[u] | nbr[v])
                score = len(nbr[u] & nbr[v]) / union if union else 0.0
                result.append((score, u, v))
    return sorted(result, key=lambda x: (x[0], x[1], x[2]))[:k]


# Q98. How do you get top K predictions using a heap?
def q98_heap_top_k_jaccard(adj, k=10):
    heap = []
    nbr = {u: set(adj[u]) for u in adj}
    for u, v in non_edges_local(adj):
        union = len(nbr[u] | nbr[v])
        score = len(nbr[u] & nbr[v]) / union if union else 0.0
        item = (score, -u, -v)
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return sorted([(-neg_u, -neg_v, score) for score, neg_u, neg_v in heap],
                  key=lambda x: (-x[2], x[0], x[1]))


# Q99. How do you calculate the percentage of predictions recovered after hiding some edges?
def q99_precision_at_k(adj, k=10, hide_fraction=0.1):
    new_adj = q55_copy_graph(adj)
    edges = q10_all_edges(new_adj)
    random.shuffle(edges)
    hide_count = max(1, int(len(edges) * hide_fraction)) if edges else 0
    hidden = set(edges[:hide_count])
    for u, v in hidden:
        new_adj[u].remove(v)
        new_adj[v].remove(u)
    predictions = q27_top_k_jaccard(new_adj, k)
    hits = sum(1 for score, u, v in predictions if (u, v) in hidden)
    return hits / k if k else 0.0


# Q100. How do you explain one node pair using common neighbours, Jaccard, Katz, degree and distance?
def q100_explain_pair(adj, u, v):
    common = sorted(set(adj[u]) & set(adj[v]))
    return {
        "pair": (u, v),
        "common_neighbours": common,
        "jaccard": q20_jaccard_pair(adj, u, v),
        "katz": q31_katz_pair(adj, u, v),
        "degree_u": len(adj[u]),
        "degree_v": len(adj[v]),
        "shortest_distance": q73_bfs_distance(adj, u, v)
    }
