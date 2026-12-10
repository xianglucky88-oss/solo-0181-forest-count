"""Enumerate a sorted Cartesian score surface with a bounded frontier."""
from heapq import heappop, heappush

def pair_prefix(left, right, limit):
    heap = [(-(left[0][0] + right[0][0]), 0, 0)]
    visited = {(0, 0)}
    for _ in range(limit):
        if not heap:
            break
        _, i, j = heappop(heap)
        yield i, j
        for a, b in ((i + 1, j), (i, j + 1)):
            if a < len(left) and b < len(right) and (a, b) not in visited:
                visited.add((a, b))
                heappush(heap, (-(left[a][0] + right[b][0]), a, b))
