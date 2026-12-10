"""Sum derivations once per packed node."""
from .logmass import ZERO, add

def inside(forest):
    mass = {}
    for (i, j), cell in forest.chart.items():
        for symbol, edges in cell.items():
            total = ZERO
            for edge in edges:
                total = add(total, edge.weight + sum(mass[child] for child in edge.children))
            mass[i, j, symbol] = total
    return mass
