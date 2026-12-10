"""Topological span order shared by both chart passes."""
def spans(length, reverse=False):
    widths = range(length, 0, -1) if reverse else range(1, length + 1)
    for width in widths:
        for start in range(length - width + 1):
            yield start, start + width
