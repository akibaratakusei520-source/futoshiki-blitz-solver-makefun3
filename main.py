"""Fast Futoshiki solver: bitmask domains, MRV branching, inequality pruning.

Each cell carries a bitmask of candidate values. Row/column occupancy is a
bitmask per line, so a cell's legal values are one AND away. Inequalities
prune by bounds: if a < b then a cannot hold the largest remaining value
that leaves nothing bigger for b, and symmetrically for b -- applied as
domain masks (a keeps values < max(domain b), b keeps values > min(domain
a)) iterated to a fixed point before branching. Branching always picks the
empty cell with the fewest candidates, which collapses the search on the
unique-solution puzzles this bounty uses (N up to 8, batches up to 32).
"""

import os
import sys

sys.setrecursionlimit(10000)


def solve_one(n, grid, ineqs):
    """grid: list of lists (0 = empty). ineqs: (r1,c1,r2,c2) meaning < ."""
    full = (1 << n) - 1
    # less_than[i] = cells that must exceed cell i; greater_than[i] = below it
    less_than = [[] for _ in range(n * n)]
    greater_than = [[] for _ in range(n * n)]
    for r1, c1, r2, c2 in ineqs:
        a, b = r1 * n + c1, r2 * n + c2
        less_than[a].append(b)
        greater_than[b].append(a)

    cells = [grid[r][c] for r in range(n) for c in range(n)]
    row_used = [0] * n
    col_used = [0] * n
    for i, v in enumerate(cells):
        if v:
            row_used[i // n] |= 1 << (v - 1)
            col_used[i % n] |= 1 << (v - 1)

    def domains():
        """Candidate mask per empty cell after inequality bound pruning."""
        dom = [0] * (n * n)
        for i, v in enumerate(cells):
            if not v:
                dom[i] = full & ~row_used[i // n] & ~col_used[i % n]
        changed = True
        while changed:
            changed = False
            for a in range(n * n):
                if cells[a] or not less_than[a]:
                    continue
                # a must stay below some value still possible for each b
                cap = n
                for b in less_than[a]:
                    if cells[b]:
                        cap = min(cap, cells[b] - 1)
                    elif dom[b]:
                        cap = min(cap, dom[b].bit_length() - 1)
                if cap < n:
                    keep = (1 << cap) - 1 if cap > 0 else 0
                    new = dom[a] & keep
                    if new != dom[a]:
                        dom[a] = new
                        changed = True
            for b in range(n * n):
                if cells[b] or not greater_than[b]:
                    continue
                floor = 1
                for a in greater_than[b]:
                    if cells[a]:
                        floor = max(floor, cells[a] + 1)
                    elif dom[a]:
                        low = (dom[a] & -dom[a]).bit_length()
                        floor = max(floor, low + 1)
                if floor > 1:
                    keep = full & ~((1 << (floor - 1)) - 1)
                    new = dom[b] & keep
                    if new != dom[b]:
                        dom[b] = new
                        changed = True
        return dom

    def search(empty_left):
        if empty_left == 0:
            return True
        dom = domains()
        best, best_mask, best_count = -1, 0, n + 1
        for i, v in enumerate(cells):
            if v:
                continue
            mask = dom[i]
            if mask == 0:
                return False
            count = bin(mask).count("1")
            if count < best_count:
                best, best_mask, best_count = i, mask, count
                if count == 1:
                    break
        r, c = divmod(best, n)
        mask = best_mask
        while mask:
            bit = mask & -mask
            mask ^= bit
            cells[best] = bit.bit_length()
            row_used[r] |= bit
            col_used[c] |= bit
            if search(empty_left - 1):
                return True
            row_used[r] &= ~bit
            col_used[c] &= ~bit
            cells[best] = 0
        return False

    search(cells.count(0))
    return [cells[r * n:(r + 1) * n] for r in range(n)]


def main():
    in_dir = "/input"
    names = sorted(os.listdir(in_dir))
    with open(os.path.join(in_dir, names[0]), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 0
    t = nums[pos]; pos += 1
    out_lines = []
    for _ in range(t):
        n, k = nums[pos], nums[pos + 1]; pos += 2
        grid = []
        for _r in range(n):
            grid.append(nums[pos:pos + n]); pos += n
        ineqs = []
        for _i in range(k):
            ineqs.append(tuple(nums[pos:pos + 4])); pos += 4
        solved = solve_one(n, grid, ineqs)
        out_lines.extend(" ".join(map(str, row)) for row in solved)
    os.makedirs("/output", exist_ok=True)
    out_name = names[0].rsplit(".", 1)[0] + ".out"
    with open(os.path.join("/output", out_name), "w") as fh:
        fh.write("\n".join(out_lines) + "\n")


if __name__ == "__main__":
    main()
