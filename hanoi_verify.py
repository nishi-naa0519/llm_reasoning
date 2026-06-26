"""Tower of Hanoi solution verifier.

Convention
----------
- Disks are numbered 1..N where 1 is the smallest.
- Three pegs: 0, 1, 2.
- Start: all disks stacked on peg 0 (largest at bottom).
- Goal:  all disks stacked on peg 2.

A move may be expressed as either:
    [from, to]          move the *top* disk of peg `from` onto peg `to`
    [disk, from, to]    move `disk` (which must be the top of `from`) onto `to`

verify() returns a dict:
    solved              True iff every move is legal AND the final state is the goal
    all_legal           True iff no illegal move was attempted
    first_illegal_move  1-based index of the first illegal move, else None
    num_moves           number of moves in the proposed solution
    optimal_moves       2**N - 1
"""

from __future__ import annotations

from typing import Optional, Sequence


def _initial_state(n: int) -> list[list[int]]:
    # peg as a stack: index 0 is the bottom, last element is the top.
    # peg 0 holds [N, N-1, ..., 1] so the smallest disk (1) is on top.
    return [list(range(n, 0, -1)), [], []]


def verify(moves: Sequence[Sequence[int]], n: int) -> dict:
    pegs = _initial_state(n)
    all_legal = True
    first_illegal: Optional[int] = None

    moves = list(moves) if moves is not None else []
    num_moves = len(moves)

    for idx, mv in enumerate(moves, start=1):
        legal = _apply_move(pegs, mv, n)
        if not legal:
            all_legal = False
            first_illegal = idx
            break  # stop at the first illegal move

    goal = _initial_state(n)
    goal = [[], [], list(range(n, 0, -1))]
    solved = all_legal and pegs == goal

    return {
        "solved": solved,
        "all_legal": all_legal,
        "first_illegal_move": first_illegal,
        "num_moves": num_moves,
        "optimal_moves": (2 ** n) - 1,
    }


def _apply_move(pegs: list[list[int]], mv: Sequence[int], n: int) -> bool:
    """Mutate `pegs` by applying `mv`. Return True iff the move was legal."""
    # Parse the move into (disk_or_None, from, to).
    try:
        mv = [int(x) for x in mv]
    except (TypeError, ValueError):
        return False

    if len(mv) == 2:
        frm, to = mv
        disk = None
    elif len(mv) == 3:
        disk, frm, to = mv
    else:
        return False

    # Pegs must be valid and distinct.
    if frm not in (0, 1, 2) or to not in (0, 1, 2):
        return False
    if frm == to:
        return False

    # Source must be non-empty.
    if not pegs[frm]:
        return False

    top = pegs[frm][-1]

    # If a disk id was given, it must match the top of the source peg.
    if disk is not None and disk != top:
        return False

    # Cannot place a larger disk on top of a smaller one.
    if pegs[to] and pegs[to][-1] < top:
        return False

    pegs[frm].pop()
    pegs[to].append(top)
    return True


def optimal_solution(n: int, src: int = 0, dst: int = 2, aux: int = 1) -> list[list[int]]:
    """Generate the optimal (2**n - 1) move sequence as [from, to] pairs."""
    moves: list[list[int]] = []

    def rec(k: int, s: int, d: int, a: int) -> None:
        if k == 0:
            return
        rec(k - 1, s, a, d)
        moves.append([s, d])
        rec(k - 1, a, d, s)

    rec(n, src, dst, aux)
    return moves


def _selftest() -> int:
    failures = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal failures
        if not cond:
            failures += 1
            print(f"  FAIL: {msg}")

    # Optimal solutions must verify as solved for a range of N.
    for n in range(1, 8):
        sol = optimal_solution(n)
        r = verify(sol, n)
        check(r["solved"], f"n={n} optimal not solved: {r}")
        check(r["all_legal"], f"n={n} optimal not all_legal: {r}")
        check(r["first_illegal_move"] is None, f"n={n} unexpected illegal: {r}")
        check(r["num_moves"] == 2 ** n - 1, f"n={n} num_moves wrong: {r}")
        check(r["optimal_moves"] == 2 ** n - 1, f"n={n} optimal_moves wrong: {r}")

    # The [disk, from, to] form must also work.
    sol3 = [[1, 0, 2], [2, 0, 1], [1, 2, 1], [3, 0, 2], [1, 1, 0], [2, 1, 2], [1, 0, 2]]
    r = verify(sol3, 3)
    check(r["solved"], f"3-element form not solved: {r}")

    # Illegal: placing a larger disk on a smaller one (move disk 2 onto disk 1).
    r = verify([[0, 2], [0, 2]], 3)  # 2nd move: disk2 onto disk1 -> illegal
    check(not r["all_legal"], f"large-on-small should be illegal: {r}")
    check(r["first_illegal_move"] == 2, f"first_illegal should be 2: {r}")
    check(not r["solved"], f"illegal seq should not be solved: {r}")

    # Illegal: moving from an empty peg.
    r = verify([[1, 0]], 3)  # peg 1 is empty
    check(r["first_illegal_move"] == 1, f"empty-source should be illegal at 1: {r}")

    # Illegal: disk id does not match the top of the source.
    r = verify([[2, 0, 2]], 3)  # top of peg0 is disk 1, not 2
    check(r["first_illegal_move"] == 1, f"disk mismatch should be illegal at 1: {r}")

    # Illegal: same source and destination.
    r = verify([[0, 0]], 3)
    check(r["first_illegal_move"] == 1, f"frm==to should be illegal: {r}")

    # Legal but incomplete: all legal, not solved.
    r = verify([[0, 2]], 3)
    check(r["all_legal"], f"single legal move should be all_legal: {r}")
    check(not r["solved"], f"incomplete should not be solved: {r}")

    # Empty move list.
    r = verify([], 3)
    check(r["all_legal"] and not r["solved"], f"empty list edge case: {r}")

    # Malformed moves.
    check(verify([[0]], 3)["first_illegal_move"] == 1, "1-element move should be illegal")
    check(verify([[0, 5]], 3)["first_illegal_move"] == 1, "invalid peg should be illegal")

    if failures == 0:
        print("hanoi_verify selftest: ALL PASSED")
        return 0
    print(f"hanoi_verify selftest: {failures} FAILURE(S)")
    return 1


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        raise SystemExit(_selftest())
    print(__doc__)
