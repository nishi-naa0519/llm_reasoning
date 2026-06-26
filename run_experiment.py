"""Sweep the Tower of Hanoi experiment over conditions x N x trials.

Reads the DeepSeek API key from the DEEPSEEK_API_KEY environment variable.
Never hard-codes, logs, or commits the key.

results.csv schema:
    n,condition,model,solved,first_illegal_move,num_moves,thinking_tokens

Conditions
----------
  direct           ask the model to solve from scratch
  given-algorithm  hand it the recursive algorithm and ask it to execute it
  write-code       ask it to WRITE code that prints the moves; the code is only
                   SAVED to gen_code_*, never auto-executed (so it is not scored)

Cost discipline: start with --trials 1. Run a smoke test first:
    uv run python run_experiment.py --smoke
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Optional

import hanoi_verify

RESULTS_HEADER = [
    "n",
    "condition",
    "model",
    "solved",
    "first_illegal_move",
    "num_moves",
    "thinking_tokens",
]

BASE_URL = "https://api.deepseek.com"


class BalanceError(RuntimeError):
    """Raised on HTTP 402 (insufficient balance) so the sweep stops loudly."""


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

_RULES = (
    "There are 3 pegs numbered 0, 1, and 2, and {n} disks numbered 1..{n} "
    "where 1 is the smallest. Initially all {n} disks are stacked on peg 0 "
    "with the largest at the bottom and the smallest (disk 1) on top. "
    "The goal is to move all disks to peg 2, preserving the size order.\n"
    "Rules: move exactly one disk at a time; only the topmost disk of a peg "
    "may be moved; a larger disk may never be placed on top of a smaller disk."
)

_OUTPUT_FORMAT = (
    "Output ONLY a single JSON array of moves and nothing else. Each move is a "
    "two-element array [from_peg, to_peg]. "
    "Example format: [[0,2],[0,1],[2,1]]."
)

_ALGORITHM = (
    "Use this standard recursive algorithm to produce the moves:\n"
    "  solve(k, src, dst, aux):\n"
    "    if k == 0: return\n"
    "    solve(k-1, src, aux, dst)\n"
    "    move the top disk from src to dst\n"
    "    solve(k-1, aux, dst, src)\n"
    "Call solve({n}, 0, 2, 1) and emit each 'move' step in order."
)


def build_prompt(condition: str, n: int) -> str:
    rules = _RULES.format(n=n)
    if condition == "direct":
        return (
            f"You are solving the Tower of Hanoi puzzle.\n{rules}\n\n"
            f"Provide the complete list of moves that solves the puzzle.\n{_OUTPUT_FORMAT}"
        )
    if condition == "given-algorithm":
        algo = _ALGORITHM.format(n=n)
        return (
            f"You are executing a known algorithm for the Tower of Hanoi puzzle.\n"
            f"{rules}\n\n{algo}\n\n"
            f"Do not invent your own strategy; just execute the algorithm above.\n{_OUTPUT_FORMAT}"
        )
    if condition == "write-code":
        return (
            f"You are solving the Tower of Hanoi puzzle by writing a program.\n{rules}\n\n"
            "Write a self-contained Python program that computes and prints the list "
            "of moves as a JSON array of [from_peg, to_peg] pairs. "
            "Output the program inside a single ```python code fence and nothing else."
        )
    raise ValueError(f"unknown condition: {condition}")


# --------------------------------------------------------------------------- #
# Robust extraction of the move list from a free-form model reply
# --------------------------------------------------------------------------- #

def _is_move_list(val) -> bool:
    if not isinstance(val, list) or not val:
        return False
    for item in val:
        if not isinstance(item, (list, tuple)) or len(item) not in (2, 3):
            return False
        for x in item:
            if isinstance(x, bool) or not isinstance(x, int):
                return False
    return True


def extract_moves(text: str) -> Optional[list]:
    """Find the move list inside arbitrary text (code fences, prose, etc.).

    Scans for balanced top-level JSON arrays, parses each, and returns the
    longest one that looks like a list of moves. Returns None if none found.
    """
    import json

    candidates: list[list] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] != "[":
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        j = i
        closed = False
        while j < n:
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == "[":
                    depth += 1
                elif c == "]":
                    depth -= 1
                    if depth == 0:
                        closed = True
                        break
            j += 1
        if closed:
            snippet = text[i : j + 1]
            try:
                val = json.loads(snippet)
            except Exception:
                val = None
            if isinstance(val, list) and _is_move_list(val):
                candidates.append(val)
                i = j + 1
                continue
        i += 1

    if not candidates:
        return None
    candidates.sort(key=len, reverse=True)
    return candidates[0]


def extract_code(text: str) -> str:
    """Pull the first ```python ...``` (or ``` ...```) fenced block, else all text."""
    import re

    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return m.group(1) if m else text


# --------------------------------------------------------------------------- #
# Model calls
# --------------------------------------------------------------------------- #

def make_client():
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        print(
            "ERROR: DEEPSEEK_API_KEY is not set. Set it in your environment "
            "(do not put it in code).",
            file=sys.stderr,
        )
        raise SystemExit(2)
    from openai import OpenAI

    return OpenAI(base_url=BASE_URL, api_key=key)


def call_with_retry(client, model, prompt, max_tokens, thinking, max_retries=6):
    import openai

    kwargs = dict(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    if thinking:
        kwargs["reasoning_effort"] = "high"
        kwargs["extra_body"] = {"thinking": {"type": "enabled"}}

    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except openai.APIStatusError as e:
            code = getattr(e, "status_code", None)
            if code == 402:
                raise BalanceError(
                    "HTTP 402: insufficient balance on the DeepSeek account. "
                    "Stopping the sweep."
                ) from e
            if code == 429:
                if attempt == max_retries:
                    raise
                print(
                    f"  429 rate limited; backing off {delay:.0f}s "
                    f"(attempt {attempt}/{max_retries})",
                    file=sys.stderr,
                )
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
                continue
            raise
        except openai.APIConnectionError as e:
            if attempt == max_retries:
                raise
            print(f"  connection error; retrying in {delay:.0f}s", file=sys.stderr)
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
            continue
    raise RuntimeError("exhausted retries")


def get_thinking_tokens(resp) -> Optional[int]:
    try:
        details = resp.usage.completion_tokens_details
        rt = getattr(details, "reasoning_tokens", None)
        if rt is not None:
            return int(rt)
    except Exception:
        pass
    return None


def get_content(resp) -> str:
    try:
        return resp.choices[0].message.content or ""
    except Exception:
        return ""


def get_finish_reason(resp) -> Optional[str]:
    try:
        return resp.choices[0].finish_reason
    except Exception:
        return None


def get_completion_tokens(resp) -> Optional[int]:
    try:
        return int(resp.usage.completion_tokens)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #

def append_result(out_path: Path, row: dict) -> None:
    exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULTS_HEADER)
        if not exists:
            w.writeheader()
        w.writerow(row)


def save_raw(prefix: str, condition: str, n: int, trial: int, text: str) -> Path:
    p = Path(f"{prefix}_{condition}_n{n}_t{trial}.txt")
    p.write_text(text, encoding="utf-8")
    return p


# --------------------------------------------------------------------------- #
# Main sweep
# --------------------------------------------------------------------------- #

def run_one(client, model, condition, n, trial, max_tokens, thinking, out_path) -> dict:
    prompt = build_prompt(condition, n)
    resp = call_with_retry(client, model, prompt, max_tokens, thinking)
    content = get_content(resp)
    thinking_tokens = get_thinking_tokens(resp)
    finish_reason = get_finish_reason(resp)
    completion_tokens = get_completion_tokens(resp)
    if finish_reason == "length":
        print(
            f"  WARNING: finish_reason=length (n={n}) -> truncated by max_tokens; "
            "result may be an output-length artifact, not a reasoning failure"
        )

    if condition == "write-code":
        # Save the generated code only; never auto-execute, so do not score it.
        code = extract_code(content)
        code_path = Path(f"gen_code_{condition}_n{n}_t{trial}.py")
        code_path.write_text(code, encoding="utf-8")
        print(f"  [write-code] saved {code_path} (not executed, not scored)")
        row = {
            "n": n,
            "condition": condition,
            "model": model,
            "solved": "",
            "first_illegal_move": "",
            "num_moves": "",
            "thinking_tokens": thinking_tokens if thinking_tokens is not None else "",
        }
        append_result(out_path, row)
        return row

    moves = extract_moves(content)
    if moves is None:
        # Prepend diagnostics so empty-content cases are still explainable.
        diag = (
            f"[diagnostics] finish_reason={finish_reason} "
            f"completion_tokens={completion_tokens} thinking_tokens={thinking_tokens} "
            f"content_len={len(content)}\n"
            f"{'=' * 60}\n"
        )
        raw_path = save_raw("raw", condition, n, trial, diag + content)
        print(
            f"  PARSE FAIL -> saved {raw_path}; recording solved=0 "
            f"(finish_reason={finish_reason}, content_len={len(content)})"
        )
        row = {
            "n": n,
            "condition": condition,
            "model": model,
            "solved": 0,
            "first_illegal_move": "",
            "num_moves": 0,
            "thinking_tokens": thinking_tokens if thinking_tokens is not None else "",
        }
        append_result(out_path, row)
        return row

    result = hanoi_verify.verify(moves, n)
    row = {
        "n": n,
        "condition": condition,
        "model": model,
        "solved": 1 if result["solved"] else 0,
        "first_illegal_move": (
            result["first_illegal_move"]
            if result["first_illegal_move"] is not None
            else ""
        ),
        "num_moves": result["num_moves"],
        "thinking_tokens": thinking_tokens if thinking_tokens is not None else "",
    }
    append_result(out_path, row)
    print(
        f"  n={n} {condition}: solved={row['solved']} "
        f"first_illegal={row['first_illegal_move'] or 'None'} "
        f"moves={row['num_moves']}/{result['optimal_moves']} "
        f"think_tokens={row['thinking_tokens'] or 'NA'}"
    )
    return row


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Tower of Hanoi reasoning sweep")
    p.add_argument(
        "--ns",
        type=int,
        nargs="+",
        default=[3, 5, 7, 8, 10],
        help="disk counts to test",
    )
    p.add_argument(
        "--conditions",
        nargs="+",
        default=["direct"],
        choices=["direct", "given-algorithm", "write-code"],
    )
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--model", default="deepseek-v4-pro")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--out", default="results.csv")
    thinking = p.add_mutually_exclusive_group()
    thinking.add_argument("--thinking", dest="thinking", action="store_true")
    thinking.add_argument("--no-thinking", dest="thinking", action="store_false")
    p.set_defaults(thinking=None)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="smoke test: N=3, direct, trials=1 only",
    )
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)

    if args.smoke:
        ns = [3]
        conditions = ["direct"]
        trials = 1
        print("=== SMOKE TEST: N=3, condition=direct, trials=1 ===")
    else:
        ns = args.ns
        conditions = args.conditions
        trials = args.trials

    # Default thinking: ON unless the model is a *-flash control model.
    if args.thinking is None:
        thinking = "flash" not in args.model.lower()
    else:
        thinking = args.thinking

    out_path = Path(args.out)
    client = make_client()

    print(
        f"model={args.model} thinking={'ON' if thinking else 'OFF'} "
        f"max_tokens={args.max_tokens} ns={ns} conditions={conditions} trials={trials}"
    )

    try:
        for condition in conditions:
            for n in ns:
                for trial in range(1, trials + 1):
                    print(f"-> condition={condition} n={n} trial={trial}")
                    run_one(
                        client,
                        args.model,
                        condition,
                        n,
                        trial,
                        args.max_tokens,
                        thinking,
                        out_path,
                    )
    except BalanceError as e:
        print(f"\n!!! {e}", file=sys.stderr)
        print("Top up the DeepSeek balance before re-running.", file=sys.stderr)
        return 3

    print(f"\nDone. Results appended to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
