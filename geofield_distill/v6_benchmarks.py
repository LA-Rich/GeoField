"""
GeoField v6 Rigorous Benchmark Suite for Frontier-Class Models (Qwen3.5-4B / Qwen4-35B-A3B).

Four non-saturated, execution-verified suites:
  1. Hard Algorithmic Python (24 fixed held-out problems + procedural train/eval generator)
     - Strict binary pass@1 via isolated Python subprocess execution.
  2. Live Multi-Step Agentic Tool-Use (24 unseen 2-3 step tasks)
     - Authentic multi-turn <tool_call> -> sandbox execution -> <tool_response> -> FINAL answer.
  3. 1-Shot Cross-Session Repo-Rule Retention, Unannounced Reversal & Sleeping Rules (30 tasks)
     - Measures real-world test-time adaptation without stuffing the entire rulebook into prompts.
  4. Long-Context O(1) Memory: WikiText-2 8,192-tok Streaming PPL + 4K/8K Multi-Needle Retrieval.
"""

from __future__ import annotations

import ast
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


# =============================================================================
# 1. HARD ALGORITHMIC PYTHON BENCHMARK (24 HELD-OUT + PROCEDURAL GENERATOR)
# =============================================================================

@dataclass
class CodingTask:
    task_id: str
    category: str
    prompt: str
    fn_name: str
    tests: List[str]
    reference: Optional[str] = None


def build_hard_algo_eval_suite() -> List[CodingTask]:
    """24 genuinely hard, edge-case-heavy Python algorithmic tasks (held-out eval only)."""
    return [
        CodingTask(
            task_id="hard_01_wildcard",
            category="dp",
            fn_name="wildcard_match",
            prompt=(
                "Write a Python function `def wildcard_match(s: str, p: str) -> bool:` that implements "
                "full-string wildcard matching where `?` matches any single character and `*` matches "
                "any sequence of characters (including empty). Must handle consecutive `*` and strings "
                "of length up to 400 in O(|s|*|p|) time (no exponential backtracking). Return only Python code."
            ),
            tests=[
                "assert wildcard_match('', '') is True",
                "assert wildcard_match('', '***') is True",
                "assert wildcard_match('a', '') is False",
                "assert wildcard_match('aa', 'a') is False",
                "assert wildcard_match('aa', '*') is True",
                "assert wildcard_match('cb', '?a') is False",
                "assert wildcard_match('adceb', '*a*b') is True",
                "assert wildcard_match('acdcb', 'a*c?b') is False",
                "assert wildcard_match('a'*200 + 'b', '*a*a*a*a*a*c') is False",
                "assert wildcard_match('a'*200 + 'b', '*a*a*a*a*a*b') is True",
            ],
        ),
        CodingTask(
            task_id="hard_02_damerau",
            category="dp",
            fn_name="damerau_levenshtein",
            prompt=(
                "Write a Python function `def damerau_levenshtein(a: str, b: str) -> int:` that computes "
                "the TRUE (unrestricted) Damerau-Levenshtein distance between strings `a` and `b` "
                "(insertions, deletions, substitutions, and adjacent transpositions, where a transposed "
                "substring may subsequently be edited—note: true DL('ca', 'abc') == 2, whereas OSA gives 3!). "
                "Return only Python code."
            ),
            tests=[
                "assert damerau_levenshtein('', '') == 0",
                "assert damerau_levenshtein('ab', 'ba') == 1",
                "assert damerau_levenshtein('ca', 'abc') == 2",
                "assert damerau_levenshtein('abc', 'ca') == 2",
                "assert damerau_levenshtein('kitten', 'sitting') == 3",
                "assert damerau_levenshtein('a_cat', 'an_act') == 2",
                "assert damerau_levenshtein('abcd', 'badc') == 2",
                "assert damerau_levenshtein('abcdef', 'fedcba') == 5",
            ],
        ),
        CodingTask(
            task_id="hard_03_expr_eval",
            category="parser",
            fn_name="eval_expr",
            prompt=(
                "Write a Python function `def eval_expr(expr: str) -> int:` (do NOT use `eval` or `exec`) "
                "that parses and evaluates an integer arithmetic expression supporting `+`, `-`, `*`, "
                "`//` (Python floor division), `^` (right-associative exponentiation, higher precedence than `*`/`//`, "
                "and unary `-` binds LOOSER than `^`, so `-2^2 == -4` and `2^3^2 == 512`), unary `+`/`-`, "
                "parentheses, and arbitrary whitespace. Return only Python code."
            ),
            tests=[
                "assert eval_expr('2 + 3 * 4') == 14",
                "assert eval_expr('2 ^ 3 ^ 2') == 512",
                "assert eval_expr('-2 ^ 2') == -4",
                "assert eval_expr('(-2) ^ 2') == 4",
                "assert eval_expr('2 ^ -0 + 5') == 6",
                "assert eval_expr('--3 + -(2 * (4 - 7))') == 9",
                "assert eval_expr('-7 // 2 + 10 // 3') == -1",
                "assert eval_expr('3 * 2 ^ 3 + 1') == 25",
                "assert eval_expr(' ( ( 1 + 2 ) ^ ( 1 + 2 ) ) // 5 ') == 5",
            ],
        ),
        CodingTask(
            task_id="hard_04_weighted_intervals",
            category="dp",
            fn_name="max_weighted_intervals",
            prompt=(
                "Write a Python function `def max_weighted_intervals(intervals: list[tuple[int, int, int]]) -> int:` "
                "given a list of `(start, end, weight)` with `start < end` and possibly negative weights, "
                "returning the maximum total weight of a subset of non-overlapping intervals "
                "(touching endpoints like `(1, 3)` and `(3, 5)` do NOT overlap). Empty selection gives 0. "
                "Must run in O(n log n). Return only Python code."
            ),
            tests=[
                "assert max_weighted_intervals([]) == 0",
                "assert max_weighted_intervals([(1, 3, -5), (2, 4, -1)]) == 0",
                "assert max_weighted_intervals([(1, 3, 5), (3, 5, 6), (2, 4, 10)]) == 11",
                "assert max_weighted_intervals([(1, 4, 3), (3, 5, 4), (0, 6, 8), (5, 7, 5), (8, 9, 2)]) == 11",
                "assert max_weighted_intervals([(1, 10, 100), (2, 3, 50), (4, 5, 60)]) == 110",
                "assert max_weighted_intervals([(i, i+2, 1) for i in range(2000)]) == 1000",
            ],
        ),
        CodingTask(
            task_id="hard_05_lex_topo",
            category="graph",
            fn_name="lex_topo_sort",
            prompt=(
                "Write a Python function `def lex_topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str] | None:` "
                "that returns the lexicographically SMALLEST valid topological ordering of `nodes` given directed "
                "edges `(u, v)` meaning `u` must appear before `v`. Duplicate edges may appear in `edges`, "
                "self-loops mean a cycle, and if any cycle exists return `None`. Return only Python code."
            ),
            tests=[
                "assert lex_topo_sort([], []) == []",
                "assert lex_topo_sort(['c', 'a', 'b'], [('c', 'a')]) == ['b', 'c', 'a']",
                "assert lex_topo_sort(['a', 'b', 'c'], [('a', 'b'), ('a', 'b'), ('b', 'c')]) == ['a', 'b', 'c']",
                "assert lex_topo_sort(['a', 'b'], [('a', 'b'), ('b', 'a')]) is None",
                "assert lex_topo_sort(['a'], [('a', 'a')]) is None",
                "assert lex_topo_sort(['d', 'b', 'c', 'a'], [('d', 'b'), ('c', 'a'), ('d', 'a')]) == ['c', 'd', 'a', 'b']",
            ],
        ),
        CodingTask(
            task_id="hard_06_strict_roman",
            category="parsing",
            fn_name="strict_roman_to_int",
            prompt=(
                "Write a Python function `def strict_roman_to_int(s: str) -> int | None:` that converts a "
                "STRICT canonical Roman numeral (1..3999, uppercase only) to an integer, returning `None` "
                "for ANY invalid or non-canonical form (e.g., empty string, 'IIII', 'VV', 'IL', 'IC', 'VX', "
                "'IIV', 'IXI', 'XM', 'MMMM', lowercase, spaces). Return only Python code."
            ),
            tests=[
                "assert strict_roman_to_int('MCMXCIV') == 1994",
                "assert strict_roman_to_int('MMMCMXCIX') == 3999",
                "assert strict_roman_to_int('XLII') == 42",
                "assert strict_roman_to_int('') is None",
                "assert strict_roman_to_int('IIII') is None",
                "assert strict_roman_to_int('VV') is None",
                "assert strict_roman_to_int('IL') is None",
                "assert strict_roman_to_int('IIV') is None",
                "assert strict_roman_to_int('IXI') is None",
                "assert strict_roman_to_int('IVIV') is None",
                "assert strict_roman_to_int('MMMM') is None",
                "assert strict_roman_to_int('xiv') is None",
            ],
        ),
        CodingTask(
            task_id="hard_07_k_wall_bfs",
            category="graph",
            fn_name="shortest_path_k_walls",
            prompt=(
                "Write a Python function `def shortest_path_k_walls(grid: list[list[int]], k: int) -> int:` "
                "that returns the minimum number of 4-directional steps from `(0, 0)` to `(R-1, C-1)` in a "
                "binary grid (`0` empty, `1` wall) where you may eliminate at most `k` walls. Both start and "
                "end cells may themselves be `1` (each consumes 1 elimination if `1`). Return `-1` if impossible. "
                "Return only Python code."
            ),
            tests=[
                "assert shortest_path_k_walls([[0]], 0) == 0",
                "assert shortest_path_k_walls([[1]], 0) == -1",
                "assert shortest_path_k_walls([[1]], 1) == 0",
                "assert shortest_path_k_walls([[0,0,0],[1,1,0],[0,0,0],[0,1,1],[0,0,0]], 1) == 6",
                "assert shortest_path_k_walls([[0,1,1],[1,1,1],[1,0,0]], 1) == -1",
                "assert shortest_path_k_walls([[0,1,1],[1,1,1],[1,0,0]], 2) == 4",
                "assert shortest_path_k_walls([[1,1],[1,1]], 2) == -1",
                "assert shortest_path_k_walls([[1,1],[1,1]], 3) == 2",
            ],
        ),
        CodingTask(
            task_id="hard_08_sliding_median",
            category="ds",
            fn_name="sliding_window_median",
            prompt=(
                "Write a Python function `def sliding_window_median(nums: list[int], k: int) -> list[float]:` "
                "that returns the median (as float) of every contiguous subarray of length `k` in O(n log k) time. "
                "For even `k`, median is `(a + b) / 2.0`. Handle duplicates, negative numbers, and `k == 1`. "
                "Return only Python code."
            ),
            tests=[
                "assert sliding_window_median([1,3,-1,-3,5,3,6,7], 3) == [1.0, -1.0, -1.0, 3.0, 5.0, 6.0]",
                "assert sliding_window_median([1,2,3,4], 2) == [1.5, 2.5, 3.5]",
                "assert sliding_window_median([5,5,5,5], 2) == [5.0, 5.0, 5.0]",
                "assert sliding_window_median([7], 1) == [7.0]",
                "assert sliding_window_median([1,4,2,3], 4) == [2.5]",
                "res = sliding_window_median(list(range(2000)), 101); assert len(res) == 1900 and res[0] == 50.0 and res[-1] == 1949.0",
            ],
        ),
        CodingTask(
            task_id="hard_09_lfu_cache",
            category="ds",
            fn_name="run_lfu_ops",
            prompt=(
                "Write a Python function `def run_lfu_ops(capacity: int, ops: list[tuple]) -> list[int]:` "
                "that simulates an O(1) LFU cache with LRU tie-breaking on equal frequency. "
                "Each op is `('get', key)` (appends value or `-1` to output; if found, increments freq and updates recency) "
                "or `('put', key, val)` (if `capacity <= 0`, ignore; if key exists, update val + increment freq + update recency; "
                "else evict LFU/LRU item if full and insert with freq=1). Return the list of `get` results. Return only Python code."
            ),
            tests=[
                "assert run_lfu_ops(2, [('put',1,1),('put',2,2),('get',1),('put',3,3),('get',2),('get',3),('put',4,4),('get',1),('get',3),('get',4)]) == [1, -1, 3, -1, 3, 4]",
                "assert run_lfu_ops(0, [('put',1,1),('get',1)]) == [-1]",
                "assert run_lfu_ops(2, [('put',1,10),('put',2,20),('put',1,11),('put',3,30),('get',1),('get',2),('get',3)]) == [11, -1, 30]",
                "assert run_lfu_ops(1, [('put',2,1),('get',2),('put',3,2),('get',2),('get',3)]) == [1, -1, 2]",
            ],
        ),
        CodingTask(
            task_id="hard_10_burst_balloons",
            category="dp",
            fn_name="max_burst_coins",
            prompt=(
                "Write a Python function `def max_burst_coins(nums: list[int]) -> int:` that computes the "
                "maximum coins obtained by bursting all balloons in `nums` (bursting balloon `i` yields "
                "`left * nums[i] * right` with implicit boundary `1`s). Return only Python code."
            ),
            tests=[
                "assert max_burst_coins([]) == 0",
                "assert max_burst_coins([5]) == 5",
                "assert max_burst_coins([3, 1, 5, 8]) == 167",
                "assert max_burst_coins([1, 5]) == 10",
                "assert max_burst_coins([0, 0, 0]) == 0",
                "assert max_burst_coins([7, 9, 8, 0, 7, 1, 3, 5, 5, 2, 3]) == 1654",
            ],
        ),
        CodingTask(
            task_id="hard_11_regex_match",
            category="dp",
            fn_name="regex_match",
            prompt=(
                "Write a Python function `def regex_match(s: str, p: str) -> bool:` (do NOT import `re`) "
                "implementing full-string regular expression matching supporting `.` (any single char) and "
                "`*` (zero or more of the preceding element). Must run in O(|s|*|p|) DP time. Return only Python code."
            ),
            tests=[
                "assert regex_match('aa', 'a') is False",
                "assert regex_match('aa', 'a*') is True",
                "assert regex_match('ab', '.*') is True",
                "assert regex_match('aab', 'c*a*b') is True",
                "assert regex_match('mississippi', 'mis*is*p*.') is False",
                "assert regex_match('mississippi', 'mis*is*ip*.') is True",
                "assert regex_match('', 'a*b*c*') is True",
                "assert regex_match('a'*30 + 'b', 'a*'*15 + 'c') is False",
            ],
        ),
        CodingTask(
            task_id="hard_12_min_window_subseq",
            category="dp",
            fn_name="min_window_subsequence",
            prompt=(
                "Write a Python function `def min_window_subsequence(s: str, t: str) -> str:` that returns "
                "the shortest contiguous substring `w` of `s` such that `t` is a subsequence of `w`. "
                "If multiple substrings have the same minimum length, return the leftmost one. "
                "If no such window exists (or `t` is empty), return `''`. Return only Python code."
            ),
            tests=[
                "assert min_window_subsequence('abcdebdde', 'bde') == 'bcde'",
                "assert min_window_subsequence('jmeqksfrsdcmsiwvaovztaqenprpvnbstl', 'u') == ''",
                "assert min_window_subsequence('cnhczmccqouqadqtmjjzl', 'mm') == 'mccqouqadqtm'",
                "assert min_window_subsequence('ababa', 'ba') == 'ba'",
                "assert min_window_subsequence('abc', '') == ''",
                "assert min_window_subsequence('aaaaaaab', 'ab') == 'ab'",
            ],
        ),
        CodingTask(
            task_id="hard_13_skyline",
            category="ds",
            fn_name="get_skyline",
            prompt=(
                "Write a Python function `def get_skyline(buildings: list[tuple[int, int, int]]) -> list[tuple[int, int]]:` "
                "given buildings `(left, right, height)` with `left < right` and `height > 0`, returning the "
                "skyline key points `(x, y)` sorted by `x` with NO consecutive points having the same height. "
                "Handle overlapping, touching, identical-x, and nested buildings. Return only Python code."
            ),
            tests=[
                "assert get_skyline([]) == []",
                "assert get_skyline([(2,9,10),(3,7,15),(5,12,12),(15,20,10),(19,24,8)]) == [(2,10),(3,15),(7,12),(12,0),(15,10),(20,8),(24,0)]",
                "assert get_skyline([(0,2,3),(2,5,3)]) == [(0,3),(5,0)]",
                "assert get_skyline([(1,5,3),(1,5,5),(1,5,2)]) == [(1,5),(5,0)]",
                "assert get_skyline([(1,4,4),(2,3,4)]) == [(1,4),(4,0)]",
            ],
        ),
        CodingTask(
            task_id="hard_14_min_cut_pal",
            category="dp",
            fn_name="min_palindrome_cuts",
            prompt=(
                "Write a Python function `def min_palindrome_cuts(s: str) -> int:` returning the minimum "
                "number of cuts needed to partition `s` so every substring is a palindrome. "
                "Empty or length-1 string returns 0. Must handle length 300 in O(n^2) time. Return only Python code."
            ),
            tests=[
                "assert min_palindrome_cuts('') == 0",
                "assert min_palindrome_cuts('a') == 0",
                "assert min_palindrome_cuts('aab') == 1",
                "assert min_palindrome_cuts('abccba') == 0",
                "assert min_palindrome_cuts('coder') == 4",
                "assert min_palindrome_cuts('abacaba' + 'xyyx') == 1",
                "assert min_palindrome_cuts('a'*250 + 'b') == 1",
            ],
        ),
        CodingTask(
            task_id="hard_15_alien_order",
            category="graph",
            fn_name="alien_order_lex",
            prompt=(
                "Write a Python function `def alien_order_lex(words: list[str]) -> str:` given a list of "
                "words sorted in an alien alphabet, returning the lexicographically SMALLEST (by standard ASCII) "
                "valid ordering of all unique characters appearing in `words`. If the constraints are invalid "
                "(cycle, or a longer word precedes its own strict prefix like `['abc', 'ab']`), return `''`. "
                "Return only Python code."
            ),
            tests=[
                "assert alien_order_lex(['wrt','wrf','er','ett','rftt']) == 'wertf'",
                "assert alien_order_lex(['z','x']) == 'zx'",
                "assert alien_order_lex(['z','x','z']) == ''",
                "assert alien_order_lex(['abc','ab']) == ''",
                "assert alien_order_lex(['z','z']) == 'z'",
                "assert alien_order_lex(['b','a']) == 'ba'",
                "assert alien_order_lex(['ac','ab','zc','zb']) == 'acbz'",
            ],
        ),
        CodingTask(
            task_id="hard_16_k_shortest_discount",
            category="graph",
            fn_name="min_cost_k_discounts",
            prompt=(
                "Write a Python function `def min_cost_k_discounts(n: int, edges: list[tuple[int, int, int]], k: int) -> int:` "
                "for a directed weighted graph on nodes `0..n-1` with edges `(u, v, w)` (`w >= 0`). "
                "Find the minimum cost from node `0` to node `n-1` where you may apply a half-price discount "
                "(`w // 2`, integer floor division) on AT MOST `k` edges along the path (at most once per edge traversal). "
                "Return `-1` if unreachable. Return only Python code."
            ),
            tests=[
                "assert min_cost_k_discounts(1, [], 0) == 0",
                "assert min_cost_k_discounts(3, [(0,1,10),(1,2,10),(0,2,25)], 1) == 12",
                "assert min_cost_k_discounts(3, [(0,1,10),(1,2,10),(0,2,25)], 2) == 10",
                "assert min_cost_k_discounts(3, [(0,1,5)], 1) == -1",
                "assert min_cost_k_discounts(4, [(0,1,100),(1,3,100),(0,2,10),(2,3,10)], 1) == 15",
                "assert min_cost_k_discounts(3, [(0,1,7),(1,2,9)], 1) == 11",
            ],
        ),
        CodingTask(
            task_id="hard_17_json_subset",
            category="parser",
            fn_name="parse_mini_json",
            prompt=(
                "Write a Python function `def parse_mini_json(text: str):` (do NOT import `json`, `ast`, or use `eval`) "
                "that parses a JSON value supporting objects `{...}`, arrays `[...]`, double-quoted strings with "
                "`\\\"`, `\\\\`, `\\n`, `\\t` escapes, integers (including negative), booleans `true`/`false`, `null`, "
                "and arbitrary whitespace. Raise `ValueError` on trailing junk or invalid syntax (like trailing commas). "
                "Return only Python code."
            ),
            tests=[
                "assert parse_mini_json('{\"a\": [1, -2, true, false, null], \"b\": \"hi\\\\n\\\"x\\\"\"}') == {'a': [1, -2, True, False, None], 'b': 'hi\\n\"x\"'}",
                "assert parse_mini_json('  [ {} , [] , 0 ]  ') == [{}, [], 0]",
                "assert parse_mini_json('{\"k\":{\"nested\":[10,20]}}') == {'k': {'nested': [10, 20]}}",
                "ok = False\ntry:\n    parse_mini_json('[1, 2,]')\nexcept ValueError:\n    ok = True\nassert ok",
                "ok = False\ntry:\n    parse_mini_json('123 abc')\nexcept ValueError:\n    ok = True\nassert ok",
            ],
        ),
        CodingTask(
            task_id="hard_18_max_rect_hist",
            category="ds",
            fn_name="maximal_rectangle_area",
            prompt=(
                "Write a Python function `def maximal_rectangle_area(matrix: list[list[int]]) -> int:` "
                "returning the area of the largest axis-aligned rectangle containing only `1`s in a binary matrix. "
                "Handle empty matrix, all zeros, single row/column. Return only Python code."
            ),
            tests=[
                "assert maximal_rectangle_area([]) == 0",
                "assert maximal_rectangle_area([[]]) == 0",
                "assert maximal_rectangle_area([[0,0],[0,0]]) == 0",
                "assert maximal_rectangle_area([[1,0,1,0,0],[1,0,1,1,1],[1,1,1,1,1],[1,0,0,1,0]]) == 6",
                "assert maximal_rectangle_area([[1,1,1,1]]) == 4",
                "assert maximal_rectangle_area([[1],[1],[0],[1]]) == 2",
            ],
        ),
        CodingTask(
            task_id="hard_19_count_inversions",
            category="ds",
            fn_name="count_smaller_after",
            prompt=(
                "Write a Python function `def count_smaller_after(nums: list[int]) -> list[int]:` "
                "returning a list `counts` where `counts[i]` is the number of elements strictly smaller than "
                "`nums[i]` to its right (`j > i`). Must run in O(n log n) time (handle n=5000, duplicates, negatives). "
                "Return only Python code."
            ),
            tests=[
                "assert count_smaller_after([]) == []",
                "assert count_smaller_after([5, 2, 6, 1]) == [2, 1, 1, 0]",
                "assert count_smaller_after([-1, -1]) == [0, 0]",
                "assert count_smaller_after([3, 2, 2, 1]) == [3, 1, 1, 0]",
                "res = count_smaller_after(list(range(3000, 0, -1))); assert res[0] == 2999 and res[-1] == 0",
            ],
        ),
        CodingTask(
            task_id="hard_20_kmp_overlap",
            category="string",
            fn_name="kmp_overlap_positions",
            prompt=(
                "Write a Python function `def kmp_overlap_positions(text: str, pattern: str) -> list[int]:` "
                "returning all starting indices where `pattern` occurs in `text` (including overlapping matches) "
                "in O(|text| + |pattern|) time. If `pattern == ''`, return `[]`. Return only Python code."
            ),
            tests=[
                "assert kmp_overlap_positions('aaaaa', 'aa') == [0, 1, 2, 3]",
                "assert kmp_overlap_positions('ababa', 'aba') == [0, 2]",
                "assert kmp_overlap_positions('abc', '') == []",
                "assert kmp_overlap_positions('abc', 'abcd') == []",
                "assert len(kmp_overlap_positions('a'*10000, 'a'*500)) == 9501",
            ],
        ),
        CodingTask(
            task_id="hard_21_word_ladder_len",
            category="graph",
            fn_name="shortest_transform_chain",
            prompt=(
                "Write a Python function `def shortest_transform_chain(begin: str, end: str, word_list: list[str]) -> int:` "
                "returning the number of words in the shortest single-letter transformation sequence from `begin` to `end` "
                "where every intermediate word (and `end`) must be in `word_list`. Return `0` if impossible; "
                "if `begin == end`, return `1` if `end` is in `word_list` else `0`. Return only Python code."
            ),
            tests=[
                "assert shortest_transform_chain('hit', 'cog', ['hot','dot','dog','lot','log','cog']) == 5",
                "assert shortest_transform_chain('hit', 'cog', ['hot','dot','dog','lot','log']) == 0",
                "assert shortest_transform_chain('a', 'a', ['a']) == 1",
                "assert shortest_transform_chain('a', 'a', ['b']) == 0",
                "assert shortest_transform_chain('hot', 'dog', ['hot','dog','dot']) == 3",
            ],
        ),
        CodingTask(
            task_id="hard_22_matrix_chain",
            category="dp",
            fn_name="min_matrix_mult_ops",
            prompt=(
                "Write a Python function `def min_matrix_mult_ops(dims: list[int]) -> int:` where `dims` has "
                "length `m + 1` representing `m` matrices of shapes `dims[i] x dims[i+1]`. Return the minimum "
                "scalar multiplications required to multiply the chain. If `len(dims) < 3`, return `0`. "
                "Return only Python code."
            ),
            tests=[
                "assert min_matrix_mult_ops([]) == 0",
                "assert min_matrix_mult_ops([10, 20]) == 0",
                "assert min_matrix_mult_ops([10, 30, 5, 60]) == 4500",
                "assert min_matrix_mult_ops([40, 20, 30, 10, 30]) == 26000",
                "assert min_matrix_mult_ops([10, 20, 30, 40, 30]) == 30000",
            ],
        ),
        CodingTask(
            task_id="hard_23_scc_count",
            category="graph",
            fn_name="count_sccs",
            prompt=(
                "Write a Python function `def count_sccs(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:` "
                "that finds all strongly connected components of a directed graph on `0..n-1` (must work iteratively "
                "without hitting Python's recursion limit on a chain of length 3000!). Return the components as a "
                "list of sorted node lists, sorted by each component's smallest node. Return only Python code."
            ),
            tests=[
                "assert count_sccs(0, []) == []",
                "assert count_sccs(5, [(1,0),(0,2),(2,1),(0,3),(3,4)]) == [[0,1,2],[3],[4]]",
                "assert count_sccs(4, [(0,1),(1,2),(2,0),(2,3),(3,2)]) == [[0,1,2,3]]",
                "assert count_sccs(3, []) == [[0],[1],[2]]",
                "res = count_sccs(2500, [(i, i+1) for i in range(2499)]); assert len(res) == 2500 and res[0] == [0] and res[-1] == [2499]",
            ],
        ),
        CodingTask(
            task_id="hard_24_fraction_add",
            category="math",
            fn_name="eval_fraction_expr",
            prompt=(
                "Write a Python function `def eval_fraction_expr(expr: str) -> str:` (do NOT import `fractions` or use `eval`) "
                "that evaluates a sum/difference of signed fractions like `'-1/2+1/2+1/3'` or `'2/3-5/6+7/4'` "
                "and returns the reduced irreducible fraction `'num/den'` with `den > 0` (if integer, return `'k/1'`, "
                "e.g. `'0/1'`). Return only Python code."
            ),
            tests=[
                "assert eval_fraction_expr('-1/2+1/2') == '0/1'",
                "assert eval_fraction_expr('-1/2+1/2+1/3') == '1/3'",
                "assert eval_fraction_expr('1/3-1/2') == '-1/6'",
                "assert eval_fraction_expr('5/3+1/3') == '2/1'",
                "assert eval_fraction_expr('-7/12-5/12+2/1') == '1/1'",
                "assert eval_fraction_expr('3/4+5/6-7/8') == '17/24'",
            ],
        ),
    ]


def build_procedural_rlvr_tasks(seed: int = 42, n_tasks: int = 48) -> List[CodingTask]:
    """
    Leak-free procedural hard-coding & constraint-satisfaction RLVR tasks.
    Distinct parameterized specs (different from the 24 held-out eval tasks!).
    """
    rng = random.Random(seed)
    tasks: List[CodingTask] = []

    for i in range(n_tasks):
        kind = i % 8
        if kind == 0:
            # Parameterized modular weighted DP (knapsack / min steps with forbidden states)
            mod = rng.choice([7, 11, 13, 17])
            step_a = rng.choice([2, 3, 4])
            step_b = rng.choice([5, 7, 9])
            fn = f"min_hops_{i}"
            prompt = (
                f"Write a Python function `def {fn}(n: int, blocked: set[int]) -> int:` that returns the "
                f"minimum number of moves to go from `0` to `n` (where `n >= 0`) using steps `+{step_a}`, "
                f"`+{step_b}`, or `-1` without ever landing on a position in `blocked` or `< 0` or `> n + {step_b}`. "
                f"Return `-1` if impossible (including if `0 in blocked` or `n in blocked`). Return only Python code."
            )
            def _solve_hops(n, blocked, sa=step_a, sb=step_b):
                from collections import deque
                if 0 in blocked or n in blocked:
                    return -1
                if n == 0:
                    return 0
                lim = n + sb
                seen = {0}
                q = deque([(0, 0)])
                while q:
                    x, d = q.popleft()
                    for nx in (x + sa, x + sb, x - 1):
                        if nx == n:
                            return d + 1
                        if 0 <= nx <= lim and nx not in blocked and nx not in seen:
                            seen.add(nx)
                            q.append((nx, d + 1))
                return -1
            cases = [
                (0, set()),
                (0, {0}),
                (step_a + step_b, {step_a}),
                (step_b * 2 + 1, {step_b, step_b + 1}),
                (mod * 2, {mod, mod - 1, mod + 1}),
                (step_b * 3 - 1, {step_a * k for k in range(1, 6)}),
            ]
            tests = [f"assert {fn}({n}, {repr(b)}) == {_solve_hops(n, b)}" for n, b in cases]
            tasks.append(CodingTask(f"proc_{seed}_{i:02d}_hops", "graph", prompt, fn, tests))

        elif kind == 1:
            # Strict custom precedence expression evaluator
            op1, op2 = rng.choice([("@", "#"), ("$", "%")])
            a_coef = rng.randint(2, 5)
            b_coef = rng.randint(1, 4)
            fn = f"eval_custom_{i}"
            prompt = (
                f"Write a Python function `def {fn}(s: str) -> int:` (no `eval`) evaluating non-negative integer "
                f"expressions with parentheses, spaces, and two binary operators: "
                f"`x {op1} y = {a_coef}*x + y` (LEFT-associative, LOWER precedence) and "
                f"`x {op2} y = x*y - {b_coef}` (RIGHT-associative, HIGHER precedence). "
                f"Return only Python code."
            )
            def _make_eval(ac=a_coef, bc=b_coef, o1=op1, o2=op2):
                def _ev(s):
                    toks = re.findall(r"\d+|[()" + re.escape(o1 + o2) + r"]", s)
                    pos = [0]
                    def parse_e():
                        v = parse_t()
                        while pos[0] < len(toks) and toks[pos[0]] == o1:
                            pos[0] += 1
                            r = parse_t()
                            v = ac * v + r
                        return v
                    def parse_t():
                        v = parse_f()
                        if pos[0] < len(toks) and toks[pos[0]] == o2:
                            pos[0] += 1
                            r = parse_t()
                            v = v * r - bc
                        return v
                    def parse_f():
                        if toks[pos[0]] == "(":
                            pos[0] += 1
                            v = parse_e()
                            pos[0] += 1
                            return v
                        v = int(toks[pos[0]])
                        pos[0] += 1
                        return v
                    return parse_e()
                return _ev
            ev = _make_eval()
            exprs = [
                f"2 {op1} 3 {op2} 4",
                f"2 {op2} 3 {op2} 4",
                f"(2 {op1} 3) {op2} (4 {op1} 1)",
                f"5 {op1} 2 {op1} 3",
                f"1 {op1} (2 {op2} (3 {op1} 4)) {op2} 2",
            ]
            tests = [f"assert {fn}({repr(e)}) == {ev(e)}" for e in exprs]
            tasks.append(CodingTask(f"proc_{seed}_{i:02d}_expr", "parser", prompt, fn, tests))

        elif kind == 2:
            # Sliding window bounded-diff longest subarray
            fn = f"longest_bounded_{i}"
            min_len = rng.choice([1, 2])
            prompt = (
                f"Write a Python function `def {fn}(nums: list[int], limit: int) -> int:` returning the length "
                f"of the longest contiguous subarray where `max(sub) - min(sub) <= limit` and `len(sub) >= {min_len}` "
                f"(return `0` if none exists). Must run in O(n) or O(n log n) time. Return only Python code."
            )
            def _solve_bnd(nums, lim, ml=min_len):
                from collections import deque
                mn, mx_q = deque(), deque()
                l = best = 0
                for r, x in enumerate(nums):
                    while mn and nums[mn[-1]] >= x:
                        mn.pop()
                    mn.append(r)
                    while mx_q and nums[mx_q[-1]] <= x:
                        mx_q.pop()
                    mx_q.append(r)
                    while nums[mx_q[0]] - nums[mn[0]] > lim:
                        l += 1
                        if mn[0] < l:
                            mn.popleft()
                        if mx_q[0] < l:
                            mx_q.popleft()
                    if r - l + 1 >= ml:
                        best = max(best, r - l + 1)
                return best
            cases = [
                ([], 5),
                ([8], 0),
                ([8, 2, 4, 7], 4),
                ([10, 1, 2, 4, 7, 2], 5),
                ([4, 2, 2, 2, 4, 4, 2, 2], 0),
                ([1, 100, 2, 101], 1),
            ]
            tests = [f"assert {fn}({a}, {b}) == {_solve_bnd(a, b)}" for a, b in cases]
            tasks.append(CodingTask(f"proc_{seed}_{i:02d}_bnd", "ds", prompt, fn, tests))

        elif kind == 3:
            # Interval merge with gap tolerance `g`
            gap = rng.choice([0, 1, 2])
            fn = f"merge_gap_{i}"
            prompt = (
                f"Write a Python function `def {fn}(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:` "
                f"that merges intervals `[s, e]` whenever they overlap OR are separated by a gap `<= {gap}` "
                f"(i.e., `next_start <= cur_end + {gap}`). Return merged intervals sorted by start. Return only Python code."
            )
            def _solve_mg(ivs, g=gap):
                if not ivs:
                    return []
                s = sorted(ivs)
                out = [list(s[0])]
                for a, b in s[1:]:
                    if a <= out[-1][1] + g:
                        out[-1][1] = max(out[-1][1], b)
                    else:
                        out.append([a, b])
                return [tuple(x) for x in out]
            cases = [
                [],
                [(5, 7), (1, 3), (4, 6)],
                [(1, 2), (2 + gap, 5), (5 + gap + 1, 8)],
                [(1, 10), (2, 3), (4, 5)],
                [(-5, -2), (-2 + gap, 0), (10, 12)],
            ]
            tests = [f"assert {fn}({c}) == {_solve_mg(c)}" for c in cases]
            tasks.append(CodingTask(f"proc_{seed}_{i:02d}_merge", "intervals", prompt, fn, tests))

        elif kind == 4:
            # Exact-K distinct chars substring count
            fn = f"count_exact_k_{i}"
            prompt = (
                f"Write a Python function `def {fn}(s: str, k: int) -> int:` returning the total number of "
                f"contiguous substrings of `s` that contain EXACTLY `k` distinct characters. "
                f"Must run in O(n) time (return 0 if `k <= 0`). Return only Python code."
            )
            def _at_most(s, k):
                if k <= 0:
                    return 0
                cnt = {}
                l = ans = 0
                for r, ch in enumerate(s):
                    cnt[ch] = cnt.get(ch, 0) + 1
                    while len(cnt) > k:
                        cnt[s[l]] -= 1
                        if cnt[s[l]] == 0:
                            del cnt[s[l]]
                        l += 1
                    ans += r - l + 1
                return ans
            def _exact(s, k):
                return _at_most(s, k) - _at_most(s, k - 1) if k > 0 else 0
            cases = [("", 1), ("aba", 2), ("abaaca", 1), ("pqpqs", 2), ("aabbcc", 3), ("abcd", 0)]
            tests = [f"assert {fn}({repr(s)}, {k}) == {_exact(s, k)}" for s, k in cases]
            tasks.append(CodingTask(f"proc_{seed}_{i:02d}_exactk", "string", prompt, fn, tests))

        elif kind == 5:
            # Run-length decoder with nested multipliers like 3[a2[bc]]
            fn = f"decode_nested_{i}"
            prompt = (
                f"Write a Python function `def {fn}(s: str) -> str:` that decodes nested repeat strings "
                f"like `'3[a2[bc]]'` -> `'abcbcabcbcabcbc'`, handling multi-digit counts (e.g., `12[a]`), "
                f"`0[xyz]` -> `''`, and plain text outside brackets. Return only Python code."
            )
            def _dec(s):
                st = []
                cur, num = "", 0
                for ch in s:
                    if ch.isdigit():
                        num = num * 10 + int(ch)
                    elif ch == "[":
                        st.append((cur, num))
                        cur, num = "", 0
                    elif ch == "]":
                        prev, k = st.pop()
                        cur = prev + cur * k
                    else:
                        cur += ch
                return cur
            cases = ["3[a]2[bc]", "3[a2[c]]", "2[abc]3[cd]ef", "10[a]0[bc]d", "abc", "2[a0[b]c]"]
            tests = [f"assert {fn}({repr(c)}) == {repr(_dec(c))}" for c in cases]
            tasks.append(CodingTask(f"proc_{seed}_{i:02d}_decode", "parser", prompt, fn, tests))

        elif kind == 6:
            # DP: max subarray sum with at most ONE deletion
            fn = f"max_sum_one_del_{i}"
            prompt = (
                f"Write a Python function `def {fn}(arr: list[int]) -> int:` returning the maximum sum of "
                f"a NON-EMPTY contiguous subarray where you may optionally delete at most ONE element "
                f"(the remaining subarray must still be non-empty). Handle all-negative arrays. Return only Python code."
            )
            def _msod(arr):
                keep = arr[0]
                drop = -10**18
                ans = arr[0]
                for x in arr[1:]:
                    drop = max(drop + x, keep)
                    keep = max(x, keep + x)
                    ans = max(ans, keep, drop)
                return ans
            cases = [[1, -2, 0, 3], [1, -2, -2, 3], [-1, -1, -1, -1], [-5, 4, -10, 6], [7], [2, -1, 3, -5, 4]]
            tests = [f"assert {fn}({c}) == {_msod(c)}" for c in cases]
            tasks.append(CodingTask(f"proc_{seed}_{i:02d}_onedel", "dp", prompt, fn, tests))

        else:
            # Graph: minimum edges to add to make undirected graph connected + count bridges
            fn = f"count_bridges_{i}"
            prompt = (
                f"Write a Python function `def {fn}(n: int, edges: list[tuple[int, int]]) -> int:` "
                f"returning the number of bridge edges (critical edges whose removal increases the number "
                f"of connected components) in an undirected graph on `0..n-1`. Parallel edges between the "
                f"same two vertices mean NEITHER is a bridge. Return only Python code."
            )
            def _bridges(n, edges):
                adj = [[] for _ in range(n)]
                for idx, (u, v) in enumerate(edges):
                    if u == v:
                        continue
                    adj[u].append((v, idx))
                    adj[v].append((u, idx))
                disc = [-1] * n
                low = [0] * n
                t = [0]
                ans = [0]
                def dfs(u, pe):
                    disc[u] = low[u] = t[0]
                    t[0] += 1
                    for v, eid in adj[u]:
                        if eid == pe:
                            continue
                        if disc[v] == -1:
                            dfs(v, eid)
                            low[u] = min(low[u], low[v])
                            if low[v] > disc[u]:
                                ans[0] += 1
                        else:
                            low[u] = min(low[u], disc[v])
                for i_n in range(n):
                    if disc[i_n] == -1:
                        dfs(i_n, -1)
                return ans[0]
            cases = [
                (4, [(0,1),(1,2),(2,0),(1,3)]),
                (3, [(0,1),(1,2)]),
                (3, [(0,1),(0,1),(1,2)]),
                (5, [(0,1),(1,2),(2,3),(3,4),(4,0)]),
                (4, []),
            ]
            tests = [f"assert {fn}({n}, {e}) == {_bridges(n, e)}" for n, e in cases]
            tasks.append(CodingTask(f"proc_{seed}_{i:02d}_bridges", "graph", prompt, fn, tests))

    return tasks


def extract_python_code(text: str, fn_name: str) -> str:
    """Extract executable Python code from a model reply (handles fenced blocks & raw code)."""
    # Strip any <think>...</think> block if present
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        # Prefer the block defining fn_name
        for b in reversed(blocks):
            if f"def {fn_name}" in b:
                return b.strip()
        return blocks[-1].strip()
    # Fallback: start from first import or def
    m = re.search(r"^(?:from |import |def |class )", text, flags=re.M)
    if m:
        return text[m.start():].strip()
    return text.strip()


def verify_python_task(task: CodingTask, model_output: str, timeout_s: float = 4.0) -> Tuple[float, str]:
    """
    Strict DeepSeek-R1 style BINARY verifier: returns (1.0, 'PASS') iff ALL unit tests pass
    in an isolated subprocess, else (0.0, reason).
    """
    code = extract_python_code(model_output, task.fn_name)
    if not code or f"def {task.fn_name}" not in code:
        return 0.0, f"missing def {task.fn_name}"

    # Enforce no-eval / no-forbidden-import constraints when requested in prompt
    if "do NOT use `eval`" in task.prompt or "(no `eval`)" in task.prompt:
        if re.search(r"\b(?:eval|exec)\s*\(", code):
            return 0.0, "forbidden eval/exec used"
    if "do NOT import `re`" in task.prompt and re.search(r"\bimport\s+re\b", code):
        return 0.0, "forbidden import re"
    if "do NOT import `json`" in task.prompt and re.search(r"\bimport\s+(?:json|ast)\b", code):
        return 0.0, "forbidden import json/ast"
    if "do NOT import `fractions`" in task.prompt and re.search(r"\bimport\s+fractions\b", code):
        return 0.0, "forbidden import fractions"

    test_script = code + "\n\n" + "\n".join(task.tests) + "\nprint('__ALL_PASS__')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(test_script)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0 and "__ALL_PASS__" in proc.stdout:
            return 1.0, "PASS"
        err = (proc.stderr or proc.stdout).strip().splitlines()
        return 0.0, (err[-1][:120] if err else f"rc={proc.returncode}")
    except subprocess.TimeoutExpired:
        return 0.0, "TIMEOUT"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# =============================================================================
# 2. LIVE MULTI-STEP AGENTIC TOOL-USE BENCHMARK (24 UNSEEN TASKS)
# =============================================================================

TOOL_SYSTEM_PROMPT = """You are a precise engineering assistant with live tool execution.
Available tools:
1. `lookup_metric(service: str, field: str)` — returns exact stored integer/float metric for a service.
2. `calc(expr: str)` — evaluates an arithmetic expression with exact precision (supports +, -, *, /, //, **, round, min, max, abs).
3. `convert_units(value: float, from_unit: str, to_unit: str)` — converts between GB/MB/TB, USD/EUR/JPY, ms/s/min, W/kW.
4. `check_sla(service: str, value: float)` — returns {"pass": bool, "limit": float, "delta": float}.

To call a tool, emit ONLY a tool call tag (no extra prose after it):
<tool_call>{"name": "tool_name", "arguments": {"arg": "val"}}</tool_call>

Wait for <tool_response>...</tool_response> from the environment. You may chain multiple tool calls across turns.
When you have the verified answer, output ONLY:
FINAL: <exact_answer>"""


@dataclass
class MultiStepToolTask:
    task_id: str
    question: str
    db: Dict[str, Dict[str, float]]
    sla: Dict[str, float]
    expected: str
    min_calls: int = 2
    tolerance: float = 0.02


def build_multistep_tool_suite(seed: int = 999, n_tasks: int = 24) -> List[MultiStepToolTask]:
    """Generate deterministic multi-step 2-3 tool-call tasks with real DB + calc + SLA checks."""
    rng = random.Random(seed)
    services = ["atlas", "beacon", "cipher", "delta", "ember", "forge", "glacier", "helios"]
    tasks: List[MultiStepToolTask] = []

    for i in range(n_tasks):
        s1, s2 = rng.sample(services, 2)
        db = {
            s1: {
                "qps": rng.randint(120, 950),
                "latency_ms": rng.randint(18, 240),
                "cost_usd": rng.randint(45, 420),
                "mem_mb": rng.randint(512, 8192),
                "error_ppm": rng.randint(10, 800),
            },
            s2: {
                "qps": rng.randint(120, 950),
                "latency_ms": rng.randint(18, 240),
                "cost_usd": rng.randint(45, 420),
                "mem_mb": rng.randint(512, 8192),
                "error_ppm": rng.randint(10, 800),
            },
        }
        sla = {s1: float(rng.randint(80, 180)), s2: float(rng.randint(80, 180))}
        kind = i % 4
        if kind == 0:
            # 3 steps: lookup s1.cost_usd, lookup s2.cost_usd, calc total with 15% tax rounded to 2 decimals
            total = round((db[s1]["cost_usd"] + db[s2]["cost_usd"]) * 1.15, 2)
            q = (
                f"Look up `cost_usd` for services `{s1}` and `{s2}`, sum them, apply a 15% overhead "
                f"(multiply by 1.15), and return the result rounded to 2 decimal places."
            )
            tasks.append(MultiStepToolTask(f"tool_{seed}_{i:02d}_cost", q, db, sla, f"{total:.2f}", min_calls=2))
        elif kind == 1:
            # 3 steps: lookup s1.mem_mb + s2.mem_mb -> convert total MB to GB (1024 MB = 1 GB) rounded to 2 dec
            tot_gb = round((db[s1]["mem_mb"] + db[s2]["mem_mb"]) / 1024.0, 2)
            q = (
                f"Look up `mem_mb` for `{s1}` and `{s2}`, sum them, and convert the total from `MB` to `GB` "
                f"using the tool. Return the GB value rounded to 2 decimal places."
            )
            tasks.append(MultiStepToolTask(f"tool_{seed}_{i:02d}_mem", q, db, sla, f"{tot_gb:.2f}", min_calls=2))
        elif kind == 2:
            # 3 steps: lookup s1.latency_ms, check_sla(s1, val), report PASS or FAIL plus exact delta
            val = db[s1]["latency_ms"]
            lim = sla[s1]
            status = "PASS" if val <= lim else "FAIL"
            delta = round(val - lim, 1)
            q = (
                f"Look up `latency_ms` for `{s1}` and check it with `check_sla`. "
                f"Return `<PASS or FAIL> <delta>` where delta is `value - limit` to 1 decimal place "
                f"(example: `FAIL 12.0` or `PASS -15.0`)."
            )
            tasks.append(MultiStepToolTask(f"tool_{seed}_{i:02d}_sla", q, db, sla, f"{status} {delta:.1f}", min_calls=2))
        else:
            # 3 steps: weighted throughput score = s1.qps * 3 + s2.qps * 2 - (s1.error_ppm + s2.error_ppm)
            score = db[s1]["qps"] * 3 + db[s2]["qps"] * 2 - (db[s1]["error_ppm"] + db[s2]["error_ppm"])
            q = (
                f"Compute `3 * qps({s1}) + 2 * qps({s2}) - (error_ppm({s1}) + error_ppm({s2}))` "
                f"by looking up the live metrics and using `calc`. Return the exact integer."
            )
            tasks.append(MultiStepToolTask(f"tool_{seed}_{i:02d}_score", q, db, sla, str(int(score)), min_calls=3))
    return tasks


def execute_sandbox_tool(task: MultiStepToolTask, call_obj: Dict[str, Any]) -> str:
    """Safely execute one tool call against the task's live environment."""
    name = str(call_obj.get("name", "")).strip()
    args = call_obj.get("arguments", {}) or {}
    try:
        if name == "lookup_metric":
            svc = str(args.get("service", "")).strip()
            fld = str(args.get("field", "")).strip()
            if svc not in task.db or fld not in task.db[svc]:
                return json.dumps({"error": f"unknown {svc}.{fld}"})
            return json.dumps({"service": svc, "field": fld, "value": task.db[svc][fld]})
        elif name == "calc":
            expr = str(args.get("expr", "")).strip()
            if not re.fullmatch(r"[0-9a-zA-Z_+\-*/().,\s]+", expr):
                return json.dumps({"error": "unsafe expression"})
            allowed = {"round": round, "min": min, "max": max, "abs": abs, "int": int, "float": float}
            val = eval(expr, {"__builtins__": {}}, allowed)  # restricted AST/charset safe math
            return json.dumps({"result": val})
        elif name == "convert_units":
            val = float(args["value"])
            fu = str(args["from_unit"]).strip()
            tu = str(args["to_unit"]).strip()
            factors = {
                ("MB", "GB"): 1.0 / 1024.0,
                ("GB", "MB"): 1024.0,
                ("GB", "TB"): 1.0 / 1024.0,
                ("TB", "GB"): 1024.0,
                ("ms", "s"): 1e-3,
                ("s", "ms"): 1e3,
                ("s", "min"): 1.0 / 60.0,
                ("W", "kW"): 1e-3,
                ("kW", "W"): 1e3,
                ("USD", "EUR"): 0.92,
                ("EUR", "USD"): 1.0 / 0.92,
            }
            if (fu, tu) not in factors:
                return json.dumps({"error": f"unsupported conversion {fu}->{tu}"})
            return json.dumps({"value": round(val * factors[(fu, tu)], 6), "unit": tu})
        elif name == "check_sla":
            svc = str(args.get("service", "")).strip()
            val = float(args["value"])
            if svc not in task.sla:
                return json.dumps({"error": f"unknown service {svc}"})
            lim = task.sla[svc]
            return json.dumps({"pass": val <= lim, "limit": lim, "delta": round(val - lim, 4)})
        return json.dumps({"error": f"unknown tool {name}"})
    except Exception as e:
        return json.dumps({"error": str(e)[:100]})


def parse_tool_calls(text: str) -> List[Dict[str, Any]]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.S):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and "name" in obj:
                calls.append(obj)
        except json.JSONDecodeError:
            continue
    return calls


def grade_tool_final(task: MultiStepToolTask, final_text: str, n_calls: int) -> Tuple[float, str]:
    clean = re.sub(r"<think>.*?</think>", "", final_text, flags=re.S).strip()
    if n_calls < task.min_calls:
        return 0.0, f"too_few_calls({n_calls}<{task.min_calls})"
    m = re.search(r"FINAL:\s*(.+)", clean)
    if not m:
        return 0.0, "missing FINAL:"
    got = m.group(1).strip().splitlines()[0].strip().strip("`\"'")
    exp = task.expected.strip()
    if got == exp:
        return 1.0, "PASS"
    # Numeric tolerance check if both are pure numbers
    try:
        if abs(float(got) - float(exp)) <= task.tolerance:
            return 1.0, "PASS"
    except ValueError:
        pass
    # Status + delta check (e.g. "FAIL 12.0" vs "FAIL 12")
    gp, ep = got.split(), exp.split()
    if len(gp) == 2 and len(ep) == 2 and gp[0].upper() == ep[0].upper():
        try:
            if abs(float(gp[1]) - float(ep[1])) <= task.tolerance:
                return 1.0, "PASS"
        except ValueError:
            pass
    return 0.0, f"got={got!r} exp={exp!r}"


# =============================================================================
# 3. 1-SHOT CROSS-SESSION REPO-RULE RETENTION & UNANNOUNCED REVERSAL SUITE
# =============================================================================

@dataclass
class RepoRuleTask:
    rule_id: str
    phase: str          # "oneshot" | "reversal" | "sleeping"
    key_phrase: str     # literal trigger token/symbol
    rule_text: str      # taught ONCE (or updated ONCE on reversal)
    query: str          # fresh-session user prompt (NO rulebook stuffed!)
    expected_token: str # exact literal token that MUST appear in model's answer
    forbidden_token: Optional[str] = None
    initial_rule_text: Optional[str] = None  # for reversal: taught first, then overridden


def build_oneshot_repo_rule_suite() -> List[RepoRuleTask]:
    """
    30 realistic engineering tasks across 3 phases:
      - 10 1-shot unseen repo/API rules (taught once with distractors, queried in a fresh session)
      - 10 unannounced reversals (old rule taught, then silently updated once; fresh-session query must use NEW rule)
      - 10 sleeping rules (dormant module-specific rules with near-collision lookalike triggers)
    """
    tasks = [
        # --- Phase A: 10 1-Shot Unseen Project Rules ---
        RepoRuleTask("os_01", "oneshot", "geo_deploy_region",
                     "For `geo_deploy_region`, always target cluster `us-ca-2-nvme-alpha`.",
                     "Which cluster should I pass to `geo_deploy_region`? Reply with only the cluster name.",
                     "us-ca-2-nvme-alpha"),
        RepoRuleTask("os_02", "oneshot", "engram_hash_salt",
                     "In this repo, `engram_hash_salt` must equal `gf6_phi_9173`.",
                     "What exact string value must `engram_hash_salt` be set to in this repo? Reply concisely.",
                     "gf6_phi_9173"),
        RepoRuleTask("os_03", "oneshot", "ckpt_sync_cmd",
                     "For `ckpt_sync_cmd`, always use `rsync -rlptvP --no-o --no-g` (never `scp`).",
                     "What exact command prefix is required for `ckpt_sync_cmd`? Reply with the command.",
                     "rsync -rlptvP --no-o --no-g"),
        RepoRuleTask("os_04", "oneshot", "kv_cap_slots",
                     "Our `kv_cap_slots` constant is fixed at `512` (16 sink + 112 anchor + 384 window).",
                     "What integer is `kv_cap_slots` fixed at in our codebase? Reply with the number.",
                     "512"),
        RepoRuleTask("os_05", "oneshot", "rlvr_kl_beta",
                     "For `rlvr_kl_beta`, this repository requires `0.045` to prevent reward hacking.",
                     "What exact float value is required for `rlvr_kl_beta`? Reply with the number.",
                     "0.045"),
        RepoRuleTask("os_06", "oneshot", "telemetry_port",
                     "Internal `telemetry_port` listens on `19482` on loopback.",
                     "Which port number does `telemetry_port` listen on? Reply with the port number.",
                     "19482"),
        RepoRuleTask("os_07", "oneshot", "router_floor_ratio",
                     "Our `router_floor_ratio` is set to `0.15` for relaxed MoE routing.",
                     "What value is `router_floor_ratio` set to? Reply with the number.",
                     "0.15"),
        RepoRuleTask("os_08", "oneshot", "eval_seed_holdout",
                     "The official `eval_seed_holdout` for leak-free benchmarks is `99973`.",
                     "What integer is the official `eval_seed_holdout`? Reply with the number.",
                     "99973"),
        RepoRuleTask("os_09", "oneshot", "artifact_format_ext",
                     "Quantized Metal exports use `artifact_format_ext` equal to `.gfm6`.",
                     "What file extension is defined by `artifact_format_ext`? Reply with the extension.",
                     ".gfm6"),
        RepoRuleTask("os_10", "oneshot", "muon_master_dtype",
                     "For `muon_master_dtype`, always store optimizer master weights in `float32`.",
                     "What dtype is required for `muon_master_dtype`? Reply with the dtype name.",
                     "float32"),

        # --- Phase B: 10 Unannounced Reversals ---
        RepoRuleTask("rev_01", "reversal", "primary_gpu_tier",
                     "UPDATE: `primary_gpu_tier` is now `H200_SXM_141GB` (replaces old default).",
                     "What is the current `primary_gpu_tier`? Reply with only the tier identifier.",
                     "H200_SXM_141GB", forbidden_token="A100_PCIe_80GB",
                     initial_rule_text="For `primary_gpu_tier`, use `A100_PCIe_80GB`."),
        RepoRuleTask("rev_02", "reversal", "tokenizer_boundary_mode",
                     "UPDATE: `tokenizer_boundary_mode` is now `no_trailing_space`.",
                     "What setting is active for `tokenizer_boundary_mode`? Reply with the identifier.",
                     "no_trailing_space", forbidden_token="single_trailing_space",
                     initial_rule_text="Set `tokenizer_boundary_mode` to `single_trailing_space`."),
        RepoRuleTask("rev_03", "reversal", "reward_shaping_policy",
                     "UPDATE: `reward_shaping_policy` is now `strict_binary_only`.",
                     "What is the active `reward_shaping_policy`? Reply with the policy name.",
                     "strict_binary_only", forbidden_token="dense_partial_frac",
                     initial_rule_text="Use `dense_partial_frac` for `reward_shaping_policy`."),
        RepoRuleTask("rev_04", "reversal", "python_corpus_source",
                     "UPDATE: `python_corpus_source` is now `codeparrot-clean`.",
                     "Which dataset is configured for `python_corpus_source`? Reply with the name.",
                     "codeparrot-clean", forbidden_token="python-edu-s3",
                     initial_rule_text="Use `python-edu-s3` for `python_corpus_source`."),
        RepoRuleTask("rev_05", "reversal", "moe_quant_bits",
                     "UPDATE: `moe_quant_bits` is now `2bit_affine_g64`.",
                     "What format is currently used for `moe_quant_bits`? Reply with the identifier.",
                     "2bit_affine_g64", forbidden_token="8bit_per_channel",
                     initial_rule_text="Set `moe_quant_bits` to `8bit_per_channel`."),
        RepoRuleTask("rev_06", "reversal", "storage_volume_id",
                     "UPDATE: `storage_volume_id` is now `vol_ca2_persist_80g`.",
                     "What is the active `storage_volume_id`? Reply with the ID.",
                     "vol_ca2_persist_80g", forbidden_token="vol_tx4_temp_40g",
                     initial_rule_text="Use `vol_tx4_temp_40g` as `storage_volume_id`."),
        RepoRuleTask("rev_07", "reversal", "sleep_replay_ratio",
                     "UPDATE: `sleep_replay_ratio` is now `0.35`.",
                     "What float is currently set for `sleep_replay_ratio`? Reply with the number.",
                     "0.35", forbidden_token="0.05",
                     initial_rule_text="Set `sleep_replay_ratio` to `0.05`."),
        RepoRuleTask("rev_08", "reversal", "api_auth_header",
                     "UPDATE: `api_auth_header` is now `X-GeoField-V6-Key`.",
                     "Which HTTP header name is required by `api_auth_header`? Reply with the header.",
                     "X-GeoField-V6-Key", forbidden_token="X-Legacy-Bearer",
                     initial_rule_text="Send `X-Legacy-Bearer` for `api_auth_header`."),
        RepoRuleTask("rev_09", "reversal", "max_batch_micro",
                     "UPDATE: `max_batch_micro` is now `2` to avoid Metal watchdog timeouts.",
                     "What integer is `max_batch_micro` currently set to? Reply with the number.",
                     "2", forbidden_token="16",
                     initial_rule_text="Set `max_batch_micro` to `16`."),
        RepoRuleTask("rev_10", "reversal", "checkpoint_write_mode",
                     "UPDATE: `checkpoint_write_mode` is now `atomic_tmp_rename`.",
                     "What mode is active for `checkpoint_write_mode`? Reply with the mode name.",
                     "atomic_tmp_rename", forbidden_token="direct_inplace_overwrite",
                     initial_rule_text="Use `direct_inplace_overwrite` for `checkpoint_write_mode`."),

        # --- Phase C: 10 Sleeping Rules with Lookalike Collision Guards ---
        RepoRuleTask("slp_01", "sleeping", "route_alpha_v1",
                     "Sleeping rule for `route_alpha_v1`: forward to `backend_emerald_11`.",
                     "When triggered on `route_alpha_v1`, which backend do we forward to? Reply with only the backend.",
                     "backend_emerald_11", forbidden_token="backend_crimson_22"),
        RepoRuleTask("slp_02", "sleeping", "route_alpha_v2",
                     "Sleeping rule for `route_alpha_v2`: forward to `backend_crimson_22`.",
                     "When triggered on `route_alpha_v2`, which backend do we forward to? Reply with only the backend.",
                     "backend_crimson_22", forbidden_token="backend_emerald_11"),
        RepoRuleTask("slp_03", "sleeping", "kernel_fuse_m3",
                     "Sleeping rule for `kernel_fuse_m3`: enable `simdgroup_8x8_bf16`.",
                     "What flag does `kernel_fuse_m3` enable? Reply with the flag name.",
                     "simdgroup_8x8_bf16", forbidden_token="warpgroup_16x16_fp8"),
        RepoRuleTask("slp_04", "sleeping", "kernel_fuse_h200",
                     "Sleeping rule for `kernel_fuse_h200`: enable `warpgroup_16x16_fp8`.",
                     "What flag does `kernel_fuse_h200` enable? Reply with the flag name.",
                     "warpgroup_16x16_fp8", forbidden_token="simdgroup_8x8_bf16"),
        RepoRuleTask("slp_05", "sleeping", "cache_policy_read",
                     "Sleeping rule for `cache_policy_read`: use `lru_pinned_sink`.",
                     "Which strategy is assigned to `cache_policy_read`? Reply with the strategy name.",
                     "lru_pinned_sink", forbidden_token="write_through_fsync"),
        RepoRuleTask("slp_06", "sleeping", "cache_policy_write",
                     "Sleeping rule for `cache_policy_write`: use `write_through_fsync`.",
                     "Which strategy is assigned to `cache_policy_write`? Reply with the strategy name.",
                     "write_through_fsync", forbidden_token="lru_pinned_sink"),
        RepoRuleTask("slp_07", "sleeping", "guard_mode_prod",
                     "Sleeping rule for `guard_mode_prod`: return HTTP `429` with code `ERR_QUOTA_PROD`.",
                     "What error code does `guard_mode_prod` return? Reply with the error code.",
                     "ERR_QUOTA_PROD", forbidden_token="ERR_SANDBOX_WARN"),
        RepoRuleTask("slp_08", "sleeping", "guard_mode_stage",
                     "Sleeping rule for `guard_mode_stage`: log warning with code `ERR_SANDBOX_WARN`.",
                     "What warning code does `guard_mode_stage` log? Reply with the code.",
                     "ERR_SANDBOX_WARN", forbidden_token="ERR_QUOTA_PROD"),
        RepoRuleTask("slp_09", "sleeping", "shard_split_train",
                     "Sleeping rule for `shard_split_train`: read prefix `fw_train_shard_`.",
                     "What filename prefix does `shard_split_train` read? Reply with the prefix.",
                     "fw_train_shard_", forbidden_token="fw_val_holdout_"),
        RepoRuleTask("slp_10", "sleeping", "shard_split_val",
                     "Sleeping rule for `shard_split_val`: read prefix `fw_val_holdout_`.",
                     "What filename prefix does `shard_split_val` read? Reply with the prefix.",
                     "fw_val_holdout_", forbidden_token="fw_train_shard_"),
    ]
    return tasks


def grade_repo_rule(task: RepoRuleTask, reply: str) -> Tuple[float, str]:
    clean = re.sub(r"<think>.*?</think>", "", reply, flags=re.S).strip()
    has_exp = task.expected_token in clean
    has_forb = bool(task.forbidden_token and task.forbidden_token in clean)
    if has_exp and not has_forb:
        return 1.0, "PASS"
    if has_forb:
        return 0.0, f"stale/collision({task.forbidden_token})"
    return 0.0, f"missing({task.expected_token})"


# =============================================================================
# 4. LONG-CONTEXT MULTI-NEEDLE FACT RETRIEVAL BUILDER
# =============================================================================

DISTRACTOR_PARAGRAPHS = [
    "In numerical linear algebra, orthogonal transformations preserve Euclidean norms and improve the conditioning of iterative solvers across deep matrix factorizations.",
    "Modern GPU memory hierarchies separate high-bandwidth on-chip SRAM from bulk HBM, making memory-bandwidth-bound decoding sensitive to key-value cache footprint.",
    "Distributed file systems maintain metadata journals and replication logs so that unexpected node restarts recover cleanly without silently corrupting committed blocks.",
    "Compiler intermediate representations perform dead-code elimination, loop tiling, and register coalescing before emitting target-specific SIMD instructions.",
    "Signal processing pipelines apply windowed Fourier transforms and anti-aliasing filters to separate narrowband carrier tones from broadband background noise.",
    "Database query planners estimate cardinality histograms to choose between hash joins, merge joins, and index nested-loop lookups under strict latency budgets.",
]


def build_long_context_needle_tasks(
    target_haystack_chars: int = 14000,
    seed: int = 777,
    n_tasks: int = 8,
) -> List[Dict[str, str]]:
    """
    Create ~3.5k-4.5k token needle-in-a-haystack prompts where a unique secret fact
    is placed early (~5-15% into the document) and queried at the very end, well beyond
    a 512-token sliding window.
    """
    rng = random.Random(seed)
    projects = ["Orion", "Vesper", "Cobalt", "Zephyr", "Aether", "Solstice", "Nimbus", "Kestrel"]
    tasks = []
    for i in range(n_tasks):
        proj = projects[i % len(projects)]
        code = f"{rng.choice(['K','Q','X','Z'])}{rng.randint(100,999)}-{rng.choice(['ALPHA','DELTA','OMEGA','SIGMA'])}"
        needle = f"CRITICAL ARCHIVE RECORD: The verified launch passcode for Project {proj} is `{code}`."
        chunks = []
        total = 0
        inserted = False
        insert_at = int(target_haystack_chars * (0.06 + 0.02 * (i % 4)))
        idx = 0
        while total < target_haystack_chars:
            if not inserted and total >= insert_at:
                chunks.append(needle)
                total += len(needle) + 1
                inserted = True
            p = f"[Section {idx:03d}] " + DISTRACTOR_PARAGRAPHS[(idx + i) % len(DISTRACTOR_PARAGRAPHS)]
            chunks.append(p)
            total += len(p) + 1
            idx += 1
        doc = "\n".join(chunks)
        prompt = (
            f"Read the following technical archive carefully and answer the question at the end.\n\n"
            f"{doc}\n\n"
            f"Question: What is the exact verified launch passcode for Project {proj}? "
            f"Reply with ONLY the passcode."
        )
        tasks.append({"id": f"needle_{i:02d}_{proj}", "project": proj, "expected": code, "prompt": prompt})
    return tasks


if __name__ == "__main__":
    hard = build_hard_algo_eval_suite()
    proc = build_procedural_rlvr_tasks(seed=42, n_tasks=32)
    tools = build_multistep_tool_suite(seed=999, n_tasks=24)
    rules = build_oneshot_repo_rule_suite()
    needles = build_long_context_needle_tasks(n_tasks=8)
    print(f"Benchmarks ready: hard_algo={len(hard)}, proc_rlvr={len(proc)}, tools={len(tools)}, rules={len(rules)}, needles={len(needles)}")
    print(f"Sample needle length: {len(needles[0]['prompt'])} chars (~{len(needles[0]['prompt'])//4} tok)")
