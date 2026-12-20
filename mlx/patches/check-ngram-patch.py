"""Checks for omlx-0.8.7-ngram.diff against an installed oMLX.

Usage: ~/.local/share/local-ai/mlx-venv/bin/python -I mlx/patches/check-ngram-patch.py

Covers the copy policy (defaults are the upstream rule, values are clamped, unknown keys are
refused, a copy resumes right after an edit only near where a verbatim copy stopped) and that the
settings fields and the expert-order switch exist. Whether outputs stay identical is checked on
a running server: see RESULTS.md (2026-12-20, n-gram section).
"""

from omlx.model_settings import ModelSettings
from omlx.patches import qwen35_moe_routed_decode as routed
from omlx.patches.mlx_lm_mtp import context_copy as cc

assert cc.configure(None) == cc.CopyPolicy()
assert cc.CopyPolicy() == cc.CopyPolicy(
    max_copy=15, narrow_copy=7, enter_match=12, wide_match=None, resume_match=0
)
assert cc.configure({"max_copy": 99, "narrow_copy": 99}).max_copy == cc.MAX_COPY
assert cc.configure({"resume_match": 1}).resume_match == 3
try:
    cc.configure({"bogus": 1})
    raise SystemExit("an unknown key was accepted")
except ValueError:
    pass

source = list(range(100, 140))
history = [1, 2, 3] + source + [7, 7]


def edited(policy, kind="wide"):
    """Copy the start of source, miss after three tokens, write two other tokens, rejoin."""
    cc.configure(policy)
    copy = cc.ContextCopy(wide_window=True)
    copy.extend(history, [])
    copy.extend(copy._ids, source[:14])
    assert copy.propose(15) == source[14:21]
    copy._pending_kind = kind
    copy.observe(3, 7)
    copy.extend(copy._ids, source[14:17] + [999, 998] + source[19:23])
    return copy


assert edited(None).propose(15) == []
assert edited({"resume_match": 4}).propose(15) == source[23:30]
assert edited({"resume_match": 4, "resume_window": 1}).propose(15) == []
assert edited({"resume_match": 4}, kind="narrow").propose(15) == []

cc.configure({"wide_match": 12, "max_copy": 11})
copy = cc.ContextCopy(wide_window=True)
copy.extend(history, [])
copy.extend(copy._ids, source[:14])
assert copy.propose(15) == source[14:21]
copy.observe(7, 7)
copy.extend(copy._ids, source[14:22])
assert copy.propose(15) == source[22:33]
cc.configure(None)

settings = ModelSettings.from_dict({"context_copy": {"max_copy": 11}, "verify_expert_order_rows": 8})
assert settings.context_copy == {"max_copy": 11} and settings.verify_expert_order_rows == 8
assert routed.set_window_expert_order(8) == 8
assert routed.set_window_expert_order(1) == 2
assert routed.set_window_expert_order(None) == 0
print("ngram patch checks passed")
