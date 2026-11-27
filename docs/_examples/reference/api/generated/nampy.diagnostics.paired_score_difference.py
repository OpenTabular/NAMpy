"""Runnable reference example: api/generated/nampy.diagnostics.paired_score_difference."""

from nampy.diagnostics import paired_score_difference

result = paired_score_difference([1.0, 1.4, 0.9], [1.1, 1.7, 1.0])
print(result.mean, result.lower, result.upper)
