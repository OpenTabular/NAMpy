"""Runnable reference example: api/generated/nampy.diagnostics.PairedScoreDifference."""

from nampy.diagnostics import paired_score_difference

result = paired_score_difference([1.0, 1.4, 0.9], [1.1, 1.7, 1.0])
print(result.standard_error)
