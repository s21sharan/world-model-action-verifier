"""World Model Action Verifier.

A robot policy proposes candidate action chunks, a learned world model imagines
the outcome of each, and a VLM scores the imagined outcomes against the current
subgoal so only the best-looking chunk is executed.
"""

__version__ = "0.1.0"
