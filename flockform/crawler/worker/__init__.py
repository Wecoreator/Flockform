"""GPU worker side of the crawler.

Modules, in the order a task meets them:

- ``supervisor``: launches and watches one or more worker processes per GPU.
- ``runner``: a single worker process (lease, fetch, GPU pipeline, commit).
- ``stages``: the pump that overlaps CPU/I/O lanes around one GPU owner thread.
- ``adaptive``: optional controller that tunes admission and lane limits.
- ``quality``, ``dedup``: input quality gate and duplicate-crop review.
- ``precision``, ``io_optimizations``, ``timings``: opt-in tuning and diagnostics.
"""
