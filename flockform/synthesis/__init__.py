"""CPU-only synthesis: location-weighted average tags, the CLI, and the browser recipe.

Nothing here imports torch, the ingestion package or (at import time) the database. The pure
modules (selection, recipe, browser, weighted_graph, graph_core, graph_render, graph_inputs and
flockform.masks) also run inside Pyodide in the visitor's browser.
"""
