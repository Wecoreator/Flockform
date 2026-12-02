"""Area mapping and Mapillary discovery: turns an area config into a queue of images to process.

``mapping`` registers an area and plans routes, ``mapillary`` talks to the Mapillary API,
``coverage_tiles``, ``coverage_selection`` and ``view_selection`` decide which images to keep,
``additive`` reuses results from earlier mapping revisions, and ``mapping_console`` shows progress.
"""
