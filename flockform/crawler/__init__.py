"""Crawler: turns a geographic area into processed Flockform photos using disposable GPU workers.

PostgreSQL is the only durable application state; every worker can be killed
and restarted at any time. The pipeline is:

    map     discovery finds Mapillary images covering the area and stores their metadata
    queue   route planning turns the chosen images into ``process`` tasks (crawler.tasks)
    lease   workers claim tasks with an expiring lease and renew it by heartbeat
    GPU     a worker downloads each image and runs the Flockform ingestion pipeline on it
    commit  results are written only if the lease is still held, so a stale worker cannot overwrite a newer one

Subpackages and modules:

    discovery    area mapping and Mapillary access: tile/bbox discovery, view selection, route planning
    worker       the GPU worker loop, GPU supervisor, adaptive concurrency and extraction stages
    monitoring   progress snapshots, the authenticated HTTP dashboard/API and the read-only terminal monitor
    config       validated area/mapping/processing/worker configuration (pydantic)
    db           connections, schema bootstrap and the task lease protocol (claim, heartbeat, finish, fail)
    schema       the ``crawler`` schema DDL
    readonly_db  server-enforced read-only connections for monitors
    provenance   informational record of which code version produced an area
    cli          the ``flockform-crawl`` command
"""
