"""Terminal progress display for ``flockform-crawl map``.

Shows a live progress bar on a TTY and prints durable phase messages when output is redirected,
so long mapping runs leave a readable log.
"""

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeElapsedColumn


class MappingConsole:
    """Live TTY display; durable, flushed phase messages when output is redirected."""

    def __init__(self) -> None:
        self.console = Console()
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            TimeElapsedColumn(),
            console=self.console,
        )
        self.task = self.progress.add_task("Starting mapping", total=None)

    def __enter__(self):
        self.progress.start()
        return self

    def __exit__(self, *args):
        self.progress.stop()

    def notify(self, message: str) -> None:
        """Show ``message`` as the current phase and keep it in the scrollback."""
        self.progress.update(self.task, description=message)
        # Keep useful history in the terminal and in redirected logs.
        self.console.print(message, markup=False)

    def refresh(self, conn, area_id: str) -> None:
        """Update the bar and print task, image and queue counts read from the database."""
        rows = conn.execute(
            """SELECT status,count(*) AS n FROM crawler.tasks
            WHERE area_id=%s AND kind='map' GROUP BY status""",
            (area_id,),
        ).fetchall()
        counts = {r["status"]: r["n"] for r in rows}
        total = sum(counts.values())
        done = counts.get("done", 0)
        sources = conn.execute("SELECT count(*) AS n FROM crawler.sources WHERE area_id=%s", (area_id,)).fetchone()["n"]
        budget = conn.execute(
            """SELECT
            COALESCE(sum((payload->>'metadata_offset')::bigint) FILTER (WHERE kind='map'),0) AS checked,
            COALESCE(sum((payload->>'metadata_budget')::bigint) FILTER (WHERE kind='map'),0) AS metadata_cap,
            count(*) FILTER (WHERE kind='process') AS gpu_queued,
            COALESCE(sum((payload->>'gpu_budget')::bigint) FILTER (WHERE kind='map'),0) AS gpu_cap,
            count(*) FILTER (WHERE kind='map' AND payload->>'selection_version'='3') AS coverage_cells
            FROM crawler.tasks WHERE area_id=%s""",
            (area_id,),
        ).fetchone()
        self.progress.update(self.task, total=total, completed=done)
        label = "verified walking images" if budget.get("metadata_cap") else "unique images"
        self.notify(
            f"Cells {done:,}/{total:,} | {label} {sources:,} | "
            f"retry {counts.get('retry', 0):,} | failed {counts.get('dead', 0):,} | leased {counts.get('leased', 0):,}"
        )
        if budget.get("metadata_cap"):
            self.notify(
                f"Metadata checked {budget['checked']:,}/{budget['metadata_cap']:,} maximum | "
                f"GPU queued {budget['gpu_queued']:,}/{budget['gpu_cap']:,} maximum | budgeted selection, not exhaustive coverage"
            )
        elif budget.get("coverage_cells"):
            self.notify(
                f"Metadata checked {budget['checked']:,} | new inference queued {budget['gpu_queued']:,}"
                " | NO photo budgets | single sampling pass; camera coverage, not wall visibility"
            )
