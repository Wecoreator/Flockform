"""Interactive terminal run monitor (read-only).

    flockform-crawl monitor [--area NAME_OR_ID | --latest] [--interval 15] [--detail-every 4]

Starts with a run picker (most recently active run first); press s to switch runs.

Tabs: Overview, Coverage, Quality, Workers, Errors & events. Reads PostgreSQL
through a server-enforced read-only connection; never starts/stops workers,
never changes tasks and never downloads crops or images.

Needs the optional ``monitor`` extra (Textual) and ``DATABASE_URL`` in the environment or a ``.env`` file.
All queries and derived numbers live in ``monitor_data.py``; this module only draws them.
"""

import argparse
import os
import threading
from pathlib import Path

from rich.console import Group
from rich.table import Table
from rich.text import Text

from . import monitor_data as md

try:
    from textual import work
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.containers import Grid, Horizontal, Vertical, VerticalScroll
    from textual.screen import ModalScreen
    from textual.widgets import DataTable, Footer, Sparkline, Static, TabbedContent, TabPane
except ImportError:  # pragma: no cover - exercised only without the extra installed
    App = None  # main() then explains how to install Textual

INTERVALS = (5, 10, 15, 30, 60, 120, 300, 600)
LEVEL_STYLE = {
    "error": "bold white on dark_red",
    "warning": "bold black on dark_orange",
    "info": "white on grey23",
    "ok": "bold black on green4",
}
STATE_STYLE = {
    "done": "green",
    "previously-processed": "green",
    "rejected": "red",
    "dead": "bold red",
    "retry": "dark_orange",
    "leased": "deep_sky_blue1",
    "ready": "yellow",
    "pending": "yellow",
    "prior-result-incompatible": "dark_orange",
    "same-sequence-nearby-view": "steel_blue",
    "live": "bold green",
    "stale": "dark_orange",
    "stopped": "grey50",
}


class DatabaseSource:
    """Keeps one read-only connection and reconnects after failures."""

    def __init__(self, dsn: str):
        self.dsn = dsn
        self.conn = None

    def _connection(self):
        if self.conn is None or self.conn.closed or self.conn.broken:
            from ..readonly_db import connect_readonly

            self.conn = connect_readonly(self.dsn, application_name="flockform-run-monitor")
        return self.conn

    def _run(self, function, *args):
        """Call ``function(connection, *args)``; drop the connection on any error so the next call reconnects."""
        try:
            conn = self._connection()
            return function(conn, *args)
        except Exception:
            self.close()
            raise

    def areas(self):
        """All runs, most recently active first."""

        def read(conn):
            with conn.transaction():
                return md.list_areas(conn)

        return self._run(read)

    def fetch(self, area_id, detail):
        """One consistent snapshot of an area (see ``monitor_data.collect``)."""
        return self._run(md.collect, area_id, detail)

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
        self.conn = None


def styled(state) -> Text:
    """A state name coloured according to STATE_STYLE."""
    return Text(str(state), style=STATE_STYLE.get(str(state), ""))


def number(value) -> str:
    """Integers with thousands separators; None as an empty cell."""
    return f"{value:,}" if isinstance(value, int) else ("" if value is None else str(value))


def kv_table(rows, title: str | None = None):
    """Two-column label/value grid, optionally under a bold title."""
    table = Table.grid(padding=(0, 2))
    table.add_column(style="grey62", no_wrap=True)
    table.add_column()
    for key, value in rows:
        table.add_row(key, value if isinstance(value, Text) else Text(str(value)))
    return table if title is None else Group(Text(title, style="bold"), table)


def kpi(label: str, value, sub: str = "", style: str = "") -> Group:
    """Three-line tile: dim label, bold value, dim sub-text."""
    return Group(Text(label, style="grey62"), Text(str(value), style="bold " + style), Text(sub, style="grey50"))


def bar(fraction: float, width: int = 40) -> Text:
    """Text progress bar with a trailing percentage; ``fraction`` is clamped to 0..1."""
    fraction = min(1.0, max(0.0, fraction))
    filled = round(fraction * width)
    return Text.assemble(("█" * filled, "green"), ("░" * (width - filled), "grey35"), f" {fraction * 100:5.1f}%")


def gpu_memory(metrics) -> str:
    """'used/total' GPU memory from a worker's metrics, or an empty string without telemetry."""
    free, total = metrics.get("gpu_free_bytes"), metrics.get("gpu_total_bytes")
    if not total:
        return ""
    return f"{md.format_bytes(total - free)}/{md.format_bytes(total)}"


GPU_IDLE_CAUSES = ("starved_upstream", "blocked_on_persist", "no_work")


def gpu_busy(metrics) -> str:
    """Share of time the GPU thread ran GPU steps, or an em dash for workers that do not report it."""
    value = metrics.get("gpu_busy_fraction")
    return "—" if value is None else f"{value * 100:.0f}%"


def gpu_idle(metrics) -> str:
    """Cumulative GPU idle seconds by cause ('upstream / persist / no work'); em dashes when missing."""
    idle = metrics.get("gpu_idle_seconds")
    if not isinstance(idle, dict):
        return "—"
    return " / ".join(md.format_duration(idle[c]) if idle.get(c) is not None else "—" for c in GPU_IDLE_CAUSES)


def render_worker_detail(worker):
    """Everything a worker reports in its heartbeat metrics, for the detail pane of the Workers tab."""
    if worker is None:
        return Text("Select a worker above to see its metrics.", style="grey50")
    m = worker.get("metrics") or {}
    head = Text.assemble(
        (f"{worker['hostname']} ", "bold"),
        (f"[{worker['device']}] ", "cyan"),
        styled(md.worker_state(worker)),
        f"  heartbeat {md.format_duration(worker['age'])} ago  id {worker['id'][:8]}",
    )

    def reported(*keys):
        return any(m.get(k) is not None for k in keys)

    general = [
        ("Completed", number(m.get("completed"))),
        (
            "Speed (avg since start)",
            f"{m['images_per_second']:.2f} photos/s" if m.get("images_per_second") is not None else "n/a",
        ),
        (
            "Pipeline slots",
            f"{m.get('pending', '?')}/{m.get('pipeline_capacity', '?')}"
            + (f" (max {m['pipeline_max_capacity']})" if m.get("pipeline_max_capacity") else ""),
        ),
        ("GPU ready / prefetched", f"{m.get('gpu_ready', '?')} / {m.get('prefetched', '?')}"),
        ("CPU/I-O pending", number(m.get("cpu_io_pending"))),
        (
            "Limits cpu / io / persist",
            f"{m.get('cpu_limit', '?')} / {m.get('io_limit', '?')} / {m.get('persistence_limit', '?')}",
        ),
        (
            "Scheduler",
            Text(
                str(m.get("adaptive_reason", "fixed scheduling"))
                + ("  ADMISSIONS PAUSED" if m.get("admission_paused") else ""),
                style="dark_orange" if m.get("admission_paused") else "",
            ),
        ),
        (
            "GPU",
            "telemetry unavailable"
            if m.get("gpu_telemetry_unavailable")
            else f"{m.get('gpu_utilization', 'n/a')}% util | mem {gpu_memory(m) or 'n/a'} | model peak {md.format_bytes(m.get('model_peak_bytes'))}",
        ),
        ("GPU busy", gpu_busy(m)),
        ("GPU idle (upstream / persist / no work)", gpu_idle(m)),
        ("Precision", str(m.get("precision", "n/a"))),
    ]
    # Rows that only make sense when the worker reports the underlying metric.
    required_metrics = {
        "Pipeline slots": ("pending",),
        "GPU ready / prefetched": ("gpu_ready", "prefetched"),
        "CPU/I-O pending": ("cpu_io_pending",),
        "Limits cpu / io / persist": ("cpu_limit", "io_limit", "persistence_limit"),
        "GPU": ("gpu_utilization", "gpu_telemetry_unavailable"),
        "Precision": ("precision",),
    }
    general = [(k, v) for k, v in general if k not in required_metrics or reported(*required_metrics[k])]
    if m.get("io_optimizations"):
        o = m["io_optimizations"]
        general.append(
            ("I/O mode", f"atomic limiter={o.get('rate_limit')} | write pipelines={o.get('pipeline_writes')}")
        )
    parts = [head, Text(), kv_table(general)]
    queues = m.get("stage_queues") or {}
    seconds = m.get("stage_seconds") or {}
    if queues or seconds:
        table = Table(title="Stages", title_justify="left", expand=False, box=None, padding=(0, 2))
        table.add_column("Stage")
        table.add_column("Queued", justify="right")
        table.add_column("Total busy", justify="right")
        for stage in sorted(set(queues) | set(seconds)):
            table.add_row(
                stage, number(queues.get(stage, "")), md.format_duration(seconds[stage]) if stage in seconds else ""
            )
        parts += [Text(), table]
    resources = m.get("resource_sample") or {}
    if resources:
        parts += [
            Text(),
            kv_table(
                [(k, f"{v:.1f}" if isinstance(v, float) else str(v)) for k, v in sorted(resources.items())],
                "Resource sample",
            ),
        ]
    timings = m.get("timings")
    if timings and timings.get("rows"):
        table = Table(
            title=f"Timings: through task {timings.get('completed', 0):,} | "
            f"{timings.get('window_completed', 0):,} tasks / {timings.get('window_seconds', 0):.0f}s window",
            title_justify="left",
            box=None,
            padding=(0, 2),
        )
        table.add_column("Operation")
        table.add_column("avg ms", justify="right")
        table.add_column("p95 ms", justify="right")
        rows = sorted(timings["rows"].items(), key=lambda kv: -(kv[1].get("avg_ms") or 0))
        for label, row in rows[:25]:
            table.add_row(label, f"{row.get('avg_ms', 0):.1f}", f"{row.get('p95_ms', 0):.1f}")
        parts += [Text(), table, Text("Rows overlap; GPU timings are host wall time.", style="grey50")]
    return Group(*parts)


def run_rows(areas, current=None):
    """Cells for the run picker, one row per area, in list (most recent first) order."""
    rows = []
    for area in areas:
        photos, finished = area.get("photos") or 0, area.get("finished") or 0
        activity = area.get("last_activity") or area.get("created_at")
        rows.append(
            (
                Text("▶" if area["id"] == current else ""),
                Text(area["name"], style="bold"),
                Text(area["id"][:10], style="grey62"),
                styled(md.run_state(area)),
                f"{finished:,}/{photos:,}" if photos else "-",
                number(area.get("remaining") or 0),
                md.local_datetime(activity),
                md.local_datetime(area.get("created_at")),
            )
        )
    return rows


if App is not None:

    class RunPicker(ModalScreen):
        """Pick the run (area) to monitor. Enter selects, Escape keeps the current one."""

        CSS = """
        RunPicker { align: center middle; }
        #picker { width: 90%; max-width: 140; height: auto; max-height: 80%;
                  border: round $accent; background: $surface; padding: 0 1; }
        #picker-title { height: auto; margin: 0 0 1 0; }
        #runs { height: auto; max-height: 30; margin: 0; }
        """
        BINDINGS = [Binding("escape", "cancel", "Cancel"), Binding("q", "cancel", "Cancel", show=False)]

        def __init__(self, areas, current=None):
            super().__init__()
            self.areas, self.current = areas, current

        def compose(self) -> ComposeResult:
            with Vertical(id="picker"):
                yield Static(
                    Text.assemble(
                        ("Select a run", "bold"),
                        "  (most recent activity first; Enter = open, Esc = "
                        + ("cancel)" if self.current else "open most recent)"),
                        style="",
                    ),
                    id="picker-title",
                )
                # Filled before mounting and kept as a reference: no DOM query needed.
                self.table = DataTable(id="runs", cursor_type="row", zebra_stripes=True)
                self.table.add_columns(
                    "", "Run", "ID", "State", "Photos finished", "Remaining", "Last activity", "Created"
                )
                for area, cells in zip(self.areas, run_rows(self.areas, self.current)):
                    self.table.add_row(*cells, key=area["id"])
                yield self.table

        def on_mount(self):
            ids = [a["id"] for a in self.areas]
            self.table.move_cursor(row=ids.index(self.current) if self.current in ids else 0)
            self.table.focus()

        def on_data_table_row_selected(self, event):
            event.stop()
            self.dismiss(event.row_key.value)

        def action_cancel(self):
            self.dismiss(None)

    class MonitorApp(App):
        """The monitor application: polls the database in a thread and re-renders the tabs."""

        TITLE = "flockform-crawl monitor"
        CSS = """
        Screen { background: $surface; }
        #header { height: 1; background: $primary-background; color: $text; padding: 0 1; }
        #alerts { height: auto; max-height: 6; }
        .pane { padding: 0 1; }
        #kpis { grid-size: 4; grid-gutter: 0 1; height: auto; margin: 1 0 0 0; }
        .kpi { border: round $primary-darken-2; height: 5; padding: 0 1; }
        #progress { height: auto; margin: 1 0 0 0; }
        .spark-label { height: 1; color: $text-muted; margin: 1 0 0 0; }
        Sparkline { height: 3; margin: 0 0 0 0; }
        #spark-done > .sparkline--max-color { color: $success; }
        #spark-masks > .sparkline--max-color { color: $accent; }
        .section { height: auto; margin: 1 0 0 0; }
        .row { height: auto; }
        .row > * { width: 1fr; }
        DataTable { height: auto; max-height: 20; margin: 1 0 0 0; }
        #workers { max-height: 12; }
        #events { max-height: 30; }
        #worker-detail { height: auto; margin: 1 0 0 0; }
        .muted { color: $text-muted; height: auto; margin: 1 0 0 0; }
        """
        BINDINGS = [
            Binding("q", "quit", "Quit"),
            Binding("r", "refresh", "Refresh now"),
            Binding("p", "toggle_pause", "Pause"),
            Binding("minus", "interval(-1)", "Interval -"),
            Binding("plus,equals_sign", "interval(1)", "Interval +"),
            Binding("s", "select_run", "Select run"),
            Binding("a", "next_area", "Next area"),
            Binding("1", "show_tab('overview')", "Overview", show=False),
            Binding("2", "show_tab('coverage')", "Coverage", show=False),
            Binding("3", "show_tab('quality')", "Quality", show=False),
            Binding("4", "show_tab('workers')", "Workers", show=False),
            Binding("5", "show_tab('errors')", "Errors", show=False),
        ]

        def __init__(self, source, area=None, interval=15, detail_every=4, pick=None):
            super().__init__()
            self.source, self.wanted_area = source, area
            # Without an explicit area, start with the run picker.
            self.picking = (area is None) if pick is None else pick
            self.interval, self.detail_every = interval, max(1, detail_every)
            self.area_id, self.areas = None, []
            self.report, self.detail, self.detail_at = None, None, None
            self.updated_at, self.error, self.paused = None, None, False
            self.fetch_lock, self.cycle, self.timer = threading.Lock(), 0, None
            self.selected_worker = None

        # ---------------------------------------------------------- layout
        def compose(self) -> ComposeResult:
            yield Static("Connecting (read-only)...", id="header")
            yield Static(id="alerts")
            with TabbedContent(initial="overview"):
                with TabPane("1 Overview", id="overview"):
                    with VerticalScroll(classes="pane"):
                        with Grid(id="kpis"):
                            for name in ("done", "remaining", "rate", "eta", "masks", "workers", "failed", "mapping"):
                                yield Static(id=f"kpi-{name}", classes="kpi")
                        yield Static(id="progress")
                        yield Static(
                            "Completions per minute (last 60 min)", id="spark-done-label", classes="spark-label"
                        )
                        yield Sparkline([0], id="spark-done")
                        yield Static(
                            "Accepted masks per minute (last 60 min)", id="spark-masks-label", classes="spark-label"
                        )
                        yield Sparkline([0], id="spark-masks")
                        yield DataTable(id="states", cursor_type="none", zebra_stripes=True)
                with TabPane("2 Coverage", id="coverage"):
                    with VerticalScroll(classes="pane"):
                        with Horizontal(classes="row section"):
                            yield Static(id="coverage-sources")
                            yield Static(id="coverage-selection")
                        yield DataTable(id="coverage-states", cursor_type="none", zebra_stripes=True)
                        yield DataTable(id="regions", cursor_type="row", zebra_stripes=True)
                        yield Static(id="coverage-note", classes="muted")
                with TabPane("3 Quality", id="quality"):
                    with VerticalScroll(classes="pane"):
                        with Horizontal(classes="row section"):
                            yield Static(id="quality-yield")
                            yield Static(id="quality-image")
                        with Horizontal(classes="row"):
                            yield DataTable(id="rejections", cursor_type="none", zebra_stripes=True)
                            yield DataTable(id="additive", cursor_type="none", zebra_stripes=True)
                        yield DataTable(id="duplicates", cursor_type="none", zebra_stripes=True)
                        yield Static(id="quality-note", classes="muted")
                with TabPane("4 Workers", id="workers-tab"):
                    with VerticalScroll(classes="pane"):
                        yield DataTable(id="workers", cursor_type="row", zebra_stripes=True)
                        yield Static(id="worker-detail")
                with TabPane("5 Errors & events", id="errors"):
                    with VerticalScroll(classes="pane"):
                        yield Static("Grouped task errors (latest error text per task)", classes="muted")
                        yield DataTable(id="error-table", cursor_type="row", zebra_stripes=True)
                        yield Static("Recent events (newest first)", classes="muted")
                        yield DataTable(id="events", cursor_type="row", zebra_stripes=True)
            yield Footer()

        def on_mount(self):
            columns = {
                "states": ("Stage", "Status", "Tasks", "Share"),
                "coverage-states": ("Camera-sample state", "Samples", "Share"),
                "regions": ("Region", "Cells", "Photos", "Done", "Rejected", "Remaining", "Leased", "Dead", "Progress"),
                "rejections": ("Rejection reason", "Photos"),
                "additive": ("Reuse outcome", "Status", "Photos"),
                "duplicates": ("Duplicate decision", "Pairs"),
                "workers": (
                    "State",
                    "Host",
                    "Device",
                    "Heartbeat",
                    "Done",
                    "Photos/s",
                    "GPU %",
                    "GPU mem",
                    "GPU busy",
                    "GPU idle (up / persist / none)",
                    "Slots",
                    "GPU-ready",
                    "CPU/IO",
                    "Saving",
                    "Scheduler",
                ),
                "error-table": ("Kind", "Status", "Tasks", "Attempts", "Last seen", "Error"),
                "events": ("Time", "Event", "Task", "Crops", "Masks", "Note"),
            }
            for table_id, names in columns.items():
                self.query_one(f"#{table_id}", DataTable).add_columns(*names)
            self.timer = self.set_interval(self.interval, self.tick)
            if self.picking:
                self.show_message("Loading runs (read-only)...")
                self.load_runs()
            else:
                self.load(detail=True)

        # ------------------------------------------------------ run picker
        @work(thread=True, group="runs", exclusive=True)
        def load_runs(self):
            # Wait for an in-flight refresh; the connection is not shared concurrently.
            if not self.fetch_lock.acquire(timeout=30):
                self.call_from_thread(self.picker_failed, "TimeoutError")
                return
            try:
                areas = self.source.areas()
            except Exception as exc:
                self.call_from_thread(self.picker_failed, type(exc).__name__)
                return
            finally:
                self.fetch_lock.release()
            self.call_from_thread(self.open_picker, areas)

        def open_picker(self, areas):
            self.areas = areas
            if not areas:
                self.picking = False
                self.show_message("No areas in the database yet. Run flockform-crawl map first.")
                return
            self.picking = True
            self.push_screen(RunPicker(areas, self.area_id), self.run_chosen)

        def picker_failed(self, kind):
            self.picking = False
            if self.area_id is None:
                # Startup: fall back to the most recent run; load() reports its own errors.
                self.load(detail=True)
            else:
                self.error = f"{kind} at {md.now_local():%H:%M:%S} (run list)"
                self.render_header()

        def run_chosen(self, area_id):
            self.picking = False
            if area_id is None:
                if self.area_id is not None:
                    return  # cancelled: keep monitoring the current run
                area_id = self.areas[0]["id"]  # startup Esc: the most recent run
            if area_id != self.area_id:
                self.area_id, self.report, self.detail = area_id, None, None
                self.selected_worker, self.cycle = None, 0
                self.show_message("Loading run (read-only)...")
            self.load(detail=True)

        def action_select_run(self):
            if not self.picking:
                self.picking = True
                self.load_runs()

        # --------------------------------------------------------- refresh
        def tick(self):
            if not self.paused and not (self.picking and self.area_id is None):
                self.cycle += 1
                self.load(detail=self.cycle % self.detail_every == 0)

        @work(thread=True, group="db")
        def load(self, detail=False, next_area=False):
            # One fetch at a time: the read-only connection is not shared concurrently.
            if not self.fetch_lock.acquire(blocking=False):
                return
            try:
                if self.area_id is None or next_area:
                    self.areas = self.source.areas()
                    if not self.areas:
                        self.call_from_thread(
                            self.show_message, "No areas in the database yet. Run flockform-crawl map first."
                        )
                        return
                    if next_area and self.area_id:
                        ids = [a["id"] for a in self.areas]
                        position = ids.index(self.area_id) if self.area_id in ids else -1
                        self.area_id = ids[(position + 1) % len(ids)]
                        self.detail = None
                    else:
                        self.area_id = md.resolve_area(self.areas, self.wanted_area)
                report = self.source.fetch(self.area_id, detail or self.detail is None)
            except Exception as exc:
                # Exception text can contain credentials or hostnames; show only the type.
                self.call_from_thread(self.show_failure, type(exc).__name__)
            else:
                self.call_from_thread(self.apply, report)
            finally:
                self.fetch_lock.release()

        def show_message(self, message):
            self.query_one("#header", Static).update(Text(message, style="bold"))

        def show_failure(self, kind):
            self.error = f"{kind} at {md.now_local():%H:%M:%S}"
            self.render_header()

        def apply(self, report):
            if report is None:
                self.show_message("Area not found. Press s to select a run or pass --area.")
                return
            if report["area"]["id"] != self.area_id:
                return  # a refresh of the previous run finished after switching runs
            self.report, self.error = report, None
            self.updated_at = md.now_local()
            if report.get("detail") is not None:
                self.detail, self.detail_at = report["detail"], self.updated_at
            prog, rate = md.progress(report["tasks"]), md.rates(report["timeline"])
            self.render_header(prog)
            self.render_alerts(report, prog, rate)
            self.render_overview(report, prog, rate)
            self.render_workers(report)
            self.render_events(report)
            if self.detail is not None:
                self.render_coverage(self.detail, prog)
                self.render_quality(self.detail)
                self.render_errors(self.detail)

        # ---------------------------------------------------------- render
        def render_header(self, prog=None):
            if self.report is None:
                if self.error:
                    self.show_message(f"Could not connect ({self.error}); retrying. Check network/database access.")
                return
            area = self.report["area"]
            prog = prog or md.progress(self.report["tasks"])
            state = md.scan_state(self.report, prog)
            text = Text.assemble(
                (f" {area['name']} ", "bold"), (f"{area['id'][:10]}  ", "grey62"), styled(state), "  |  "
            )
            if self.error:
                text.append(
                    f"REFRESH FAILED ({self.error}) - showing data from {self.updated_at:%H:%M:%S}", style="bold red"
                )
            else:
                text.append(f"updated {self.updated_at:%H:%M:%S} ({self.report['query_seconds']:.1f}s)")
            text.append(f"  |  every {self.interval}s  ")
            text.append("PAUSED" if self.paused else "LIVE", style="bold yellow" if self.paused else "bold green")
            if len(self.areas) > 1:
                text.append(f"  |  area {self.position()}/{len(self.areas)}", style="grey62")
            self.query_one("#header", Static).update(text)

        def position(self):
            ids = [a["id"] for a in self.areas]
            return ids.index(self.area_id) + 1 if self.area_id in ids else 0

        def render_alerts(self, report, prog, rate):
            lines = [
                Text(f" {level.upper():<7} {message} ", style=LEVEL_STYLE[level])
                for level, message in md.alerts(report, prog, rate)
            ]
            self.query_one("#alerts", Static).update(Group(*lines) if lines else "")

        def render_overview(self, report, prog, rate):
            eta = rate.eta_seconds(prog.remaining)
            live = [w for w in md.processing_workers(report["workers"]) if w["alive"]]
            worker_rate = sum((w["metrics"].get("images_per_second") or 0) for w in live)
            masks = (self.detail or {}).get("results", {}).get("masks") if self.detail else None
            tiles = {
                "done": kpi(
                    "Photos finished", f"{prog.finished:,}", f"{prog.done:,} done | {prog.rejected:,} rejected", "green"
                ),
                "remaining": kpi(
                    "Remaining",
                    f"{prog.remaining:,}",
                    f"{prog.leased:,} leased | {prog.retry:,} retry | {prog.delayed:,} delayed",
                ),
                "rate": kpi(
                    "Rate (15 min)",
                    f"{rate.last_15:.1f}/min",
                    f"5m {rate.last_5:.1f} | 60m {rate.last_60:.1f} | workers {worker_rate * 60:.1f}",
                ),
                "eta": kpi(
                    "ETA at 15-min rate",
                    md.format_duration(eta) if eta is not None else "n/a",
                    "queue drained" if eta == 0 else "tasks/min incl. reuse-only",
                ),
                "masks": kpi(
                    "Accepted masks",
                    f"{masks:,}" if masks is not None else "...",
                    f"last 60 min: {sum(rate.masks_per_minute):,}",
                    "magenta",
                ),
                "workers": kpi(
                    "Live workers",
                    f"{len(live)}",
                    f"{len(md.processing_workers(report['workers']))} seen recently",
                    "green" if live else "red",
                ),
                "failed": kpi(
                    "Failed (dead)",
                    f"{prog.dead:,}",
                    f"{prog.expired_leases:,} expired leases",
                    "red" if prog.dead else "",
                ),
                "mapping": kpi(
                    "Mapping cells", f"{prog.map_done:,}/{prog.map_total:,}", f"area status: {report['area']['status']}"
                ),
            }
            for name, renderable in tiles.items():
                self.query_one(f"#kpi-{name}", Static).update(renderable)
            label = Text.assemble(
                ("Photo queue ", "bold"),
                f"{prog.fraction * 100:.1f}% finished  ",
                (f"{prog.finished + prog.dead:,}/{prog.total:,}", "grey62"),
            )
            self.query_one("#progress", Static).update(Group(label, bar(prog.fraction, 80)))
            self.query_one("#spark-done", Sparkline).data = rate.per_minute
            self.query_one("#spark-masks", Sparkline).data = rate.masks_per_minute
            self.query_one("#spark-done-label", Static).update(
                f"Completions per minute, last 60 min (peak {max(rate.per_minute)}, now right)"
            )
            self.query_one("#spark-masks-label", Static).update(
                f"Accepted masks per minute, last 60 min (peak {max(rate.masks_per_minute)})"
            )
            table = self.query_one("#states", DataTable)
            table.clear()
            totals = {"map": prog.map_total, "process": prog.total}
            for row in sorted(report["tasks"], key=lambda r: (r["kind"], r["status"])):
                total = totals.get(row["kind"]) or 0
                table.add_row(
                    row["kind"],
                    styled(row["status"]),
                    f"{row['count']:,}",
                    f"{100 * row['count'] / total:.1f}%" if total else "",
                )

        def render_coverage(self, detail, prog):
            s, sel = detail["sources"], detail["selection"]
            self.query_one("#coverage-sources", Static).update(
                kv_table(
                    [
                        ("Source images found", f"{s['total']:,}"),
                        ("Walking (on foot)", md.fraction(s["walking"], s["total"])),
                        ("Walking unknown", f"{s['walking_unknown']:,}"),
                        ("Sequences", f"{s['sequences']:,}"),
                        ("Captured", f"{s['oldest']:%Y-%m-%d} .. {s['newest']:%Y-%m-%d}" if s["oldest"] else "n/a"),
                    ],
                    "Sources",
                )
            )
            self.query_one("#coverage-selection", Static).update(
                kv_table(
                    [
                        ("Metadata candidates", f"{sel['metadata_candidates']:,}"),
                        ("Metadata rejected", f"{sel['metadata_rejected']:,}"),
                        ("Walking in area", f"{sel['walking_records']:,}"),
                        ("Qualified views", f"{sel['qualified_records']:,}"),
                        ("Selected for processing", f"{prog.total:,}"),
                    ],
                    "Selection funnel",
                )
            )
            table = self.query_one("#coverage-states", DataTable)
            table.clear()
            total = sum(r["count"] for r in detail["coverage"])
            for row in detail["coverage"]:
                table.add_row(
                    styled(row["state"]), f"{row['count']:,}", f"{100 * row['count'] / total:.1f}%" if total else ""
                )
            regions = self.query_one("#regions", DataTable)
            regions.clear()
            for r in detail["regions"]:
                finished = r["done"] + r["rejected"] + r["dead"]
                fraction = finished / r["photos"] if r["photos"] else (1.0 if r["cells"] == r["cells_done"] else 0.0)
                regions.add_row(
                    r["region"],
                    f"{r['cells_done']:,}/{r['cells']:,}",
                    f"{r['photos']:,}",
                    f"{r['done']:,}",
                    f"{r['rejected']:,}",
                    f"{r['remaining']:,}",
                    f"{r['leased']:,}",
                    Text(f"{r['dead']:,}", style="red" if r["dead"] else ""),
                    bar(fraction, width=20),
                    key=r["region"],
                )
            self.query_one("#coverage-note", Static).update(
                f"Updated {self.detail_at:%H:%M:%S} (every {self.detail_every} refreshes, or press r). "
                "Camera-sample coverage, not proof every wall/tag is visible."
            )

        def render_quality(self, detail):
            res, ev = detail["results"], detail["evaluated"]
            self.query_one("#quality-yield", Static).update(
                kv_table(
                    [
                        ("Photos evaluated", f"{ev['evaluated']:,}"),
                        ("Photos with detections", md.fraction(res["detected_photos"], ev["evaluated"])),
                        ("Photos with masks", md.fraction(res["masked_photos"], ev["evaluated"])),
                        ("Detection crops", f"{res['crops']:,}"),
                        ("Accepted masks", Text(f"{res['masks']:,}", style="bold magenta")),
                        ("Crop-to-mask yield", md.fraction(res["masks"], res["crops"])),
                        (
                            "Masks per evaluated photo",
                            f"{res['masks'] / ev['evaluated']:.2f}" if ev["evaluated"] else "n/a",
                        ),
                    ],
                    "Detection & mask yield",
                )
            )

            def fmt(value, pattern="{:.1f}"):
                return pattern.format(value) if value is not None else "n/a"

            self.query_one("#quality-image", Static).update(
                kv_table(
                    [
                        ("Sharpness avg (512px)", fmt(ev["sharpness_avg"])),
                        ("Sharpness p10", fmt(ev["sharpness_p10"])),
                        ("Dark pixels avg", fmt(ev["dark_avg"] and ev["dark_avg"] * 100, "{:.1f}%")),
                        ("Bright pixels avg", fmt(ev["light_avg"] and ev["light_avg"] * 100, "{:.1f}%")),
                        ("Extraction cache hits", md.fraction(ev["cache_hits"], ev["evaluated"])),
                        ("Exact duplicate crops", f"{res['exact_duplicates']:,}"),
                        (
                            "Crops needing duplicate review",
                            Text(f"{res['needs_review']:,}", style="dark_orange" if res["needs_review"] else ""),
                        ),
                    ],
                    "Image quality & duplicates",
                )
            )
            for table_id, rows, fields in (
                ("rejections", detail["rejections"], ("reason", "count")),
                ("additive", detail["additive"], ("outcome", "status", "count")),
                ("duplicates", detail["duplicates"], ("decision", "count")),
            ):
                table = self.query_one(f"#{table_id}", DataTable)
                table.clear()
                for row in rows:
                    table.add_row(*[styled(row[f]) if f == "status" else number(row[f]) for f in fields])
                if not rows:
                    table.add_row(*(["none"] + [""] * (len(fields) - 1)))
            self.query_one("#quality-note", Static).update(
                "Photo rates use evaluated photos only (reuse-only and rejected tasks excluded). "
                "Detections are candidates, not confirmed graffiti; masks are not necessarily unique; "
                "rates are not recall."
            )

        def render_workers(self, report):
            table = self.query_one("#workers", DataTable)
            previous = self.selected_worker
            table.clear()
            workers = report["workers"]
            for w in workers:
                m = w.get("metrics") or {}
                rate = m.get("images_per_second")
                table.add_row(
                    styled(md.worker_state(w)),
                    w["hostname"][:24],
                    w["device"],
                    md.format_duration(w["age"]),
                    number(m.get("completed")),
                    f"{rate:.2f}" if rate is not None else "",
                    number(m.get("gpu_utilization")),
                    gpu_memory(m),
                    gpu_busy(m),
                    gpu_idle(m),
                    f"{m.get('pending', '')}/{m.get('pipeline_capacity', '')}" if "pending" in m else "",
                    number(m.get("gpu_ready")),
                    number(m.get("cpu_io_pending")),
                    number((m.get("stage_queues") or {}).get("persist")),
                    Text(
                        str(m.get("adaptive_reason", "")) + (" (paused)" if m.get("admission_paused") else ""),
                        style="dark_orange" if m.get("admission_paused") else "",
                    ),
                    key=w["id"],
                )
            ids = [w["id"] for w in workers]
            if previous in ids:
                table.move_cursor(row=ids.index(previous))
            elif ids:
                self.selected_worker = ids[0]
            self.render_worker_detail()

        def render_worker_detail(self):
            workers = {w["id"]: w for w in (self.report or {}).get("workers", [])}
            self.query_one("#worker-detail", Static).update(render_worker_detail(workers.get(self.selected_worker)))

        def on_data_table_row_highlighted(self, event):
            if event.data_table.id == "workers" and event.row_key is not None:
                self.selected_worker = event.row_key.value
                self.render_worker_detail()

        def render_events(self, report):
            table = self.query_one("#events", DataTable)
            table.clear()
            for e in report["events"]:
                note = e["additive"] or ", ".join(e["reasons"] or [])
                table.add_row(
                    md.local_time(e["created_at"]),
                    styled(e["event"]),
                    str(e["task_id"] or ""),
                    e["crops"] or "",
                    e["masks"] or "",
                    note,
                )

        def render_errors(self, detail):
            table = self.query_one("#error-table", DataTable)
            table.clear()
            for e in detail["errors"]:
                table.add_row(
                    e["kind"],
                    styled(e["status"]),
                    f"{e['count']:,}",
                    str(e["max_attempts"]),
                    md.local_time(e["last_seen"]),
                    e["error"],
                )
            if not detail["errors"]:
                table.add_row("", "", "", "", "", Text("No task errors recorded", style="green"))

        # --------------------------------------------------------- actions
        def action_refresh(self):
            self.load(detail=True)

        def action_toggle_pause(self):
            self.paused = not self.paused
            self.render_header()

        def action_interval(self, step):
            current = min(range(len(INTERVALS)), key=lambda i: abs(INTERVALS[i] - self.interval))
            self.interval = INTERVALS[max(0, min(len(INTERVALS) - 1, current + step))]
            if self.timer is not None:
                self.timer.stop()
            self.timer = self.set_interval(self.interval, self.tick)
            self.render_header()

        def action_next_area(self):
            self.load(detail=True, next_area=True)

        def action_show_tab(self, tab):
            self.query_one(TabbedContent).active = "workers-tab" if tab == "workers" else tab

        def on_unmount(self):
            self.source.close()


def main(argv=None) -> int:
    """Entry point for ``flockform-crawl monitor``."""
    parser = argparse.ArgumentParser(
        prog="flockform-crawl monitor", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--area", help="Open this area (id, id prefix or name) directly, skipping the run picker")
    parser.add_argument(
        "--latest", action="store_true", help="Open the most recently active run directly, skipping the run picker"
    )
    parser.add_argument("--interval", type=int, default=15, help="Live refresh seconds (minimum 5)")
    parser.add_argument(
        "--detail-every", type=int, default=4, help="Refresh coverage/quality/errors every N live refreshes (default 4)"
    )
    args = parser.parse_args(argv)
    if args.interval < 5:
        parser.error("--interval must be at least 5 seconds")
    if args.detail_every < 1:
        parser.error("--detail-every must be positive")
    if App is None:
        parser.error(
            'The monitor needs Textual. Install it with: uv pip install "textual>=1"  '
            '(or: uv pip install -e ".[monitor]")'
        )
    from dotenv import load_dotenv

    load_dotenv(Path.cwd() / ".env", override=False)
    load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=False)
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        parser.error("DATABASE_URL is missing. Configure the project .env file.")
    # AREA_NAME (a worker setting) is deliberately not used: it can point at an old
    # run, and the monitor otherwise starts with the run picker, latest run first.
    MonitorApp(
        DatabaseSource(dsn),
        area=args.area,
        interval=args.interval,
        detail_every=args.detail_every,
        pick=not (args.area or args.latest),
    ).run()
    print("Monitor stopped. Remote workers are unaffected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
