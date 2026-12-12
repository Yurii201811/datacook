"""Performance benchmark: datacook's core workflow on large data (time + memory).

usage:
  python tools/bench_perf.py gen --rows 1000000 --dir DIR    # DIR/data_<rows>.{csv,parquet}
  python tools/bench_perf.py run PHASE --rows N --dir DIR    # one phase, one process, JSON
  python tools/bench_perf.py suite --rows N --dir DIR [--repeat 3] [--phases a,b] [--json F]
      each phase in fresh processes, medians of the repeats

Phases (each runs in its own process, allocators set up as in the app: `allocator.configure()`):
  import      import time of `datacook.engine` and of the app (`datacook.app.mainwindow`)
  startup     QApplication + AppController + MainWindow shown (offscreen)
  probe_csv   `probe.detect_csv` (reader dialog sniffing)
  read_csv    read the CSV through the Session (default params: C parser, pyarrow dtypes)
  read_csv_pa the same with `engine="pyarrow"`
  read_parquet
  chain       source (parquet) + 10 typical steps, every node materialised once (timed per
              step), then: edit an early step's params and re-materialise the leaves (which
              nodes recompute?), edit the last step (only it should recompute)
  preview     the params-form preview (`Session.evaluate(..., head=200)`) of every chain
              step and of more row ops, parents already materialised: time per op
  rowops      full results of row-selecting ops on the source (drop duplicates, drop
              missing, rows with missing values, sample, filter by values / text)
  app         the real MainWindow (offscreen) with the chain added to its session:
              select a node -> data view shows rows; schema dock column statistics; GUI
              stalls (longest gap of a 10 ms timer while it happens); scrolling (paint);
              adding a sort step through the params form (preview, then Apply)

Memory: "held" = VmRSS after gc + `allocator.release()` minus the process baseline before
the phase; "peak" = VmHWM (high-water mark) of the process during the phase, minus baseline.
`QT_QPA_PLATFORM=offscreen` is set for the Qt phases.
"""

import argparse
import gc
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
from typing import Any


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PHASES = (
    "import",
    "startup",
    "probe_csv",
    "read_csv",
    "read_csv_pa",
    "read_parquet",
    "chain",
    "preview",
    "rowops",
    "app",
)


# --- memory helpers ------------------------------------------------------------------------
def _status() -> dict[str, float]:
    result = {}
    for line in pathlib.Path("/proc/self/status").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("VmRSS", "VmHWM"):
            result[key] = int(value.split()[0]) / 1024
    return result


def reset_peak() -> None:
    pathlib.Path("/proc/self/clear_refs").write_text("5")


def settle() -> float:
    """RSS (MiB) after gc and giving freed memory back to the OS."""
    from datacook import allocator

    gc.collect()
    allocator.release()
    return _status()["VmRSS"]


class Meter:
    """Times + held / peak memory of labelled stages relative to a baseline."""

    def __init__(self) -> None:
        self.base = settle()
        reset_peak()
        self.results: dict[str, float] = {}

    def stage(self, label: str, seconds: float) -> None:
        peak = _status()["VmHWM"]
        held = settle()
        self.results[f"{label}.s"] = round(seconds, 4)
        self.results[f"{label}.held_mb"] = round(held - self.base, 1)
        self.results[f"{label}.peak_mb"] = round(peak - self.base, 1)


# --- data ----------------------------------------------------------------------------------
def make_table(n: int, seed: int = 0) -> Any:
    """Mixed dtypes: ints (with NA), floats (with NaN), few / many distinct strings, datetimes."""
    import numpy as np
    import pyarrow as pa

    rng = np.random.default_rng(seed)

    def mask(p: float) -> Any:
        return rng.random(n) < p

    cities = np.array([f"city_{i:02d}" for i in range(20)], dtype=object)
    city = cities[rng.integers(0, 20, n)]
    ts = np.datetime64("2020-01-01T00:00:00", "s") + rng.integers(0, 5 * 365 * 86400, n).astype(
        "timedelta64[s]"
    )
    customer = np.char.add("cust_", rng.integers(0, max(n // 10, 1), n).astype(str))
    return pa.table({
        "id": pa.array(np.arange(n)),
        "store": pa.array(rng.integers(0, 1000, n)),
        "qty": pa.array(rng.integers(0, 100, n), mask=mask(0.03)),
        "price": pa.array(rng.normal(100, 20, n), mask=mask(0.05)),
        "score": pa.array(rng.random(n)),
        "city": pa.array(city, type=pa.string(), mask=mask(0.02)),
        "customer": pa.array(customer, type=pa.string()),
        "ts": pa.array(ts, mask=mask(0.01)),
        "flag": pa.array(rng.random(n) < 0.5),  # noqa: PLR2004
    })


def data_paths(directory: pathlib.Path, rows: int) -> tuple[pathlib.Path, pathlib.Path]:
    return directory / f"data_{rows}.csv", directory / f"data_{rows}.parquet"


def gen(directory: pathlib.Path, rows: int) -> None:
    import pyarrow.csv as pacsv
    import pyarrow.parquet as pq

    directory.mkdir(parents=True, exist_ok=True)
    csv, parquet = data_paths(directory, rows)
    table = make_table(rows)
    pq.write_table(table, parquet)
    pacsv.write_csv(table, csv)
    for path in (csv, parquet):
        print(f"{path} {path.stat().st_size / 2**20:.0f} MiB")


# --- the chain -----------------------------------------------------------------------------
def build_chain(session: Any, parquet: pathlib.Path) -> dict[str, Any]:
    """Source + 10 steps; returns {label: node}. Groupby / pivot branch off the sort."""
    ops = session.registry

    def rec(op_id: str, **params: Any) -> Any:
        return ops[op_id].record(**params)

    nodes: dict[str, Any] = {}
    add = session.add
    nodes["read"] = n = add(rec("read_parquet", path=str(parquet)))
    nodes["fill"] = n = add(rec("fill_statistic", columns=["price"], statistic="mean"), [n])
    nodes["filter"] = n = add(rec("filter_rows", expr="score > 0.1"), [n])
    nodes["calc"] = n = add(rec("calculate_columns", expr="revenue = price * qty"), [n])
    nodes["upper"] = n = add(rec("str_case", columns=["city"], case="upper"), [n])
    nodes["replace"] = n = add(rec("str_replace", columns=["customer"], pat="cust_", repl="c"), [n])
    nodes["dt_parts"] = n = add(
        rec("dt_parts", column="ts", parts=["year", "month", "day_of_week"]), [n]
    )
    nodes["sort"] = n = add(rec("sort_rows", by=["revenue"], ascending=False), [n])
    nodes["groupby"] = g = add(
        rec(
            "groupby_aggregate",
            by=["city", "ts_month"],
            aggregations=[
                {"column": "revenue", "func": "sum", "name": "revenue_sum"},
                {"column": "qty", "func": "mean", "name": "qty_mean"},
            ],
        ),
        [n],
    )
    nodes["merge"] = add(rec("merge", how="left", on=["city", "ts_month"]), [n, g])
    nodes["pivot"] = add(
        rec("pivot", index=["city"], columns="ts_month", values="revenue_sum", aggfunc="sum"), [g]
    )
    return nodes


# --- phases --------------------------------------------------------------------------------
def phase_import(_args: argparse.Namespace) -> dict[str, float]:
    t0 = time.perf_counter()
    import datacook.engine
    import datacook.engine.ops

    t1 = time.perf_counter()
    import pandas as pd  # noqa: F401

    t2 = time.perf_counter()
    import datacook.app.mainwindow  # noqa: F401

    t3 = time.perf_counter()
    return {
        "engine_import.s": round(t1 - t0, 4),
        "pandas_import.s": round(t2 - t1, 4),
        "app_import.s": round(t3 - t2, 4),
        "total_import.s": round(t3 - t0, 4),
    }


def phase_startup(_args: argparse.Namespace) -> dict[str, float]:
    t0 = time.perf_counter()
    from datacook import allocator

    allocator.configure()
    from prettyqt.qt import QtWidgets

    from datacook.app.application import create_window

    t1 = time.perf_counter()
    qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = create_window()
    window.show()
    qapp.processEvents()
    t2 = time.perf_counter()
    window.app.close() if hasattr(window.app, "close") else None
    return {
        "imports.s": round(t1 - t0, 4),
        "window.s": round(t2 - t1, 4),
        "total.s": round(t2 - t0, 4),
        "rss_mb": round(_status()["VmRSS"], 1),
    }


def phase_probe_csv(args: argparse.Namespace) -> dict[str, float]:
    from datacook.engine import probe

    csv, _ = data_paths(args.dir, args.rows)
    t0 = time.perf_counter()
    probe.detect_csv(csv)
    return {"probe.s": round(time.perf_counter() - t0, 4)}


def _read(args: argparse.Namespace, record: Any) -> dict[str, float]:
    from datacook.engine import Session

    meter = Meter()
    session = Session(memory_budget=2**40)
    node = session.add(record)
    t0 = time.perf_counter()
    session.materialize(node.id)
    meter.stage("read", time.perf_counter() - t0)
    meter.results["frame_mb"] = round(session.memory().used / 2**20, 1)
    summary = session.summary(node.id)
    meter.results["dtypes"] = ",".join(c.dtype for c in summary.columns)  # ty: ignore[invalid-assignment]
    return meter.results


def phase_read_csv(args: argparse.Namespace) -> dict[str, float]:
    from datacook.engine.ops import sources

    csv, _ = data_paths(args.dir, args.rows)
    return _read(args, sources.ReadCsv.record(path=str(csv)))


def phase_read_csv_pa(args: argparse.Namespace) -> dict[str, float]:
    from datacook.engine.ops import sources

    csv, _ = data_paths(args.dir, args.rows)
    return _read(args, sources.ReadCsv.record(path=str(csv), engine="pyarrow"))


def phase_read_parquet(args: argparse.Namespace) -> dict[str, float]:
    from datacook.engine.ops import sources

    _, parquet = data_paths(args.dir, args.rows)
    return _read(args, sources.ReadParquet.record(path=str(parquet)))


def phase_chain(args: argparse.Namespace) -> dict[str, float]:
    from datacook.engine import EventKind, Session

    _, parquet = data_paths(args.dir, args.rows)
    meter = Meter()
    session = Session(memory_budget=2**40)
    computed: list[str] = []
    session.subscribe(
        lambda e: computed.extend(e.node_ids) if e.kind == EventKind.MATERIALIZED else None
    )
    nodes = build_chain(session, parquet)
    label_of = {n.id: label for label, n in nodes.items()}
    total = 0.0
    for label, node in nodes.items():
        t0 = time.perf_counter()
        session.materialize(node.id)
        dt = time.perf_counter() - t0
        total += dt
        meter.results[f"step.{label}.s"] = round(dt, 4)
        meter.results[f"step.{label}.cache_mb"] = round(session.memory().used / 2**20, 1)
    meter.stage("chain", total)
    meter.results["cache_mb"] = round(session.memory().used / 2**20, 1)
    meter.results["cached_nodes"] = session.memory().cached_nodes
    # (c) edit an early step: only it and its descendants may recompute
    computed.clear()
    t0 = time.perf_counter()
    session.update(
        nodes["filter"].id,
        params=nodes["filter"].record.params.model_copy(update={"expr": "score > 0.2"}),
    )
    for leaf in ("merge", "pivot"):
        session.materialize(nodes[leaf].id)
    meter.stage("edit_early", time.perf_counter() - t0)
    meter.results["edit_early.recomputed"] = "+".join(label_of[i] for i in computed)  # ty: ignore[invalid-assignment]
    # edit the last step: only it recomputes
    computed.clear()
    pivot = session.get(nodes["pivot"].id)
    t0 = time.perf_counter()
    session.update(pivot.id, params=pivot.record.params.model_copy(update={"aggfunc": "mean"}))
    session.materialize(pivot.id)
    meter.stage("edit_last", time.perf_counter() - t0)
    meter.results["edit_last.recomputed"] = "+".join(label_of[i] for i in computed)  # ty: ignore[invalid-assignment]
    return meter.results


def _extra_records(session: Any) -> dict[str, Any]:
    """Row ops on the source that the chain does not have."""
    ops = session.registry

    def rec(op_id: str, **params: Any) -> Any:
        return ops[op_id].record(**params)

    return {
        "sort_multi": rec("sort_rows", by=["city", "ts"]),
        "sort_score": rec("sort_rows", by=["score"]),
        "drop_duplicates": rec("drop_duplicates", subset=["customer"]),
        "drop_duplicates_last": rec("drop_duplicates", subset=["customer"], keep="last"),
        "drop_duplicates_city_last": rec("drop_duplicates", subset=["city"], keep="last"),
        "drop_duplicates_all_false": rec("drop_duplicates", keep=False),
        "dropna": rec("drop_missing"),
        "filter_missing": rec("filter_missing"),
        "sample": rec("sample", frac=0.5),
        "filter_isin": rec("filter_isin", column="city", values=["city_01", "city_07"]),
        "filter_text": rec("filter_text", column="customer", mode="endswith", pat="7"),
    }


def _timed(meter: Any, key: str, fn: Any, repeat: int = 1) -> None:
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    meter.results[key] = round(statistics.median(times), 4)


def phase_preview(args: argparse.Namespace) -> dict[str, float]:
    from datacook.engine import Session

    _, parquet = data_paths(args.dir, args.rows)
    meter = Meter()
    session = Session(memory_budget=2**40)
    nodes = build_chain(session, parquet)
    for node in nodes.values():
        session.materialize(node.id)
    read = nodes["read"]
    cases = {label: (n.record, n.parents) for label, n in nodes.items() if label != "read"}
    cases.update({k: (r, (read.id,)) for k, r in _extra_records(session).items()})
    for label, (record, parents) in cases.items():
        _timed(
            meter,
            f"preview.{label}.s",
            lambda r=record, p=parents: session.evaluate(r, p, head=200),
        )
    return meter.results


def phase_rowops(args: argparse.Namespace) -> dict[str, float]:
    from datacook.engine import Session

    _, parquet = data_paths(args.dir, args.rows)
    meter = Meter()
    session = Session(memory_budget=2**40)
    read = session.add(session.registry["read_parquet"].record(path=str(parquet)))
    session.materialize(read.id)
    for label, record in _extra_records(session).items():
        if label.startswith(("sort", "drop_duplicates_")):
            continue  # (preview cases)
        _timed(meter, f"full.{label}.s", lambda r=record: session.evaluate(r, [read]))
    return meter.results


def phase_app(args: argparse.Namespace) -> dict[str, float]:
    from datacook import allocator

    allocator.configure()
    from prettyqt.qt import QtCore, QtWidgets

    from datacook.app.controllers import AppController
    from datacook.app.mainwindow import MainWindow
    from datacook.app.settings import AppSettings
    from datacook.app.slots import SlotState

    _, parquet = data_paths(args.dir, args.rows)
    qapp = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    settings = AppSettings(selection_debounce_ms=0, preview_debounce_ms=0)
    app = AppController(settings=settings)
    window = MainWindow(app)
    window.resize(1400, 900)
    window.show()
    qapp.processEvents()
    # the schema dock is a tab behind Parameters: bring it to the front
    window.docks["schema"].raise_()
    qapp.processEvents()
    meter = Meter()

    gaps: list[float] = []
    last = [time.perf_counter()]

    def tick() -> None:
        now = time.perf_counter()
        gaps.append(now - last[0])
        last[0] = now

    timer = QtCore.QTimer()
    timer.setInterval(10)
    timer.timeout.connect(tick)

    def wait(cond: Any, timeout: float = 600.0) -> None:
        end = time.perf_counter() + timeout
        while not cond():
            if time.perf_counter() > end:
                msg = "timeout"
                raise TimeoutError(msg)
            qapp.processEvents(QtCore.QEventLoop.ProcessEventsFlag.AllEvents, 5)
            time.sleep(0.001)

    def measured(label: str, action: Any, cond: Any) -> None:
        gaps.clear()
        last[0] = time.perf_counter()
        timer.start()
        t0 = time.perf_counter()
        action()
        wait(cond)
        dt = time.perf_counter() - t0
        timer.stop()
        meter.stage(label, dt)
        meter.results[f"{label}.max_stall_ms"] = round(max(gaps, default=dt) * 1000, 1)

    view = window.widgets["dataview"]
    schema = window.widgets["schema"]
    slot = app.nodes.slot

    def rows_shown() -> bool:
        model = view.page.model
        if slot.state != SlotState.READY or model.rowCount() == 0:
            return False
        model.data(model.index(0, 0))  # first cell formatted
        return True

    nodes = build_chain(app.session, parquet)  # direct session adds: no undo needed here
    for _ in range(3):
        qapp.processEvents()

    def select(label: str) -> Any:
        return lambda: setattr(app.state, "current", nodes[label].id)

    measured("select_source", select("read"), rows_shown)
    measured(
        "select_step3", select("calc"), lambda: slot.node_id == nodes["calc"].id and rows_shown()
    )
    measured(
        "select_leaf", select("merge"), lambda: slot.node_id == nodes["merge"].id and rows_shown()
    )
    # a cached node (computed as the leaf's ancestor, still in the cache)
    measured(
        "reselect_cached", select("sort"), lambda: slot.node_id == nodes["sort"].id and rows_shown()
    )

    stats_done: list[str] = []
    on_stats = schema._on_stats

    def record_stats(key: Any, future: Any) -> None:
        on_stats(key, future)
        stats_done.append(key[1])

    schema._on_stats = record_stats

    def set_column(name: str) -> Any:
        return lambda: setattr(app.state, "column", name)

    for label, column in (
        ("profile_float", "price"),
        ("profile_str_low", "city"),
        ("profile_str_high", "customer"),
        ("profile_ts", "ts"),
    ):
        measured(label, set_column(column), lambda c=column: c in stats_done)
    # scroll to the middle / the end: GUI-thread paint of the visible cells right after the
    # scroll (before any prefetch), then wait for the prefetch job
    table = view.page.viewer.table_data
    for label, fraction in (("scroll_mid", 0.5), ("scroll_end", 1.0)):
        bar = table.verticalScrollBar()
        t0 = time.perf_counter()
        bar.setValue(int(bar.maximum() * fraction))
        table.viewport().repaint()
        meter.results[f"{label}.paint_s"] = round(time.perf_counter() - t0, 4)
        qapp.processEvents()
    # add a step through the params form: preview (full op on the parent, head shown),
    # then Apply (the new node's full result shown)
    preview = app.preview
    parent = nodes["dt_parts"].id
    app.state.current = parent
    wait(lambda: slot.node_id == parent and rows_shown())
    record = app.session.registry["sort_rows"].Params(by=["score"], ascending=False)
    measured(
        "preview_sort",
        lambda: preview.start_add("sort_rows", [parent], record),
        lambda: preview.slot.state == SlotState.READY,
    )
    committed: list[str] = []
    measured(
        "commit_sort",
        lambda: committed.append(preview.commit() or ""),
        lambda: preview.spec is None and slot.node_id == committed[0] and rows_shown(),
    )
    meter.results["cache_mb"] = round(app.session.memory().used / 2**20, 1)
    window.project.ask_save_changes = lambda: "discard"  # no modal "Save?" offscreen
    window.close()
    return meter.results


def run_phase(args: argparse.Namespace) -> None:
    if args.phase not in ("import", "startup"):
        from datacook import allocator

        allocator.configure()
    result = globals()[f"phase_{args.phase}"](args)
    print("RESULT " + json.dumps(result))


def _run_once(python: str, script: str, phase: str, args: argparse.Namespace) -> dict | None:
    cmd = [python, script, "run", phase, "--rows", str(args.rows), "--dir", str(args.dir)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")), None)
    if line is None:
        print(f"{phase} failed ({script}):\n{out.stdout}\n{out.stderr}", file=sys.stderr)
        return None
    return json.loads(line[7:])


def suite(args: argparse.Namespace) -> None:
    """Each phase `--repeat` times in fresh processes; with `--base`, A/B interleaved.

    `--base WORKTREE` runs the same phase in another checkout (its `.venv` and its copy of
    this script) right before each run here, so both see the same machine load.
    """
    phases = args.phases.split(",") if args.phases else list(PHASES)
    variants = {"": (sys.executable, __file__)}
    if args.base:
        base = pathlib.Path(args.base)
        variants = {
            "before": (str(base / ".venv/bin/python"), str(base / "tools/bench_perf.py")),
            "after": (sys.executable, __file__),
        }
    table: dict[str, dict[str, dict[str, list[Any]]]] = {}
    for phase in phases:
        for _ in range(args.repeat):
            for variant, (python, script) in variants.items():
                result = _run_once(python, script, phase, args)
                for key, value in (result or {}).items():
                    runs = table.setdefault(phase, {}).setdefault(key, {})
                    runs.setdefault(variant, []).append(value)
    print(f"rows={args.rows} repeat={args.repeat} (median; all runs in brackets)")
    for phase, values in table.items():
        print(f"[{phase}]")
        for key, by_variant in values.items():
            cells = []
            for variant, runs in by_variant.items():
                label = f"{variant}: " if variant else ""
                if all(isinstance(v, int | float) for v in runs):
                    rounded = [round(v, 3) for v in runs]
                    cells.append(f"{label}{statistics.median(runs):9.3f} {rounded}")
                else:
                    cells.append(f"{label}{runs[0]}")
            print(f"  {key:34s} " + "   ".join(cells))
    if args.json:
        data = {"rows": args.rows, "phases": table}
        pathlib.Path(args.json).write_text(json.dumps(data, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "run", "suite"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("phase", choices=PHASES)
        p.add_argument("--rows", type=int, default=1_000_000)
        p.add_argument("--dir", type=pathlib.Path, required=True)
        if name == "suite":
            p.add_argument("--repeat", type=int, default=3)
            p.add_argument("--phases", default="")
            p.add_argument("--json", default="")
            p.add_argument("--base", default="", help="other worktree: A/B interleaved")
    args = parser.parse_args()
    if args.cmd == "gen":
        gen(args.dir, args.rows)
    elif args.cmd == "run":
        run_phase(args)
    else:
        suite(args)


if __name__ == "__main__":
    main()
