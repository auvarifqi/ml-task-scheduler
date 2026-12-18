import contextlib
import dataclasses
import enum
import json
import math
import os
import sqlite3
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from ml_task_scheduler.models import (
    Booking,
    GpuProcess,
    GpuRecord,
    KillReason,
    PruneAction,
    TERMINAL_STATES,
    PruneLogEntry,
    RunSample,
    RunStatus,
    Task,
    TaskRun,
    TaskState,
)
from ml_task_scheduler.storage.base import Repository

SCHEMA_VERSION = (1, 2)
"""(major, minor), as in semantic versioning. A minor version only adds what older code can
ignore (a column that may be NULL or has a default, a table, an index), so code of an older
minor of the same major still works with the database. Anything else is a new major, which
older code refuses. The major is `PRAGMA user_version`; the minor is in `schema_info`."""

# (major, minor) -> statements that bring a database of that major and the minor before to it
MINOR_MIGRATIONS: Dict[Tuple[int, int], List[str]] = {
    (1, 1): ["ALTER TABLE task ADD COLUMN run_as TEXT"],
    (1, 2): ["ALTER TABLE task ADD COLUMN stall_minutes REAL",
             "ALTER TABLE task ADD COLUMN on_stall TEXT NOT NULL DEFAULT 'notify'",
             "ALTER TABLE task_run ADD COLUMN stall_noticed_at REAL"],
}

TASK_TABLE = """
CREATE TABLE IF NOT EXISTS task (
    task_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    hostname            TEXT    NOT NULL,
    command             TEXT    NOT NULL,
    args_json           TEXT    NOT NULL DEFAULT '[]',
    use_shell           INTEGER NOT NULL DEFAULT 0,
    cwd                 TEXT    NOT NULL,
    env_json            TEXT,
    timeout_s           REAL,
    stdout_path         TEXT,
    stderr_path         TEXT,
    num_gpus            INTEGER NOT NULL,
    retries             INTEGER NOT NULL DEFAULT 0,
    force               INTEGER NOT NULL DEFAULT 0,
    serial_group        TEXT,
    submitted_by        TEXT,
    state               TEXT    NOT NULL,
    attempt             INTEGER NOT NULL DEFAULT 0,
    cancel_requested_at REAL,
    cancel_requested_by TEXT,
    message             TEXT,
    submitted_at        REAL    NOT NULL,
    finished_at         REAL,
    updated_at          REAL,
    restarts            INTEGER NOT NULL DEFAULT 0,
    resubmit_of         INTEGER,
    gpu_ids_json        TEXT    NOT NULL DEFAULT '[]',
    cancellable         INTEGER NOT NULL DEFAULT 0,
    queue_key           REAL, -- NULL means submitted_at
    mem_mib             REAL, -- NULL: needs whole idle GPUs
    run_as              TEXT, -- Unix account the task runs as; NULL: the coordinator's
    stall_minutes       REAL, -- NULL: the config's stall_minutes; 0: never
    on_stall            TEXT    NOT NULL DEFAULT 'notify'
)"""

TASK_RUN_TABLE = """
CREATE TABLE IF NOT EXISTS task_run (
    run_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id       INTEGER NOT NULL,
    attempt       INTEGER NOT NULL,
    hostname      TEXT    NOT NULL,
    status        TEXT    NOT NULL,
    gpus_json     TEXT    NOT NULL DEFAULT '[]',
    pid           INTEGER,
    pgid          INTEGER,
    start_time    REAL,
    end_time      REAL,
    exit_code     INTEGER,
    signal        TEXT,
    core_dumped   INTEGER NOT NULL DEFAULT 0,
    term_sent_at  REAL,
    kill_sent_at  REAL,
    kill_reason   TEXT,
    oom_suspected INTEGER NOT NULL DEFAULT 0,
    max_rss       INTEGER,
    user_cpu_s    REAL,
    sys_cpu_s     REAL,
    stdout_path   TEXT,
    stderr_path   TEXT,
    stdout_size   INTEGER,
    stderr_size   INTEGER,
    stdout_tail   TEXT,
    stderr_tail   TEXT,
    message       TEXT,
    stall_noticed_at REAL,
    UNIQUE (task_id, attempt)
)"""

STATEMENTS = [
    # the minor schema version (the major is PRAGMA user_version)
    "CREATE TABLE IF NOT EXISTS schema_info (key TEXT PRIMARY KEY, value INTEGER NOT NULL)",
    TASK_TABLE,
    "CREATE INDEX IF NOT EXISTS ix_task_state ON task (hostname, state)",
    TASK_RUN_TABLE,
    """CREATE TABLE IF NOT EXISTS task_run_sample (
    run_id         INTEGER NOT NULL,
    ts             REAL    NOT NULL,
    nproc          INTEGER NOT NULL,
    n_running      INTEGER NOT NULL,
    n_sleeping     INTEGER NOT NULL,
    n_dstate       INTEGER NOT NULL,
    n_zombie       INTEGER NOT NULL,
    cpu_pct        REAL,
    rss_bytes      INTEGER NOT NULL,
    gpu_mem_mib    REAL,
    gpu_util       REAL,
    stdout_bytes   INTEGER,
    stderr_bytes   INTEGER,
    last_output_at REAL,
    PRIMARY KEY (run_id, ts)
)""",
    "CREATE INDEX IF NOT EXISTS ix_task_run_sample_ts ON task_run_sample (ts)",
    """CREATE TABLE IF NOT EXISTS gpu_history (
    hostname       TEXT    NOT NULL,
    gpu_index      INTEGER NOT NULL,
    gpu_uuid       TEXT    NOT NULL,
    ts             REAL    NOT NULL,
    util_mean      REAL    NOT NULL,
    util_max       REAL    NOT NULL,
    mem_used_mean  REAL    NOT NULL,
    mem_used_max   REAL    NOT NULL,
    mem_total      REAL    NOT NULL,
    processes_json TEXT    NOT NULL DEFAULT '[]',
    PRIMARY KEY (hostname, gpu_index, ts)
)""",
    "CREATE INDEX IF NOT EXISTS ix_gpu_history_ts ON gpu_history (hostname, ts)",
    """CREATE TABLE IF NOT EXISTS gpu_booking (
    booking_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    hostname    TEXT    NOT NULL,
    gpu_index   INTEGER NOT NULL,
    task_id     INTEGER NOT NULL,
    booked_at   REAL    NOT NULL,
    released_at REAL
)""",
    # a GPU can have at most one active booking
    """CREATE UNIQUE INDEX IF NOT EXISTS ux_gpu_booking_active
    ON gpu_booking (hostname, gpu_index) WHERE released_at IS NULL""",
    """CREATE TABLE IF NOT EXISTS prune_log (
    prune_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    hostname     TEXT    NOT NULL,
    ts           REAL    NOT NULL,
    gpu_index    INTEGER NOT NULL,
    pid          INTEGER NOT NULL,
    user         TEXT,
    idle_minutes REAL    NOT NULL,
    action       TEXT    NOT NULL
)""",
    """
CREATE TABLE IF NOT EXISTS member (
    user      TEXT NOT NULL,
    host      TEXT NOT NULL,
    joined_at REAL NOT NULL,
    PRIMARY KEY (user, host)
)""",
]

# Task fields that update_task can change, and their columns
TASK_FIELD_COLUMNS = {
    "command": "command", "args": "args_json", "use_shell": "use_shell", "cwd": "cwd",
    "env": "env_json", "timeout": "timeout_s", "stdout_path": "stdout_path",
    "stderr_path": "stderr_path", "num_gpus": "num_gpus", "cancellable": "cancellable",
    "retries": "retries", "force": "force", "gpu_ids": "gpu_ids_json",
    "serial_group": "serial_group", "submitted_by": "submitted_by", "mem_mib": "mem_mib",
    "stall_minutes": "stall_minutes", "on_stall": "on_stall",
}


def _task_column_value(name: str, value: Any) -> Any:
    if name in ("args", "gpu_ids"):
        return json.dumps(list(value))
    if name == "env":
        return None if value is None else json.dumps(dict(value))
    if name in ("use_shell", "force", "cancellable"):
        return int(value)
    return value


# columns written by update_run
UPDATABLE_RUN_FIELDS = frozenset({"pid", "start_time", "term_sent_at", "kill_sent_at",
                                  "kill_reason", "stall_noticed_at"})
OUTPUT_COLUMNS = ("stdout_tail", "stderr_tail")


def _create_owner_only(path: str) -> None:
    """Create the database file owner-only (tasks store the submitter's environment).

    Only when it does not exist: closing any descriptor of a file drops every POSIX lock
    this process holds on it, including SQLite's. A process that loses its shared lock on
    a WAL database lets another process, when it closes, delete the -wal and -shm files
    still in use here ("database disk image is malformed")."""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    except FileExistsError:
        pass


class SqliteRepository(Repository):
    def __init__(self, path: str, hostname: str, timeout: float = 30.0):
        self.hostname = hostname
        self._path = str(path)
        in_memory = self._path == ":memory:"
        if not in_memory:
            _create_owner_only(self._path)
        self._conn = sqlite3.connect(self._path, timeout=timeout, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        if not in_memory:
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._migrate()

    def schema_version(self) -> Tuple[int, int]:
        """(major, minor) of the database."""
        major = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if "schema_info" not in self._tables():
            return major, 0
        row = self._conn.execute("SELECT value FROM schema_info WHERE key = 'minor'").fetchone()
        return major, row[0] if row else 0

    def _migrate(self) -> None:
        """Create the tables of a new database, or upgrade one of an older schema version. A
        newer minor of the same major is used as it is (see SCHEMA_VERSION)."""
        code_major, code_minor = SCHEMA_VERSION
        major, minor = self.schema_version()
        if major > code_major:
            raise RuntimeError(
                f"database schema v{major}.{minor} is newer than supported "
                f"v{code_major}.{code_minor}: a newer tsched changed it incompatibly"
            )
        exists = "task" in self._tables()
        if exists and major < code_major:
            raise RuntimeError(f"database schema v{major}.{minor} is older than v{code_major}.0: "
                               f"move {self._path} away to start a new database")
        with self._tx() as conn:
            if not exists:
                major, minor = SCHEMA_VERSION
            for (to_major, to_minor), statements in sorted(MINOR_MIGRATIONS.items()):
                if to_major == major and minor < to_minor <= code_minor:
                    for statement in statements:
                        if not self._applied(statement):
                            conn.execute(statement)
                    minor = to_minor
            for statement in STATEMENTS:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version={major}")
            conn.execute("INSERT OR REPLACE INTO schema_info (key, value) VALUES ('minor', ?)",
                         (minor,))

    def _applied(self, statement: str) -> bool:
        """Whether an `ALTER TABLE t ADD COLUMN c` is already in effect (a database whose
        minor version was lost), so that running the migration again is harmless."""
        words = statement.split()
        if [w.upper() for w in words[:2]] + [w.upper() for w in words[3:5]] != \
                ["ALTER", "TABLE", "ADD", "COLUMN"]:
            return False
        table, column = words[2], words[5]
        return column in {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}

    def _tables(self) -> Set[str]:
        return {r["name"] for r in self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}

    def close(self) -> None:
        self._conn.close()

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        """Write transaction; takes the write lock up front so read-then-write is atomic."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")

    # ---- tasks ---------------------------------------------------------------------------

    def add_task(self, task: Task) -> Task:
        with self._tx() as conn:
            # queue keys are distinct, so that moving tasks (set_queue_keys) is exact
            key = task.queue_place
            while conn.execute(
                    "SELECT 1 FROM task WHERE hostname = ? AND "
                    "COALESCE(queue_key, submitted_at) = ?", (self.hostname, key)).fetchone():
                key = math.nextafter(key, math.inf)
            cur = conn.execute(
                """INSERT INTO task (hostname, command, args_json, use_shell, cwd, env_json,
                       timeout_s, stdout_path, stderr_path, num_gpus, cancellable, retries, force,
                       serial_group, submitted_by, state, attempt, submitted_at, resubmit_of,
                       gpu_ids_json, queue_key, mem_mib, run_as, stall_minutes, on_stall)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    self.hostname,
                    task.command,
                    json.dumps(list(task.args)),
                    int(task.use_shell),
                    task.cwd,
                    None if task.env is None else json.dumps(task.env),
                    task.timeout,
                    task.stdout_path,
                    task.stderr_path,
                    task.num_gpus,
                    int(task.cancellable),
                    task.retries,
                    int(task.force),
                    task.serial_group,
                    task.submitted_by,
                    task.state.value,
                    task.attempt,
                    task.submitted_at,
                    task.resubmit_of,
                    json.dumps(list(task.gpu_ids)),
                    key,
                    task.mem_mib,
                    task.run_as,
                    task.stall_minutes,
                    task.on_stall,
                ),
            )
            task_id = cur.lastrowid
        return self._get_task(task_id)

    def get_task(self, task_id: int) -> Optional[Task]:
        row = self._conn.execute(
            "SELECT * FROM task WHERE hostname = ? AND task_id = ?", (self.hostname, task_id)
        ).fetchone()
        if row is None:
            return None
        run_row = self._conn.execute(
            """SELECT * FROM task_run WHERE hostname = ? AND task_id = ?
               ORDER BY attempt DESC LIMIT 1""",
            (self.hostname, task_id),
        ).fetchone()
        return _row_to_task(row, _row_to_run(run_row) if run_row else None)

    def _get_task(self, task_id: int) -> Task:
        task = self.get_task(task_id)
        assert task is not None
        return task

    def list_tasks(
        self, states: Optional[Iterable[TaskState]] = None, limit: Optional[int] = None
    ) -> List[Task]:
        sql = "SELECT * FROM task WHERE hostname = ?"
        params: List[Any] = [self.hostname]
        if states is not None:
            values = [TaskState(s).value for s in states]
            if not values:
                return []
            sql += f" AND state IN ({','.join('?' * len(values))})"
            params += values
        sql += " ORDER BY task_id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = list(reversed(self._conn.execute(sql, params).fetchall()))
        runs = self._latest_runs([r["task_id"] for r in rows])
        return [_row_to_task(r, runs.get(r["task_id"])) for r in rows]

    def _latest_runs(self, task_ids: Sequence[int]) -> Dict[int, TaskRun]:
        if not task_ids:
            return {}
        columns = ", ".join(f"r.{c}" for c in self._run_columns() if c not in OUTPUT_COLUMNS)
        found: Dict[int, TaskRun] = {}
        for chunk_start in range(0, len(task_ids), 500):
            chunk = task_ids[chunk_start:chunk_start + 500]
            marks = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"""SELECT {columns} FROM task_run r JOIN (
                        SELECT task_id, MAX(attempt) AS attempt FROM task_run
                        WHERE hostname = ? AND task_id IN ({marks}) GROUP BY task_id
                    ) latest ON r.task_id = latest.task_id AND r.attempt = latest.attempt
                    WHERE r.hostname = ?""",
                (self.hostname, *chunk, self.hostname),
            ).fetchall()
            found.update((r["task_id"], _row_to_run(r)) for r in rows)
        return found

    def _run_columns(self) -> List[str]:
        return [r["name"] for r in self._conn.execute("PRAGMA table_info(task_run)")]

    def list_runs(self, task_id: int) -> List[TaskRun]:
        rows = self._conn.execute(
            "SELECT * FROM task_run WHERE hostname = ? AND task_id = ? ORDER BY attempt",
            (self.hostname, task_id),
        ).fetchall()
        return [_row_to_run(r) for r in rows]

    def serial_group_finished_at(self, group: str) -> Optional[float]:
        row = self._conn.execute(
            """SELECT MAX(finished_at) FROM task
               WHERE hostname = ? AND serial_group = ? AND state IN (?, ?, ?)""",
            (self.hostname, group, *(s.value for s in TERMINAL_STATES)),
        ).fetchone()
        return row[0]

    def request_cancel(self, task_id: int, now: float, by: Optional[str]) -> Optional[Task]:
        with self._tx() as conn:
            conn.execute(
                """UPDATE task SET state = ?, finished_at = ?, message = 'cancelled before start',
                       cancel_requested_at = ?, cancel_requested_by = ?
                   WHERE hostname = ? AND task_id = ? AND state = ?""",
                (TaskState.CANCELLED.value, now, now, by, self.hostname, task_id,
                 TaskState.PENDING.value),
            )
            conn.execute(
                """UPDATE task SET cancel_requested_at = ?, cancel_requested_by = ?
                   WHERE hostname = ? AND task_id = ? AND state = ?
                     AND cancel_requested_at IS NULL""",
                (now, by, self.hostname, task_id, TaskState.RUNNING.value),
            )
            # a failed task whose run was lost: noted, so `resubmit --lost` leaves it
            conn.execute(
                """UPDATE task SET cancel_requested_at = ?, cancel_requested_by = ?
                   WHERE hostname = ? AND task_id = ? AND state = ?
                     AND cancel_requested_at IS NULL
                     AND (SELECT status FROM task_run r WHERE r.hostname = task.hostname
                          AND r.task_id = task.task_id ORDER BY attempt DESC LIMIT 1) = ?""",
                (now, by, self.hostname, task_id, TaskState.FAILED.value, RunStatus.LOST.value),
            )
        return self.get_task(task_id)

    def update_task(
        self, task_id: int, fields: Mapping[str, Any], states: Iterable[TaskState], now: float
    ) -> Optional[Task]:
        unknown = set(fields) - set(TASK_FIELD_COLUMNS)
        if unknown:
            raise ValueError(f"update_task cannot set {', '.join(sorted(unknown))}")
        allowed = [TaskState(s).value for s in states]
        assignments = [f"{TASK_FIELD_COLUMNS[name]} = ?" for name in fields] + ["updated_at = ?"]
        values = [_task_column_value(name, value) for name, value in fields.items()] + [now]
        with self._tx() as conn:
            cur = conn.execute(
                f"""UPDATE task SET {', '.join(assignments)}
                    WHERE hostname = ? AND task_id = ?
                      AND state IN ({','.join('?' * len(allowed))})""",
                (*values, self.hostname, task_id, *allowed),
            )
            if cur.rowcount != 1:
                return None
        return self._get_task(task_id)

    def set_queue_keys(self, keys: Mapping[int, float], expected: Mapping[int, float]
                       ) -> bool:
        with self._tx() as conn:
            for task_id, old in expected.items():
                row = conn.execute(
                    "SELECT state, queue_key, submitted_at FROM task "
                    "WHERE hostname = ? AND task_id = ?", (self.hostname, task_id)).fetchone()
                place = None if row is None else (
                    row["submitted_at"] if row["queue_key"] is None else row["queue_key"])
                if row is None or row["state"] != TaskState.PENDING.value or place != old:
                    return False
            conn.executemany(
                "UPDATE task SET queue_key = ? WHERE hostname = ? AND task_id = ?",
                [(key, self.hostname, task_id) for task_id, key in keys.items()])
        return True

    def host_of(self, task_id: int) -> Optional[str]:
        row = self._conn.execute("SELECT hostname FROM task WHERE task_id = ?",
                                 (task_id,)).fetchone()
        return row["hostname"] if row else None

    def start_task(
        self, task_id: int, gpus: Sequence[int], now: float, stdout_path: str, stderr_path: str,
        claim_from: Optional[str] = None,
    ) -> Optional[Task]:
        try:
            with self._tx() as conn:
                if claim_from is not None:
                    cur = conn.execute(
                        """UPDATE task SET hostname = ?
                           WHERE hostname = ? AND task_id = ? AND state = ?""",
                        (self.hostname, claim_from, task_id, TaskState.PENDING.value))
                    if cur.rowcount != 1:
                        return None
                cur = conn.execute(
                    """UPDATE task SET state = ?, attempt = attempt + 1
                       WHERE hostname = ? AND task_id = ? AND state = ?""",
                    (TaskState.RUNNING.value, self.hostname, task_id, TaskState.PENDING.value),
                )
                if cur.rowcount != 1:
                    return None
                conn.execute(
                    """INSERT INTO task_run (task_id, attempt, hostname, status, gpus_json,
                           stdout_path, stderr_path)
                       SELECT task_id, attempt, hostname, ?, ?, ?, ? FROM task
                       WHERE hostname = ? AND task_id = ?""",
                    (RunStatus.STARTING.value, json.dumps(list(gpus)), stdout_path,
                     stderr_path, self.hostname, task_id),
                )
                conn.executemany(
                    """INSERT INTO gpu_booking (hostname, gpu_index, task_id, booked_at)
                       VALUES (?, ?, ?, ?)""",
                    [(self.hostname, g, task_id, now) for g in gpus],
                )
        except sqlite3.IntegrityError:
            return None
        return self._get_task(task_id)

    def set_run_launched(self, run_id: int, pgid: int, now: float) -> None:
        with self._tx() as conn:
            conn.execute(
                """UPDATE task_run SET status = ?, pgid = ?, start_time = ?
                   WHERE hostname = ? AND run_id = ? AND status = ?""",
                (RunStatus.RUNNING.value, pgid, now, self.hostname, run_id,
                 RunStatus.STARTING.value),
            )

    def update_run(self, run_id: int, **fields: object) -> None:
        unknown = set(fields) - UPDATABLE_RUN_FIELDS
        if unknown:
            raise ValueError(f"update_run cannot set {', '.join(sorted(unknown))}")
        if not fields:
            return
        values = [v.value if isinstance(v, enum.Enum) else v for v in fields.values()]
        assignments = ", ".join(f"{name} = ?" for name in fields)
        with self._tx() as conn:
            conn.execute(
                f"UPDATE task_run SET {assignments} WHERE hostname = ? AND run_id = ?",
                (*values, self.hostname, run_id),
            )

    def finish_run(
        self, run: TaskRun, task_state: TaskState, now: float, message: Optional[str] = None,
        host_restart: bool = False,
    ) -> None:
        if task_state == TaskState.RUNNING:
            raise ValueError("finish_run needs a terminal or pending task state")
        if not run.status.is_terminal:
            raise ValueError(f"finish_run needs a terminal run status, got {run.status.value}")
        with self._tx() as conn:
            conn.execute(
                """UPDATE task_run SET status = ?, pid = ?, pgid = ?, start_time = ?,
                       end_time = ?, exit_code = ?, signal = ?, core_dumped = ?,
                       term_sent_at = ?, kill_sent_at = ?, kill_reason = ?, oom_suspected = ?,
                       max_rss = ?, user_cpu_s = ?, sys_cpu_s = ?, stdout_size = ?,
                       stderr_size = ?, stdout_tail = ?, stderr_tail = ?, message = ?
                   WHERE hostname = ? AND run_id = ?""",
                (
                    run.status.value, run.pid, run.pgid, run.start_time, run.end_time,
                    run.exit_code, run.signal, int(run.core_dumped), run.term_sent_at,
                    run.kill_sent_at, run.kill_reason.value if run.kill_reason else None,
                    int(run.oom_suspected), run.max_rss, run.user_cpu_s, run.sys_cpu_s,
                    run.stdout_size, run.stderr_size, run.stdout_tail, run.stderr_tail,
                    run.message, self.hostname, run.run_id,
                ),
            )
            conn.execute(
                """UPDATE task SET state = ?, message = ?, finished_at = ?,
                       restarts = restarts + ?
                   WHERE hostname = ? AND task_id = ? AND state = ?""",
                (task_state.value, message, now if task_state.is_terminal else None,
                 int(host_restart), self.hostname, run.task_id, TaskState.RUNNING.value),
            )
            self._release(conn, run.task_id, now)

    def _release(self, conn: sqlite3.Connection, task_id: int, now: float) -> None:
        conn.execute(
            """UPDATE gpu_booking SET released_at = ?
               WHERE hostname = ? AND task_id = ? AND released_at IS NULL""",
            (now, self.hostname, task_id),
        )

    # ---- run samples ---------------------------------------------------------------------
    # run ids are unique across hosts' tables only per database; samples follow their run

    def add_run_sample(self, sample: RunSample) -> None:
        with self._tx() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO task_run_sample (run_id, ts, nproc, n_running,
                       n_sleeping, n_dstate, n_zombie, cpu_pct, rss_bytes, gpu_mem_mib,
                       gpu_util, stdout_bytes, stderr_bytes, last_output_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                tuple(getattr(sample, f.name) for f in dataclasses.fields(RunSample)),
            )

    def run_samples(self, run_id: int) -> List[RunSample]:
        rows = self._conn.execute(
            "SELECT * FROM task_run_sample WHERE run_id = ? ORDER BY ts", (run_id,)
        ).fetchall()
        return [_row_to_sample(r) for r in rows]

    def latest_run_samples(self, run_ids: Iterable[int]) -> Dict[int, RunSample]:
        found: Dict[int, RunSample] = {}
        for run_id in set(run_ids):
            row = self._conn.execute(
                "SELECT * FROM task_run_sample WHERE run_id = ? ORDER BY ts DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if row is not None:
                found[run_id] = _row_to_sample(row)
        return found

    def delete_run_samples_before(self, ts: float) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                """DELETE FROM task_run_sample WHERE ts < ? AND run_id IN (
                       SELECT run_id FROM task_run WHERE hostname = ?)""",
                (ts, self.hostname),
            )
            return cur.rowcount

    # ---- bookings ------------------------------------------------------------------------

    def active_bookings(self) -> List[Booking]:
        return self._bookings(
            """SELECT * FROM gpu_booking WHERE hostname = ? AND released_at IS NULL
               ORDER BY gpu_index""",
            (self.hostname,),
        )

    def bookings_since(self, ts: float) -> List[Booking]:
        return self._bookings(
            """SELECT * FROM gpu_booking
               WHERE hostname = ? AND (released_at IS NULL OR released_at >= ?)
               ORDER BY gpu_index, booked_at""",
            (self.hostname, ts),
        )

    def _bookings(self, sql: str, params: Sequence[Any]) -> List[Booking]:
        return [
            Booking(r["hostname"], r["gpu_index"], r["task_id"], r["booked_at"], r["released_at"])
            for r in self._conn.execute(sql, params).fetchall()
        ]

    def release_orphan_bookings(self, now: float) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                """UPDATE gpu_booking SET released_at = ?
                   WHERE hostname = ? AND released_at IS NULL AND task_id NOT IN (
                       SELECT task_id FROM task WHERE hostname = ? AND state = ?)""",
                (now, self.hostname, self.hostname, TaskState.RUNNING.value),
            )
            return cur.rowcount

    # ---- gpu history ---------------------------------------------------------------------

    def add_gpu_history(self, records: Iterable[GpuRecord]) -> None:
        rows = [
            (
                self.hostname, r.gpu_index, r.gpu_uuid, r.ts, r.util_mean, r.util_max,
                r.mem_used_mean, r.mem_used_max, r.mem_total,
                json.dumps([[p.pid, p.user, p.used_mem_mib] for p in r.processes]),
            )
            for r in records
        ]
        with self._tx() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO gpu_history (hostname, gpu_index, gpu_uuid, ts,
                       util_mean, util_max, mem_used_mean, mem_used_max, mem_total,
                       processes_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )

    def gpu_history_since(self, ts: float) -> List[GpuRecord]:
        rows = self._conn.execute(
            """SELECT * FROM gpu_history WHERE hostname = ? AND ts >= ?
               ORDER BY gpu_index, ts""",
            (self.hostname, ts),
        ).fetchall()
        return [_row_to_record(r) for r in rows]

    def delete_gpu_history_before(self, ts: float) -> int:
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM gpu_history WHERE hostname = ? AND ts < ?", (self.hostname, ts)
            )
            return cur.rowcount

    # ---- members: who may run tasks as themselves on which host -----------------------------

    def add_member(self, user: str, host: str, now: float) -> None:
        with self._tx() as conn:
            conn.execute("INSERT OR REPLACE INTO member (user, host, joined_at) VALUES (?, ?, ?)",
                         (user, host, now))

    def remove_member(self, user: str, host: Optional[str] = None) -> int:
        with self._tx() as conn:
            if host is None:
                return conn.execute("DELETE FROM member WHERE user = ?", (user,)).rowcount
            return conn.execute("DELETE FROM member WHERE user = ? AND host = ?",
                                (user, host)).rowcount

    def list_members(self) -> List[Tuple[str, str]]:
        return [(r["user"], r["host"]) for r in self._conn.execute(
            "SELECT user, host FROM member ORDER BY user, host")]

    # ---- prune log -----------------------------------------------------------------------

    def add_prune_log(self, entry: PruneLogEntry) -> None:
        with self._tx() as conn:
            conn.execute(
                """INSERT INTO prune_log (hostname, ts, gpu_index, pid, user, idle_minutes,
                       action) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (self.hostname, entry.ts, entry.gpu_index, entry.pid, entry.user,
                 entry.idle_minutes, entry.action.value),
            )

    def list_prune_log(self, limit: Optional[int] = None) -> List[PruneLogEntry]:
        sql = "SELECT * FROM prune_log WHERE hostname = ? ORDER BY prune_id DESC"
        params: List[Any] = [self.hostname]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._conn.execute(sql, params).fetchall()
        return [
            PruneLogEntry(r["hostname"], r["ts"], r["gpu_index"], r["pid"], r["user"],
                          r["idle_minutes"], PruneAction(r["action"]))
            for r in reversed(rows)
        ]


def _row_to_task(row: sqlite3.Row, run: Optional[TaskRun]) -> Task:
    env: Optional[Dict[str, str]] = json.loads(row["env_json"]) if row["env_json"] else None
    return Task(
        task_id=row["task_id"],
        hostname=row["hostname"],
        command=row["command"],
        args=json.loads(row["args_json"]),
        use_shell=bool(row["use_shell"]),
        cwd=row["cwd"],
        env=env,
        timeout=row["timeout_s"],
        stdout_path=row["stdout_path"],
        stderr_path=row["stderr_path"],
        num_gpus=row["num_gpus"],
        cancellable=bool(row["cancellable"]),
        retries=row["retries"],
        force=bool(row["force"]),
        gpu_ids=json.loads(row["gpu_ids_json"]),
        serial_group=row["serial_group"],
        submitted_by=row["submitted_by"],
        state=TaskState(row["state"]),
        attempt=row["attempt"],
        cancel_requested_at=row["cancel_requested_at"],
        cancel_requested_by=row["cancel_requested_by"],
        message=row["message"],
        submitted_at=row["submitted_at"],
        finished_at=row["finished_at"],
        updated_at=row["updated_at"],
        restarts=row["restarts"],
        resubmit_of=row["resubmit_of"],
        queue_key=row["queue_key"],
        mem_mib=row["mem_mib"],
        run_as=row["run_as"],
        stall_minutes=row["stall_minutes"] if "stall_minutes" in row.keys() else None,
        on_stall=(row["on_stall"] if "on_stall" in row.keys() else None) or "notify",
        run=run,
    )


def _row_to_run(row: sqlite3.Row) -> TaskRun:
    keys = set(row.keys())
    return TaskRun(
        run_id=row["run_id"],
        task_id=row["task_id"],
        attempt=row["attempt"],
        hostname=row["hostname"],
        status=RunStatus(row["status"]),
        gpus=json.loads(row["gpus_json"]),
        pid=row["pid"],
        pgid=row["pgid"],
        start_time=row["start_time"],
        end_time=row["end_time"],
        exit_code=row["exit_code"],
        signal=row["signal"],
        core_dumped=bool(row["core_dumped"]),
        term_sent_at=row["term_sent_at"],
        kill_sent_at=row["kill_sent_at"],
        kill_reason=KillReason(row["kill_reason"]) if row["kill_reason"] else None,
        oom_suspected=bool(row["oom_suspected"]),
        max_rss=row["max_rss"],
        user_cpu_s=row["user_cpu_s"],
        sys_cpu_s=row["sys_cpu_s"],
        stdout_path=row["stdout_path"],
        stderr_path=row["stderr_path"],
        stdout_size=row["stdout_size"],
        stderr_size=row["stderr_size"],
        stdout_tail=row["stdout_tail"] if "stdout_tail" in keys else None,
        stderr_tail=row["stderr_tail"] if "stderr_tail" in keys else None,
        message=row["message"],
        stall_noticed_at=row["stall_noticed_at"] if "stall_noticed_at" in keys else None,
    )


def _row_to_sample(row: sqlite3.Row) -> RunSample:
    return RunSample(**{f.name: row[f.name] for f in dataclasses.fields(RunSample)})


def _row_to_record(row: sqlite3.Row) -> GpuRecord:
    return GpuRecord(
        hostname=row["hostname"],
        gpu_index=row["gpu_index"],
        gpu_uuid=row["gpu_uuid"],
        ts=row["ts"],
        util_mean=row["util_mean"],
        util_max=row["util_max"],
        mem_used_mean=row["mem_used_mean"],
        mem_used_max=row["mem_used_max"],
        mem_total=row["mem_total"],
        processes=tuple(GpuProcess(p[0], p[1], p[2]) for p in json.loads(row["processes_json"])),
    )
