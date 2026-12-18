"""Occupancy trends from the history: free slots over time and busy hours of the day.

Works on the rows produced by app.history_rows() (header first; any iterable), so
it never touches the history file itself. Each processed frame's rows are written
together, so a frame is a run of consecutive rows with the same timestamp, source
and frame offset; its counts use the logged `status`, which is what the dashboard
showed (smoothed for videos and live sources).

Ranges end at the most recent reading, not at "now", so recorded footage from
another day still charts.

FrameCounts keeps the frames' counts as rows arrive, so the dashboard can add only
what was appended to the history since its last request (decided 2026-12-18): a
day of live readings is half a million rows, and parsing them all again on every
refresh took seconds. summarize() is the one-pass form of the same code.
"""

from __future__ import annotations

from bisect import bisect_right
from datetime import datetime, timedelta, timezone
from operator import itemgetter
from typing import Any, Iterable

RANGES = {
    "24h": (timedelta(hours=24), timedelta(minutes=5)),  # span, bucket size
    "7d": (timedelta(days=7), timedelta(hours=1)),
}
PROFILE_SPAN = timedelta(days=30)  # how much history the hour-of-day profile uses
PEAK_HOURS = 3
_COLUMNS = ("timestamp", "slot_id", "status", "source", "frame_time_s")


def _parse_time(timestamp: str) -> datetime | None:
    try:
        at = datetime.fromisoformat(timestamp)
    except ValueError:
        return None
    return at if at.tzinfo is not None else at.replace(tzinfo=timezone.utc)


class FrameCounts:
    """Each processed frame's slot counts, built from history rows as they arrive.

    Rows can come in chunks; a frame whose rows straddle two chunks (a row still
    being written) is completed by the next one. A new frame starts where the
    timestamp, source or offset changes, or where a slot id repeats: two frames can
    share all three (timestamps are to the second), and must not count as one frame
    with twice the slots. Frames older than PROFILE_SPAN before the latest reading
    can't appear in any chart, since the latest reading only moves forward, so they
    are dropped: about 5 MB per day of readings every 2 s, so at most about 150 MB.
    Not thread-safe; app.HistoryTrends holds a lock around it.
    """

    def __init__(self, local_tz=None) -> None:
        self.local_tz = local_tz  # the hour-of-day profile's time zone (None: this machine's)
        self._columns: tuple[int, ...] | None = None  # positions of _COLUMNS, from the header row
        # Completed frames as (time as a timestamp, free, occupied, unknown, local hour),
        # oldest first once sorted; those before _head have been dropped.
        self._frames: list[tuple[float, int, int, int, int]] = []
        self._head = 0
        self._unsorted = False  # a frame older than the one before it arrived (recorded footage)
        self._end: datetime | None = None  # the latest completed frame's time
        # Hour-of-day profile of the kept frames, with exact integer sums: for each local
        # hour, {slots in the frame: [frames, occupied slots]}.
        self._hours: list[dict[int, list[int]]] = [{} for _ in range(24)]
        # The last frame, which may still gain rows: ((timestamp, source, offset), slot ids, [free, occupied, unknown]).
        self._open: tuple[tuple[str, str, str], set[str], list[int]] | None = None
        self._version = 0  # changes whenever rows are added
        self._summaries: dict[str, tuple[int, dict[str, Any]]] = {}

    def add_rows(self, rows: Iterable[list[str]]) -> None:
        """Add history rows in file order; the first row ever added is the header."""
        rows = iter(rows)
        if self._columns is None:
            header = next(rows, None)
            if header is None:
                return
            self._columns = tuple(header.index(name) for name in _COLUMNS)
        timestamp_at, slot_at, status_at, source_at, offset_at = self._columns
        current = self._open
        for row in rows:
            key = (row[timestamp_at], row[source_at], row[offset_at])
            if current is None or key != current[0] or row[slot_at] in current[1]:
                if current is not None:
                    self._close(current)
                current = (key, set(), [0, 0, 0])
            current[1].add(row[slot_at])
            status = row[status_at]
            current[2][0 if status == "vacant" else 1 if status == "occupied" else 2] += 1
            self._version += 1
        self._open = current

    def _close(self, frame: tuple[tuple[str, str, str], set[str], list[int]]) -> None:
        at = _parse_time(frame[0][0])
        if at is None or (self._end is not None and at <= self._end - PROFILE_SPAN):
            return  # an unreadable time, or too old to show in any chart
        free, occupied, unknown = frame[2]
        stamp = at.timestamp()
        if self._frames and stamp < self._frames[-1][0]:
            self._unsorted = True
        hour = at.astimezone(self.local_tz).hour
        self._frames.append((stamp, free, occupied, unknown, hour))
        self._count_hour(hour, free + occupied + unknown, occupied, 1)
        if self._end is None or at > self._end:
            self._end = at

    def _count_hour(self, hour: int, total: int, occupied: int, sign: int) -> None:
        if not total:
            return
        entry = self._hours[hour].setdefault(total, [0, 0])
        entry[0] += sign
        entry[1] += sign * occupied
        if not entry[0]:
            del self._hours[hour][total]

    def _drop_before(self, end: datetime) -> None:
        """Put the frames in time order and drop those at or before end - PROFILE_SPAN."""
        frames = self._frames
        if self._unsorted:
            del frames[: self._head]
            self._head = 0
            frames.sort(key=itemgetter(0))  # stable, and fast on nearly sorted data
            self._unsorted = False
        cutoff = (end - PROFILE_SPAN).timestamp()
        while self._head < len(frames) and frames[self._head][0] <= cutoff:
            _, free, occupied, unknown, hour = frames[self._head]
            self._count_hour(hour, free + occupied + unknown, occupied, -1)
            self._head += 1
        if self._head > 1024 and 2 * self._head > len(frames):
            del frames[: self._head]
            self._head = 0

    def summary(self, range_key: str = "24h") -> dict[str, Any]:
        """Bucketed series for the range and an hour-of-day profile (local time)."""
        cached = self._summaries.get(range_key)
        if cached is not None and cached[0] == self._version:
            return cached[1]
        result = self._summarize(range_key)
        self._summaries[range_key] = (self._version, result)
        return result

    def _summarize(self, range_key: str) -> dict[str, Any]:
        span, bucket = RANGES[range_key]
        # The last frame is counted as it stands, without closing it: more of its rows may come.
        latest = None
        if self._open is not None and (at := _parse_time(self._open[0][0])) is not None:
            latest = (at, *self._open[2])
        end = self._end
        if latest is not None and (end is None or latest[0] > end):
            end = latest[0]
        if end is None:
            return {"range": range_key, "start": None, "end": None, "bucket_s": int(bucket.total_seconds()), "series": [], "hours": [], "peak_hours": [], "frames": 0}
        self._drop_before(end)
        if latest is not None and latest[0] <= end - PROFILE_SPAN:
            latest = None  # old footage processed after newer readings: in no chart

        start = end - span
        start_stamp, bucket_s = start.timestamp(), bucket.total_seconds()
        count = int(span / bucket)
        frames = [0] * count
        free_sum = [0] * count
        unknown_sum = [0] * count
        free_min: list[int | None] = [None] * count
        total_max = [0] * count

        def add(stamp: float, free: int, occupied: int, unknown: int) -> None:
            # The latest reading sits exactly at `end`: keep it in the last bucket.
            position = min(count - 1, int((stamp - start_stamp) // bucket_s))
            frames[position] += 1
            free_sum[position] += free
            unknown_sum[position] += unknown
            lowest = free_min[position]
            free_min[position] = free if lowest is None else min(lowest, free)
            total_max[position] = max(total_max[position], free + occupied + unknown)

        kept = self._frames
        first = bisect_right(kept, start_stamp, lo=self._head, key=itemgetter(0))
        for index in range(first, len(kept)):
            stamp, free, occupied, unknown, _ = kept[index]
            add(stamp, free, occupied, unknown)
        if latest is not None and latest[0] > start:
            add(latest[0].timestamp(), *latest[1:])

        series = []
        for position in range(count):
            point: dict[str, Any] = {"t": (start + bucket * position).isoformat(timespec="seconds")}
            n = frames[position]
            if n:
                point.update(
                    free=round(free_sum[position] / n, 2),
                    free_min=free_min[position],
                    unknown=round(unknown_sum[position] / n, 2),
                    total=total_max[position],
                    frames=n,
                )
            else:
                point.update(free=None, free_min=None, unknown=None, total=None, frames=0)
            series.append(point)

        latest_hour = latest[0].astimezone(self.local_tz).hour if latest is not None and sum(latest[1:]) else None
        hours = []
        for hour, totals in enumerate(self._hours):
            n = sum(entry[0] for entry in totals.values())
            # The mean of each frame's occupied share: sum over frame sizes of occupied / size.
            share = sum(occupied / total for total, (_, occupied) in totals.items())
            if hour == latest_hour:
                n, share = n + 1, share + latest[2] / sum(latest[1:])
            hours.append({"hour": hour, "occupancy": round(share / n, 3) if n else None, "frames": n})
        measured = [hour for hour in hours if hour["occupancy"] is not None]
        peaks = sorted(measured, key=lambda hour: hour["occupancy"], reverse=True)[:PEAK_HOURS]
        return {
            "range": range_key,
            "start": start.isoformat(timespec="seconds"),
            "end": end.isoformat(timespec="seconds"),
            "bucket_s": int(bucket.total_seconds()),
            "series": series,
            "hours": hours,
            "peak_hours": [hour["hour"] for hour in peaks],
            "frames": sum(frames),
            "profile_frames": sum(hour["frames"] for hour in hours),
        }


def summarize(rows: Iterable[list[str]], range_key: str = "24h", local_tz=None) -> dict[str, Any]:
    """Bucketed series for the range and an hour-of-day profile (local time), from
    history rows read in one pass (header first)."""
    counts = FrameCounts(local_tz)
    counts.add_rows(rows)
    return counts.summary(range_key)
