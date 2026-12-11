from __future__ import annotations

import logging
import typing as t

from pathlib import Path
from sqlmesh.core.model import SqlModel
from sqlmesh.core.model.cache import OptimizedQueryCache
from sqlmesh.core.snapshot.definition import Snapshot, SnapshotId
from sqlmesh.utils.cache import FileCache


logger = logging.getLogger(__name__)


class SnapshotCache:
    def __init__(self, path: Path):
        self._snapshot_cache: FileCache[Snapshot] = FileCache(path, prefix="snapshot")
        self._optimized_query_cache = OptimizedQueryCache(path)

    def get_or_load(
        self,
        snapshot_ids: t.Set[SnapshotId],
        loader: t.Callable[[t.Set[SnapshotId]], t.Collection[Snapshot]],
        *,
        load_optimized_queries: bool = True,
    ) -> t.Tuple[t.Dict[SnapshotId, Snapshot], t.Set[SnapshotId]]:
        """Fetches the target snapshots from cache or loads them using the provided loader on cache miss.

        Args:
            snapshot_ids: Target snapshot IDs to fetch.
            loader: The loader to load snapshot records that are missing in the cache.
            load_optimized_queries: Whether to prepare optimized queries for model snapshots. A
                model loads its optimized query on its first render rather than here.

        Returns:
            A tuple where the first value represents the fetched snapshots, and the second value is a set of
            snapshot IDs for which records were retrieved from the cache.

        """
        snapshots = {}
        cache_hits: t.Set[SnapshotId] = set()

        for s_id in snapshot_ids:
            snapshot = self._snapshot_cache.get(self._entry_name(s_id))
            if snapshot:
                snapshot.intervals = []
                snapshot.dev_intervals = []
                snapshots[s_id] = snapshot
                cache_hits.add(s_id)

        snapshot_ids_to_load = snapshot_ids - snapshots.keys()
        if snapshot_ids_to_load:
            loaded_snapshots = loader(snapshot_ids_to_load)
            for snapshot in loaded_snapshots:
                snapshots[snapshot.snapshot_id] = snapshot

        for snapshot in snapshots.values():
            self._update_node_hash_cache(snapshot)

            # Callers such as Context._snapshots replace most of these models with local ones
            # that already carry their optimized query, so it is only loaded when rendered.
            if load_optimized_queries and isinstance(snapshot.node, SqlModel):
                snapshot.node.defer_optimized_query(self._load_optimized_query)

            self.put(snapshot)

        return snapshots, cache_hits

    def put(self, snapshot: Snapshot) -> None:
        entry_name = self._entry_name(snapshot.snapshot_id)

        if self._snapshot_cache.exists(entry_name):
            return

        try:
            # full_depends_on is not preloaded: it would render the model, and so load its
            # optimized query. Models compute it on first use.
            self._snapshot_cache.put(entry_name, value=snapshot)
        except Exception:
            logger.exception("Failed to cache snapshot %s", snapshot.snapshot_id)

    def clear(self) -> None:
        self._snapshot_cache.clear()

    def _load_optimized_query(self, model: SqlModel) -> None:
        try:
            self._optimized_query_cache.with_optimized_query(model)
        except Exception:
            # The query may no longer render, e.g. when a Python function it uses was removed
            # locally; the render that triggered this load then reports the error itself.
            logger.exception("Failed to cache optimized query for model %s", model.name)

    @staticmethod
    def _entry_name(snapshot_id: SnapshotId) -> str:
        return f"{snapshot_id.name}_{snapshot_id.identifier}"

    @staticmethod
    def _update_node_hash_cache(snapshot: Snapshot) -> None:
        snapshot.node._data_hash = snapshot.fingerprint.data_hash
        snapshot.node._metadata_hash = snapshot.fingerprint.metadata_hash
