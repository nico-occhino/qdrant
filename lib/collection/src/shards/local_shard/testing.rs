use segment::id_tracker::IdTracker;
use shard::segment_holder::FlushMode;

use crate::shards::local_shard::LocalShard;

impl LocalShard {
    // Testing helper: performs partial flush of the segments
    pub fn partial_flush(&self) {
        let segments = self.segments.read();

        for (_segment_id, segment) in segments.iter_original() {
            let segment = segment.read();
            segment.id_tracker.borrow().mapping_flusher()().unwrap();
        }
    }

    pub fn full_flush(&self) {
        let segments = self.segments.read();
        segments.flush_all(FlushMode::Sync, true).unwrap();
    }

    /// Test-only (A13 E-2, 2026-12-09): flush every segment and then run one pass of the update handler's own flush
    /// worker, which flushes the WAL, persists the clocks and acknowledges the WAL up to the flushed version. A shard
    /// reloaded after this replays nothing its segments already hold (a plain `full_flush` leaves the WAL
    /// unacknowledged, and a reload re-applies the operations since the last acknowledge).
    #[cfg(test)]
    pub async fn flush_and_ack_for_test(&self) {
        self.full_flush();
        let (segments, wal, wal_ack_pins, clocks, applied) = {
            let handler = self.update_handler.lock().await;
            (
                self.segments().clone(),
                self.wal.wal.clone(),
                handler.wal_ack_pins.clone(),
                handler.clocks.clone(),
                self.applied_seq_handler.clone(),
            )
        };
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || {
            crate::update_workers::UpdateWorkers::flush_worker_internal(segments, wal, wal_ack_pins, clocks, path, applied)
        })
        .await
        .unwrap();
    }
}
