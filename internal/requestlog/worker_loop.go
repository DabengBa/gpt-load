package requestlog

import (
	"context"
	"time"

	"gpt-load/internal/storage/models"
)

func (service *Service) runWorker(ctx context.Context, done chan<- struct{}) {
	defer close(done)

	for {
		select {
		case <-ctx.Done():
			service.dropUnattempted(nil)
			return
		case <-service.stopRequested:
			service.drain(ctx, nil)
			return
		case <-service.quotaWake:
			if !service.collectAndWrite(ctx, queuedEvent{}, false) {
				return
			}
		case event := <-service.queue:
			if !service.collectAndWrite(ctx, event, true) {
				return
			}
		}
	}
}

func (service *Service) collectAndWrite(ctx context.Context, first queuedEvent, hasFirst bool) bool {
	batch := make([]queuedEvent, 0, batchSize)
	if hasFirst {
		batch = append(batch, first)
	}
	timer := service.timerFactory(flushDelay)

	for len(batch) < batchSize {
		select {
		case <-ctx.Done():
			timer.Stop()
			service.dropUnattempted(batch)
			return false
		case <-service.stopRequested:
			timer.Stop()
			service.drain(ctx, batch)
			return false
		case event := <-service.queue:
			batch = append(batch, event)
		case <-service.quotaWake:
		case <-timer.C():
			_ = service.writeBatch(ctx, batch) // Checkpoint failures are recorded and retried by writeBatch.
			return true
		}
	}

	timer.Stop()
	if ctx.Err() != nil {
		service.dropUnattempted(batch)
		return false
	}
	_ = service.writeBatch(ctx, batch) // Checkpoint failures are recorded and retried by writeBatch.
	return true
}

func (service *Service) drain(ctx context.Context, batch []queuedEvent) {
	for {
		if ctx.Err() != nil {
			service.dropUnattempted(batch)
			return
		}
		if len(batch) == batchSize {
			_ = service.writeBatch(ctx, batch) // Checkpoint failures are recorded and retried by writeBatch.
			batch = nil
			continue
		}

		select {
		case event := <-service.queue:
			batch = append(batch, event)
		default:
			if len(batch) > 0 || service.accessQuota != nil {
				if err := service.writeBatch(ctx, batch); err != nil {
					service.recordFinalQuotaCheckpointFailure(err)
					return
				}
			}
			for service.accessQuota != nil && service.quotaWriter != nil &&
				len(service.accessQuota.DirtySnapshots(1)) > 0 {
				if ctx.Err() != nil {
					return
				}
				if err := service.flushAccessQuotaCheckpoints(ctx); err != nil {
					service.recordFinalQuotaCheckpointFailure(err)
					return
				}
			}
			return
		}
	}
}

func (service *Service) writeBatch(ctx context.Context, events []queuedEvent) error {
	rows := make([]models.RequestLog, 0, len(events))
	projectionFailures := 0
	for _, event := range events {
		row, err := mapEvent(service.redactor, event.Event)
		if err != nil {
			projectionFailures++
			continue
		}
		rows = append(rows, row)
	}
	if projectionFailures > 0 {
		service.recordPersistFailure("projection_failure", projectionFailures)
	}
	if len(rows) > 0 {
		started := time.Now()
		err := service.writer.WriteBatch(ctx, rows)
		batchDuration.Observe(time.Since(started).Seconds())
		if err != nil {
			service.recordPersistFailure("write_failure", len(rows))
		} else {
			service.persistedTotal.Add(uint64(len(rows)))
		}
	}
	err := service.flushAccessQuotaCheckpoints(ctx)
	return err
}

func (service *Service) flushAccessQuotaCheckpoints(ctx context.Context) error {
	if service == nil || service.accessQuota == nil || service.quotaWriter == nil {
		return nil
	}
	snapshots := service.accessQuota.DirtySnapshots(batchSize)
	if len(snapshots) == 0 {
		service.accessQuotaCheckpointDegraded.Store(false)
		return nil
	}
	if err := service.quotaWriter.WriteSnapshots(ctx, snapshots); err != nil {
		service.accessQuotaCheckpointDegraded.Store(true)
		service.recordAccessQuotaCheckpointFailure()
		service.wakeAccessQuotaCheckpoint()
		return err
	}
	for _, snapshot := range snapshots {
		service.accessQuota.Ack(
			snapshot.AccessKeyID,
			snapshot.RuleID,
			snapshot.RuleRevision,
			snapshot.SnapshotVersion,
		)
	}
	if len(service.accessQuota.DirtySnapshots(1)) > 0 {
		service.wakeAccessQuotaCheckpoint()
	} else {
		service.accessQuotaCheckpointDegraded.Store(false)
	}
	return nil
}

func (service *Service) recordPersistFailure(reason string, count int) {
	service.writeFailureTotal.Add(1)
	service.droppedPersistFailedTotal.Add(uint64(count))
	service.statsMu.Lock()
	service.lastWriteFailureAt = service.now().UTC()
	service.statsMu.Unlock()
	service.warn(reason, count)
}

func (service *Service) recordAccessQuotaCheckpointFailure() {
	service.accessQuotaCheckpointWriteFailureTotal.Add(1)
	service.statsMu.Lock()
	service.lastAccessQuotaCheckpointWriteFailureAt = service.now().UTC()
	service.statsMu.Unlock()
	service.warn("access_quota_checkpoint_write_failure", 0)
}

func (service *Service) dropUnattempted(batch []queuedEvent) {
	dropped := uint64(len(batch))
	for {
		select {
		case <-service.queue:
			dropped++
		default:
			service.droppedShutdownTotal.Add(dropped)
			return
		}
	}
}
