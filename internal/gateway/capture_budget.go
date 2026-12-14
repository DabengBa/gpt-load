package gateway

// CaptureBudgetReporter records first-rejection causes for health telemetry.
type CaptureBudgetReporter interface {
	RecordDroppedSession()
	RecordDroppedAttempt()
	RecordDroppedBudget()
	RecordDroppedQueueFull()
	RecordDroppedBodyLimit()
}

// captureSessionAdmission is the pre-session budget probe implemented by the
// runtime-backed factory. It prevents creating an async session when no bytes
// can be admitted; it holds no reservation because snapshot bytes are acquired
// separately when events are queued.
type captureSessionAdmission interface {
	CanStartSession() bool
}
