package gateway

import (
	"strconv"

	"github.com/gin-gonic/gin"
)

func (handler *Handler) completeAdmissionRejection(
	ginContext *gin.Context,
	recorder *requestRecorder,
	rejection *admissionRejection,
) {
	if rejection.affinity != nil {
		recorder.setAffinityKey(rejection.affinity.displayKey)
		recorder.setAffinityObservations(rejection.affinity.source, rejection.affinity.state)
	}
	for name, values := range rejection.headers {
		for _, value := range values {
			ginContext.Writer.Header().Set(name, value)
		}
	}
	if rejection.retryAfter != nil {
		ginContext.Writer.Header().Set("Retry-After", strconv.Itoa(*rejection.retryAfter))
	}
	if rejection.quotaDecision != nil {
		handler.completeAccessQuotaReason(ginContext, recorder, *rejection.quotaDecision)
		return
	}
	handler.completeReason(ginContext, recorder, rejection.reason)
}
