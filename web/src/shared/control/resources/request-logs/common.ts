import { InvalidResponseError } from '@shared/http/errors'
import {
  assertNoSecretLikeFields,
  projectEnum,
  projectFiniteNumber,
  projectSafeInteger,
  projectString,
} from '../projector'
import type { RequestLogFeedbackDto } from './contracts'
import { feedbackReasons, feedbackStatuses, requestIDPattern } from './validation'

export function invalidResponse(): never {
  throw new InvalidResponseError()
}

export function projectNonBlankString(value: unknown): string {
  const result = projectString(value)
  if (result.trim().length === 0) invalidResponse()
  return result
}

export function projectRequestID(value: unknown): string {
  const result = projectString(value)
  if (!requestIDPattern.test(result)) invalidResponse()
  return result
}

export function projectRequestLogFeedback(record: Record<string, unknown>): RequestLogFeedbackDto {
  return {
    feedback_status:
      record.feedback_status === null
        ? null
        : projectEnum(record.feedback_status, feedbackStatuses),
    feedback_reason:
      record.feedback_reason === null ? null : projectEnum(record.feedback_reason, feedbackReasons),
    provider_first_response_ms:
      record.provider_first_response_ms === null
        ? null
        : projectSafeInteger(record.provider_first_response_ms, { minimum: 0 }),
    provider_tokens_per_second:
      record.provider_tokens_per_second === null
        ? null
        : projectFiniteNumber(record.provider_tokens_per_second, { minimum: 0 }),
  }
}

export { assertNoSecretLikeFields }
