# third_party/bifrost-core

Pinned local fork of the Bifrost Go SDK used by gpt-load.

| fact | value |
|---|---|
| module path | `github.com/maximhq/bifrost/core` |
| upstream version | `v1.18.0` (`version` file contains `1.18.0`) |
| upstream source | `github.com/maximhq/bifrost`, tag `core/v1.18.0`, commit `057fb65161062dbdab73ebbd83bf9af702f6e0c9`, module cache `github.com/maximhq/bifrost/core@v1.18.0` |
| root wiring | `go.mod`: `require github.com/maximhq/bifrost/core v1.18.0` + `replace github.com/maximhq/bifrost/core => ./third_party/bifrost-core` |
| nested go.mod / go.sum | byte-identical to upstream v1.18.0; the root module repeats upstream's `github.com/mark3labs/mcp-go` replacement because dependency module replacements are not inherited |

## Why the fork exists

gpt-load must record the raw bytes of every real provider HTTP attempt (request
headers/body, response status/headers/body, termination) for the debug-capture
feature. Bifrost v1.18.0 exposes no request-scoped raw transport hook: `BifrostConfig`
/ `ProviderConfig` / `NetworkConfig` have no client or RoundTripper field, the
provider construction table is hardcoded, and the plugin hooks only see
structured requests/responses. A minimal local fork is the smallest maintainable
way to add a request-scoped observer without a global registry.

## Fork delta

No generated patch file is checked in; Git history and a three-way merge against
the pinned upstream module cache are the source of truth for fork changes.
Retained behavior deltas are summarized below.

### v1.18.0 upgrade

Merged the actual v1.17.0 fork with pristine v1.18.0. The bounded stream
drain observes reads only: wrapping the transport itself would hide its
deadline and close methods. The gateway's retry opt-out also covers the new
thinking-block fallback so a single attempt cannot silently send twice.

#### Post-v1.18.0 connection-stage delta (`6ce8aa2b`)

Modified `providers/utils/roundtripper.go` and `providers/utils/utils.go` (with
regression tests in `providers/utils/connectionstage_test.go` and
`providers/utils/connectionstage_attempt3_test.go`) to separate connection setup
from request and stream deadlines:

- When `hc.MaxConnWaitTimeout > 0` (on a `*contextTransport` host client),
  allocate per-host HTTP/1 `slots` (sized to `hc.MaxConns`, defaulting to
  `fasthttp.DefaultMaxConnsPerHost`) and queue in `contextTransport.enter`
  before `fasthttp.HostClient.AcquireConn` so pool waits honor context
  cancellation and first-token abort. Live streamed responses retain their slot
  until closed.
- Bound `AcquireConn` with `connectionBudget(ctx)` (`connectBudget = 10s`,
  clamped by any shorter remaining parent deadline) and bound fasthttp DNS/TCP
  dialing to `(0, connectBudget]` (sharing one deadline; `existingDialTimeout`
  also caps by positive `client.ReadTimeout`). Apply `connectBudget` via
  `context.WithTimeout` in `configureNetHTTPDialer` (covering both proxy and
  direct lookup+dial, after removing `net.Dialer.Timeout: 30s`) and set
  `proxyHandshakeTimeout = connectBudget`.
- For TLS host clients, zero `hc.WriteTimeout` in `ConfigureClient` and defer
  handshakes for non-reused `*tls.Conn` connections into `RoundTrip` under
  `startCancelWatcher` with a separate hardcoded 10s `HandshakeContext` timeout
  (clamped by any shorter parent context; no retry on error). Restore the saved
  `writeTimeout` for the request write deadline on all requests on that
  transport.
- In `client.DialTimeout`, guard pre-existing `client.Dial`/`DialTimeout`
  callbacks and post-`ConfigureDialer` `client.Dial` wrappers with a per-client
  128-slot `dialWorkers` channel (direct dials bypass it); worker wait and
  callback wait return `fasthttp.ErrTimeout` on expiry (timed-out callbacks hold
  their slot until return, closing late connections), and deadline/timeout
  errors normalize to `fasthttp.ErrTimeout`.

### v1.17.0 upgrade

Merged pristine v1.16.0, the actual fork (not the older exported patch) and
pristine v1.17.0. Dropped the local newline-only Gemini `responses.go` change.
The upstream Interactions bridge reuses the shared HTTP wrappers; its SSE
reader now also passes its context for raw capture. Upstream usage does not
replace the reported-usage snapshot required by GPT-Load billing. The reasoning
strip retry opt-out still bounds the number of provider calls, and the startup
event change still lets the no-retry stream deliver before upstream EOF. The new
advisor-tool alias pass runs before the retained Anthropic cache placement (the
upstream general injector is not equivalent), and the MCP progress context key
coexists with the local reasoning opt-out. The Gemini effort normalizer,
reasoning replay wire shape, thinking-token presence and OpenRouter model-list
filter remain required by existing GPT-Load consumers. Upstream Bedrock still
keeps its build-config helper private; the local export keeps the external
package tests buildable.

The Interactions context flag respects explicit `false` in addition to `true`;
GPT-Load uses this to keep existing Gemini and Vertex suppliers from switching
wire APIs due to newly recognized request parameters. Unset retains upstream
auto-selection for other Core consumers.

For the `gemini-interactions` channel, GPT-Load also sets
`BifrostContextKeyDisableInteractionsCreateRetry` on the SDK context for actual
Interactions creates. Both the SDK retry loop and its pooled fasthttp transport
honor that flag, so an EOF after the upstream read the POST body cannot replay
an unknown create. Reads, lifecycle requests and all legacy traffic keep the client's
existing retry policy. `BuildPassthroughURL` and the Gemini Interactions
collection URL unwrap a full `/v1beta/interactions...` path only when the base
URL already ends in `/v1beta`, so the default Gemini endpoint and a root/custom
base both reach exactly `/v1beta/interactions...`.

### v1.16.0 upgrade

The source was three-way merged from pristine v1.14.1, the actual local fork,
and pristine v1.16.0. The Soniox stream passes its context to the fork's raw
body observer, and new Bedrock tests use the fork's exported `InvokeBuildConfig`.
The merged context keys retain the local reasoning-strip retry opt-out alongside
the new upstream keys.

### v1.14.1 upgrade

The source was three-way merged from pristine v1.13.1, the actual local fork,
and pristine v1.14.1. Upstream additions and the observer, reported usage,
prompt-cache, and stream behavior are retained. The moved Bedrock build-config
test calls the fork's existing exported `InvokeBuildConfig`.

The fork's `DecompressStreamBody(ctx, resp)` observer signature also applies to
new upstream Azure speech, BytePlus and MiniMax stream call sites. GPT-Load sets
`schemas.BifrostContextKeyDisableReasoningStripRetry` on SDK contexts: this
prevents the new upstream encrypted-reasoning fail-soft retry from issuing an
extra rewritten provider request outside the gateway's retry budget. Other SDK
callers retain upstream's default behavior. The Gemini native effort-override
helper removes both `thinkingBudget` and `thinking_budget` when a Gemini 3+
level takes precedence; upstream raw budget conversion remains in place.

Anthropic's stream prompt-usage ledger releases at terminal conversion or via
its explicit consumer hook, with a later-stream sweep for cancelled contexts.
The adapter can abandon conversion before its producer finishes, so it does not
release the ledger prematurely; immediate cleanup on abandonment remains a
separate lifecycle verification concern.

The fork also normalizes Anthropic streaming reasoning items to match unary
Responses output. See [Reasoning History Replay](../../.docs/tech/reasoning-replay.md)
for the mapping, regression proof, and distinction from the earlier Chat fix.

Modified/added files:

| file | change |
|---|---|
| `providers/utils/http_observer.go` | **new**. `HTTPObserver` contract, optional `HTTPObserverTermination` and observation lifecycle extensions, untyped string context keys (`gpt-load.http-observer`, `gpt-load.http-attempt-id`, `gpt-load.http-observer-state`), per-attempt `httpObserverState` with exactly-once completion, raw body reader wrappers, termination classification, request-only net/http body wrapper (never completes the response state), and teardown completion (`completeIncomplete` / `completePending`) |
| `providers/utils/http_observer_test.go` | **new**. Fork-level tests: unary, SSE byte fidelity, truncated stream, release drain tail, no-response, observer-panic isolation, redirect-chain limitation, idle timeout, cancellation, net/http request/response/eof lifecycle, early-return cancel/deadline/idle completion, 512 KiB error-body boundary |
| `providers/gemini/gemini.go` | materialize the streamed **error** body through the observer before `resp.Body()` on the streaming chat-completion error branch (that branch previously drained the raw stream and bypassed the observer) |
| `providers/gemini/http_observer_stream_error_test.go` | **new**. Proves the gemini streaming error body is observed byte-for-byte and that the parsed provider error is unchanged |
| `providers/utils/utils.go` | instrument `MakeRequestWithContext`, `MakeRequestWithContextFollowRedirects`, `DoStreamingRequest`, `DoHTTPRequest`; `DecompressStreamBody` gained a `context.Context` parameter and wraps the raw stream; `ReleaseStreamingResponse` drains through the same observer and labels its v1.9.0 abandon paths (`ctx.Err()`, parked-after-finish); idle-timeout / cancellation mark the semantic termination |
| `providers/utils/largeresponse.go` | observe the raw stream in `MaterializeStreamErrorBody` / `FinalizeResponseWithLargeDetection` (v1.9.0 hoisted the stream setup, so the wrapper sits at the single read-path entry while teardown still targets the raw stream); `LargeResponseReader.Close` drains through the observer |
| `providers/utils/passthrough_stream.go` | observe `rawBodyStream` argument 1 only (close/idle teardown still targets the unwrapped stream) |
| `providers/utils/utils_test.go` | follow the `DecompressStreamBody` signature change (passes `nil` where no observer is used) |
| `providers/utils/streampoison_test.go` | same `DecompressStreamBody(ctx, resp)` signature follow for the v1.9.0 test |
| `providers/utils/fasthttpreplace_test.go` | v1.9.0 monorepo drift guard: skip `TestFasthttpVersionIsConsistentAcrossModules` when the core/framework/transports root is absent (vendored core-only tree); `repoRoot` refactored to a non-fatal `tryRepoRoot` |
| `providers/{anthropic,azure,cohere,elevenlabs,gemini,huggingface,mistral,openai,replicate,sarvam,vllm}/*.go` | mechanical `DecompressStreamBody(ctx, resp)` call-site update |

### v1.13.0 fork changes

The upgrade itself is a three-way merge of pristine v1.11.3, this fork, and
pristine v1.13.0. Beyond the observer delta above, the fork now owns these
behavior deltas:

| file | change |
|---|---|
| `bifrost.go` (`executeRequestWithRetries`) | startup-event holding is narrowed for OpenAI-family wires with no fallback, no retry budget left and no first-token deadline, so `created`/`in_progress` reach the client immediately; the Azure preamble check and the OpenAIModelFamily-on-other-hosts rule are unchanged, and `streamHoldsStartupEvents` keeps its upstream contract for every other wire |
| `bifrost.go` (`promptCacheResponsesRequest` / `prepareResponsesRequest`) | upstream's `InjectResponsesCacheBreakpointsSkipping` gained an Anthropic variant so the latest cacheable item stays the breakpoint while the injected MCP instructions message stays unmarked; both variants now run after namespace flattening and before `normalizeResponsesToolSchemas`, so explicit tool markers still suppress injection |
| `providers/utils/promptcache.go` | added `InjectLastResponsesCacheBreakpointSkipping`; `InjectLastResponsesCacheBreakpoint` delegates to it with `skip = -1` |
| `providers/utils/utils.go` (`SetupStreamCancellation`) | upstream's attempt-abort loop (`abortDone`) is kept and the fork's semantic termination label plus `completeIncomplete` moved into every close owner (first-token abort, request cancellation/deadline, teardown race) so a parser that returns early still leaves exactly one completion |
| `providers/utils/passthrough_stream.go` | the observer wrap moved into upstream's shared `streamPassthrough` loop, so `StreamPassthrough` (fasthttp) and `StreamPassthroughHTTP` (net/http) both satisfy it while close/idle teardown keeps targeting the unwrapped body |
| `providers/utils/largeresponse.go` | `WrapStreamingResponseBody` follows upstream's new `DecompressStreamBody(ctx, resp)` signature; the observer wrap remains inside `DecompressStreamBody` and in the `FinalizeResponseWithLargeDetection` read path |
| `providers/openai/utils.go`, `providers/gemini/utils.go` | the local exported `DefaultEffortControl` re-exports are removed: upstream v1.13.0 rewrote the OpenAI ladder to take the provider (`defaultEffortControl(provider, model)`) for `xhigh` handling, and the repository has no consumer of either export (`rg DefaultEffortControl` finds only these two definitions) |
| `providers/bedrock/bedrock.go` + its tests | upstream v1.13.0's `providers/bedrock` test package does not compile (`bedrock_test.go` is `package bedrock_test` but constructs the unexported `BedrockProvider`, which also makes `go vet ./...` fail): the merge target exports `InvokeBuildConfig` and the tests call it under its new name |

Superseded local code removed in this upgrade: the whole `prevCheckedPreamble`
wiring (v1.13.0 dropped the variable), the pre-flatten cache-injection call site
in `prepareResponsesRequest`, and the duplicated per-request net/http observer
setup that upstream's `DoHTTPRequest` attempt-abort wrapper replaced.

The observer is purely observational: it never replaces `resp.BodyStream()`,
never buffers the request body, and every callback is panic-recovered so a
broken observer cannot change a provider request's result, retry, cancellation
or error classification.

### Continuation fixes (raw-provider-capture_20260912T212852+0800, U002)

Three reviewer-confirmed high findings were fixed inside this fork:

1. The net/http **request** body wrapper records request bytes only; `Close` no
   longer completes the response state (net/http closes the request body before
   the response is consumed). Response completion belongs to the response body
   reader / transport error.
2. Every stream teardown owner (cancellation, deadline, idle timeout,
   `ReleaseStreamingResponse` skip, `LargeResponseReader.Close` skip) now emits
   the exactly-once incomplete termination for a parser that returned early and
   left no pending Read. Completion is observation-only: no extra close, drain,
   delay or cancellation change.
3. `MaterializeStreamErrorBody` keeps its 512 KiB parser cap but drains the
   remaining stream (decompressed layer and raw layer) to the real transport
   termination, so raw observation is never truncated and never misses EOF.

### Present-but-unreachable boundary (redirect helper)

`MakeRequestWithContextFollowRedirects` calls fasthttp `Client.DoRedirects`,
whose per-hop loop (`doRequestFollowRedirects`) is unexported inside the
fasthttp dependency. A Bifrost-only fork therefore cannot emit one event per
intermediate 3xx hop; only the initial request and the final response are
observable. This is pinned by `TestRedirectChainOnlyInitialAndFinalAreObservable`.

Per the gpt-load plan decision **R-B** (2026-09-12), this helper is recorded as
**present-but-unreachable**: both call sites (`GeminiProvider.VideoDownload` and
the `GeminiProvider.Passthrough` `:download` branch) are unreachable from the
current production route registry, so no production Provider attempt uses it.
No second fasthttp fork is added and redirect semantics are unchanged. The
per-hop gap is deliberately not claimed as covered; if a future route makes
either call site reachable, either the plan must narrow the matrix or a pinned
`third_party/fasthttp` fork with an additive per-hop hook must be added.

## Reported injected-turn usage snapshots

`schemas/reportedusage.go` publishes a deep-copied cumulative usage value in
the existing synchronized request context and returns independent copies to
readers. `injectedtools.go:runInjectedResponsesLoop` publishes at its existing
intermediate/final merges, before tool execution or the next provider call.
`injectedtoolstream.go:chainInjectedStream` publishes immediately after turn
processing and before terminal post-hooks/output delivery, including terminal
error billed usage. Snapshots replace rather than add cumulative values.

This makes already-reported billed evidence available to the adapter when
cancellation abandons the SDK result or terminal hooks are delayed. It does not
read mutable provider accumulation handles, change abandonment ownership, wait
for hooks, add a timer, or estimate unreported work. Tests in
`reportedusage_test.go`, `schemas/reportedusage_test.go`, and the adapter's
`billed_usage_snapshot_test.go` cover ownership, exact cumulative totals,
publication before tools/hooks, real unary/stream cancellation, delayed hooks,
and success/cancel races.

## Upstream sync procedure

1. Download both pristine versions if not already cached (module cache stays
   read-only; root `go.mod` replaces the module locally so `<old version>` is
   not fetched automatically):
   `go mod download github.com/maximhq/bifrost/core@<old version>` and
   `go mod download github.com/maximhq/bifrost/core@<new version>`. Both trees
   live under `$(go env GOMODCACHE)/github.com/maximhq/bifrost/core@<version>`.
2. Compare the currently documented upstream version from the module cache
   with the actual local tree, excluding `UPSTREAM.md`.
3. Three-way merge the old pristine version, the actual local tree, and the new
   pristine version. Review both conflicting and automatically merged overlaps.
   Retain required local behavior, adopt equivalent upstream fixes, and remove
   superseded local implementations. Do not overwrite the fork with a new tree.
4. Update the root `require`, `third_party/bifrost-core/version`, the metadata
   table and hardcoded version prose in this document, and reconcile nested
   `go.mod`/`go.sum` plus the root `go.mod` `replace github.com/mark3labs/mcp-go`
   entry against the new upstream `go.mod`. Run from the repository root so
   tests use the same module selection as production:
   - `go test -race github.com/maximhq/bifrost/core`
   - `go test -race github.com/maximhq/bifrost/core/providers/utils`
   - `go test -race ./internal/execution/bifrost/`
   - `go build ./...`
   Also run affected provider/schema tests and core dispatch regressions by
   their full `github.com/maximhq/bifrost/core/...` package paths. Root `./...`
   does not include tests in the nested module.

## Rollback

1. Delete `third_party/bifrost-core`.
2. Remove the `replace github.com/maximhq/bifrost/core => ./third_party/bifrost-core`
   line from the root `go.mod` (keep `replace github.com/mark3labs/mcp-go` if
   the target upstream version still requires it).
3. `go mod tidy` to restore the upstream `go.sum` entries.
4. `go build ./... && go test ./internal/execution/bifrost/` must pass, and
   `go list -m github.com/maximhq/bifrost/core` must resolve to the module cache.

Rollback also requires reconciling root dependency requirements with the selected
upstream version and the rest of the root module's MVS graph; do not discard
unrelated root dependency changes.

## Anthropic prompt-cache integration

GPT-Load opts Anthropic API runtimes into Bifrost prompt-cache injection. The fork
selects the latest cacheable Responses item only for Anthropic, including a
message-level marker on complete function-call outputs. Other providers retain
Bifrost's default first-block strategy. Explicit tool, input, and request markers
suppress injection; tool normalization precedes detection so embedded and
namespace tools participate. OpenAI prompt-cache keys are routing hints, not
Anthropic breakpoints. Injection copies the selected item per attempt.

On v1.13.0 the injected MCP instructions message is additionally kept unmarked:
`InjectLastResponsesCacheBreakpointSkipping` resolves the latest item against
the caller's transcript only, and `promptCacheResponsesRequest` runs after
namespace flattening so an explicit tool marker anywhere in the final tool list
still suppresses injection.

Regression coverage: `promptcachedispatch_test.go`,
`providers/utils/promptcache_test.go`, and GPT-Load's
`internal/execution/bifrost/anthropic_cache_egress_test.go` exercise isolation,
explicit markers, and two complete tool turns through unary/stream HTTP egress.

## Chat-to-Responses reasoning replay

The current conversion behavior, failure boundaries, and regression coverage
are owned by [Reasoning History Replay](../../.docs/tech/reasoning-replay.md).

The v1.11.3 upgrade uses a three-way merge from pristine v1.11.0 and the actual
local fork. Observer and stream recovery changes remain. Upstream's tool-output
cache injection replaces the equivalent local target/helper; GPT-Load's
Anthropic latest-item selection remains. The MCP test plugin adopts upstream's
tool-name modifier while retaining the local Go syntax adjustments. Automatic
overlaps in observer utilities, Anthropic usage, and cache tests were reviewed.

The v1.13.0 upgrade is another three-way merge, now from pristine v1.11.3 and
the actual local fork. Upstream extracted `streamHoldsStartupEvents`, which the
merge adopts; only the OpenAI-family holding rule below stays local.

Integration stream boundary: Azure keeps its preamble check. OpenAI checks the
preamble only when the existing request has SDK fallbacks or the current attempt
has SDK retry budget remaining. GPTLoad clears both, so created/in_progress is
delivered immediately and cancellation and HTTP 200 response.failed retain their
established response metadata. Explicit SDK fallback mocks still recover before
exposing failed-attempt startup events. No new recovery policy or flag is added.
An attempt with a first-token deadline also holds startup events, matching
upstream: only real output counts as that attempt's first token.
