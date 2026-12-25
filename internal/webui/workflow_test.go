package webui

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

func TestDependencyVulnerabilityMonitoringIsDelegatedToDependabot(t *testing.T) {
	content := localCheckCommands(t)
	for _, forbidden := range []string{"pnpm --dir web audit", "govulncheck"} {
		if strings.Contains(content, forbidden) {
			t.Fatalf("make check duplicates Dependabot monitoring: %s", forbidden)
		}
	}
	dependabot := readRepositoryFile(t, ".github/dependabot.yml")
	for _, required := range []string{
		"- package-ecosystem: npm\n    directory: /web",
		"- package-ecosystem: gomod\n    directory: /",
	} {
		if !strings.Contains(dependabot, required) {
			t.Fatalf("Dependabot configuration does not contain %q", required)
		}
	}
	if strings.Contains(dependabot, "third_party/cpaembedded") {
		t.Fatal("Dependabot still tracks the removed CPA embedded module")
	}
}

func TestReleasePublicationStateClassifiesFreshConsistentConflictAndPartial(t *testing.T) {
	script := filepath.Join("..", "..", ".github", "scripts", "release-publication-state.sh")
	expectedSHA := "0123456789abcdef0123456789abcdef01234567"
	base := map[string]string{
		"RELEASE_EXPECTED_SHA":       expectedSHA,
		"RELEASE_GITHUB_STATE":       "absent",
		"RELEASE_GITHUB_TARGET_SHA":  "",
		"RELEASE_GITHUB_ASSETS":      "absent",
		"RELEASE_GHCR_STATE":         "absent",
		"RELEASE_GHCR_DIGEST":        "absent",
		"RELEASE_GHCR_REVISION":      "",
		"RELEASE_DOCKERHUB_STATE":    "absent",
		"RELEASE_DOCKERHUB_DIGEST":   "absent",
		"RELEASE_DOCKERHUB_REVISION": "",
	}
	clone := func(overrides map[string]string) map[string]string {
		values := make(map[string]string, len(base))
		for key, value := range base {
			values[key] = value
		}
		for key, value := range overrides {
			values[key] = value
		}
		return values
	}
	run := func(t *testing.T, values map[string]string) (string, error) {
		t.Helper()
		command := exec.Command("bash", script)
		command.Env = []string{"PATH=" + os.Getenv("PATH")}
		for key, value := range values {
			command.Env = append(command.Env, key+"="+value)
		}
		output, err := command.CombinedOutput()
		return string(output), err
	}
	allPresent := map[string]string{
		"RELEASE_GITHUB_STATE":       "present",
		"RELEASE_GITHUB_TARGET_SHA":  expectedSHA,
		"RELEASE_GITHUB_ASSETS":      "match",
		"RELEASE_GHCR_STATE":         "present",
		"RELEASE_GHCR_DIGEST":        "sha256:aaaaaaaa",
		"RELEASE_GHCR_REVISION":      expectedSHA,
		"RELEASE_DOCKERHUB_STATE":    "present",
		"RELEASE_DOCKERHUB_DIGEST":   "sha256:aaaaaaaa",
		"RELEASE_DOCKERHUB_REVISION": expectedSHA,
	}
	present := func(overrides map[string]string) map[string]string {
		values := clone(allPresent)
		for key, value := range overrides {
			values[key] = value
		}
		return values
	}

	for _, test := range []struct {
		name   string
		values map[string]string
		want   string
	}{
		{
			name:   "fresh",
			values: clone(nil),
			want:   "publication_state=fresh\nwrite_mode=publish\n",
		},
		{
			name:   "consistent",
			values: present(nil),
			want:   "publication_state=consistent\nwrite_mode=verify\n",
		},
		{
			name: "conflict/GitHub target",
			values: present(map[string]string{
				"RELEASE_GITHUB_TARGET_SHA": "fedcba9876543210fedcba9876543210fedcba98",
			}),
			want: "publication_state=conflict\nwrite_mode=blocked\n",
		},
		{
			name: "conflict/GitHub assets or checksum",
			values: present(map[string]string{
				"RELEASE_GITHUB_ASSETS": "mismatch",
			}),
			want: "publication_state=conflict\nwrite_mode=blocked\n",
		},
		{
			name: "conflict/GHCR revision",
			values: present(map[string]string{
				"RELEASE_GHCR_REVISION": "fedcba9876543210fedcba9876543210fedcba98",
			}),
			want: "publication_state=conflict\nwrite_mode=blocked\n",
		},
		{
			name: "conflict/Docker Hub revision",
			values: present(map[string]string{
				"RELEASE_DOCKERHUB_REVISION": "fedcba9876543210fedcba9876543210fedcba98",
			}),
			want: "publication_state=conflict\nwrite_mode=blocked\n",
		},
		{
			name: "conflict/registry digest",
			values: present(map[string]string{
				"RELEASE_DOCKERHUB_DIGEST": "sha256:bbbbbbbb",
			}),
			want: "publication_state=conflict\nwrite_mode=blocked\n",
		},
		{
			name: "partial",
			values: clone(map[string]string{
				"RELEASE_GITHUB_STATE":      "present",
				"RELEASE_GITHUB_TARGET_SHA": expectedSHA,
				"RELEASE_GITHUB_ASSETS":     "match",
			}),
			want: "publication_state=partial\nwrite_mode=blocked\n",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			output, err := run(t, test.values)
			if err != nil {
				t.Fatalf("classifier rejected legal state: %v\n%s", err, output)
			}
			if output != test.want {
				t.Fatalf("classifier output = %q, want %q", output, test.want)
			}
		})
	}

	for _, test := range []struct {
		name   string
		values map[string]string
	}{
		{
			name:   "missing expected sha",
			values: map[string]string{},
		},
		{
			name: "invalid state enum",
			values: clone(map[string]string{
				"RELEASE_GHCR_STATE": "unknown",
			}),
		},
		{
			name: "absent channel with digest",
			values: clone(map[string]string{
				"RELEASE_GHCR_DIGEST": "sha256:aaaaaaaa",
			}),
		},
		{
			name: "present channel without revision",
			values: clone(map[string]string{
				"RELEASE_GHCR_STATE":  "present",
				"RELEASE_GHCR_DIGEST": "sha256:aaaaaaaa",
			}),
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			output, err := run(t, test.values)
			if err == nil {
				t.Fatalf("classifier accepted invalid input:\n%s", output)
			}
		})
	}
}

func TestReleaseAssetsUseTrustedChecksums(t *testing.T) {
	// 行为验证：远端资产即使与它自带的 SHA256SUMS 完全自洽，只要与当前 run 的
	// 可信副本不一致就必须被拒绝——远端那份校验和永远不会被执行。
	repositoryRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("resolve repository root: %v", err)
	}
	verifier := filepath.Join(
		repositoryRoot, ".github", "scripts", "release-verify-assets.sh",
	)
	var assets []string
	for _, line := range strings.Split(
		readRepositoryFile(t, ".github/release-assets.txt"), "\n",
	) {
		if name := strings.TrimSpace(line); name != "" && name != "SHA256SUMS" {
			assets = append(assets, name)
		}
	}
	if len(assets) == 0 {
		t.Fatal("release asset manifest is empty")
	}

	build := func(directory string, replacements map[string]string) {
		t.Helper()
		if err := os.MkdirAll(directory, 0o700); err != nil {
			t.Fatalf("create asset directory: %v", err)
		}
		checksums := &strings.Builder{}
		for _, name := range assets {
			body := "payload-" + name
			if replacement, ok := replacements[name]; ok {
				body = replacement
			}
			path := filepath.Join(directory, name)
			if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
				t.Fatalf("write asset: %v", err)
			}
			fmt.Fprintf(checksums, "%x  %s\n", sha256.Sum256([]byte(body)), name)
		}
		path := filepath.Join(directory, "SHA256SUMS")
		if err := os.WriteFile(path, []byte(checksums.String()), 0o600); err != nil {
			t.Fatalf("write checksums: %v", err)
		}
	}

	workspace := t.TempDir()
	trusted := filepath.Join(workspace, "current-run")
	build(trusted, nil)
	forged := filepath.Join(workspace, "forged")
	build(forged, map[string]string{"gpt-load-linux-amd64": "malicious"})

	verify := func(directory string) error {
		command := exec.Command(
			verifier, directory, filepath.Join(trusted, "SHA256SUMS"),
		)
		command.Dir = repositoryRoot
		return command.Run()
	}
	if err := verify(trusted); err != nil {
		t.Fatalf("verifier rejected assets matching the current run: %v", err)
	}
	if err := verify(forged); err == nil {
		t.Fatal("verifier accepted self-consistent forged assets over the trusted checksum")
	}
}

func TestReleaseVerifierKeepsUntrustedImageRevisionInsideJQComparison(t *testing.T) {
	revisionVerifier := readRepositoryFile(
		t, ".github/scripts/release-verify-image-revision.sh",
	)
	expectedSHA := "0123456789abcdef0123456789abcdef01234567"
	validation := markedScript(
		t, revisionVerifier, "release-image-revision-validation",
	)
	scriptPath := filepath.Join(t.TempDir(), "validate-image-revision.sh")
	script := "#!/usr/bin/env bash\nset -euo pipefail\n" +
		"expected=" + expectedSHA + "\n" +
		"inspection=\"${RELEASE_TEST_INSPECTION}\"\n" +
		validation +
		"printf '%s\\n' \"${revision}\"\n"
	if err := os.WriteFile(scriptPath, []byte(script), 0o700); err != nil {
		t.Fatalf("write image revision validation script: %v", err)
	}
	inspection := func(amd64, arm64 any) string {
		value := map[string]any{
			"image": map[string]any{
				"linux/amd64": map[string]any{
					"config": map[string]any{
						"Labels": map[string]any{
							"org.opencontainers.image.revision": amd64,
						},
					},
				},
				"linux/arm64": map[string]any{
					"config": map[string]any{
						"Labels": map[string]any{
							"org.opencontainers.image.revision": arm64,
						},
					},
				},
			},
		}
		encoded, err := json.Marshal(value)
		if err != nil {
			t.Fatalf("marshal image inspection: %v", err)
		}
		return string(encoded)
	}
	for _, test := range []struct {
		name       string
		inspection string
		want       string
	}{
		{
			name:       "exact",
			inspection: inspection(expectedSHA, expectedSHA),
			want:       expectedSHA,
		},
		{
			name:       "newline",
			inspection: inspection(expectedSHA+"\ninjected", expectedSHA),
			want:       "mismatch",
		},
		{
			name:       "pipe",
			inspection: inspection(expectedSHA+"|injected", expectedSHA),
			want:       "mismatch",
		},
		{
			name:       "NUL",
			inspection: inspection(expectedSHA+"\x00injected", expectedSHA),
			want:       "mismatch",
		},
		{
			name:       "unequal",
			inspection: inspection("other", expectedSHA),
			want:       "mismatch",
		},
		{
			name:       "missing",
			inspection: `{}`,
			want:       "mismatch",
		},
		{
			name:       "non-string",
			inspection: inspection(123, expectedSHA),
			want:       "mismatch",
		},
		{
			name:       "malformed",
			inspection: `{`,
			want:       "mismatch",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			command := exec.Command("bash", scriptPath)
			command.Env = []string{
				"PATH=" + os.Getenv("PATH"),
				"RELEASE_TEST_INSPECTION=" + test.inspection,
			}
			output, err := command.Output()
			if err != nil {
				t.Fatalf("image revision validation failed: %v", err)
			}
			if got := strings.TrimSpace(string(output)); got != test.want {
				t.Fatalf("revision = %q, want %q", got, test.want)
			}
		})
	}

	// 进入 shell 的只能是受信的 ${expected} 或字面量 mismatch；
	// 实际读到的标签只允许直接写入 stderr，绝不赋给变量或送上 stdout。
	for _, assignment := range regexp.MustCompile(`\brevision=\S*`).
		FindAllString(revisionVerifier, -1) {
		switch assignment {
		case "revision=mismatch", `revision="${expected}"`:
		default:
			t.Fatalf("revision verifier assigns an untrusted value: %s", assignment)
		}
	}
}

func TestReleaseImageVersionAcceptsOnlyMatchingStrictSemverLabels(t *testing.T) {
	script := filepath.Join("..", "..", ".github", "scripts", "release-image-version.sh")
	fakeBin := t.TempDir()
	fakeDocker := filepath.Join(fakeBin, "docker")
	if err := os.WriteFile(
		fakeDocker,
		[]byte("#!/usr/bin/env sh\nprintf '%s' \"${RELEASE_TEST_INSPECTION}\"\n"),
		0o700,
	); err != nil {
		t.Fatalf("write fake docker: %v", err)
	}
	inspection := func(amd64, arm64 any) string {
		value := map[string]any{
			"image": map[string]any{
				"linux/amd64": map[string]any{
					"config": map[string]any{"Labels": map[string]any{
						"org.opencontainers.image.version": amd64,
					}},
				},
				"linux/arm64": map[string]any{
					"config": map[string]any{"Labels": map[string]any{
						"org.opencontainers.image.version": arm64,
					}},
				},
			},
		}
		encoded, err := json.Marshal(value)
		if err != nil {
			t.Fatalf("marshal image inspection: %v", err)
		}
		return string(encoded)
	}

	for _, test := range []struct {
		name       string
		inspection string
		want       string
		wantErr    bool
	}{
		{name: "prefixed", inspection: inspection("v2.0.0-beta.25", "v2.0.0-beta.25"), want: "v2.0.0-beta.25"},
		{name: "unprefixed", inspection: inspection("2.1.0", "2.1.0"), want: "2.1.0"},
		{name: "different architectures", inspection: inspection("v2.0.0", "v2.0.1"), wantErr: true},
		{name: "invalid semver", inspection: inspection("v2.01.0", "v2.01.0"), wantErr: true},
		{name: "shell payload", inspection: inspection("$(touch pwned)", "$(touch pwned)"), wantErr: true},
		{name: "missing", inspection: `{}`, wantErr: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			command := exec.Command("bash", script, "example.test/gpt-load:2")
			command.Env = []string{
				"PATH=" + fakeBin + string(os.PathListSeparator) + os.Getenv("PATH"),
				"RELEASE_TEST_INSPECTION=" + test.inspection,
			}
			output, err := command.CombinedOutput()
			if (err != nil) != test.wantErr {
				t.Fatalf("version inspection error = %v, want error %t\n%s", err, test.wantErr, output)
			}
			if !test.wantErr && strings.TrimSpace(string(output)) != test.want {
				t.Fatalf("version = %q, want %q", output, test.want)
			}
		})
	}
}

func TestReleasePromotionUsesVerifiedDigestsAndVersionedChannels(t *testing.T) {
	promotion := readRepositoryFile(
		t, ".github/scripts/release-promote-image-channels.sh",
	)
	for _, required := range []string{
		`promote_channel "${image_beta}" "${promote_beta}"`,
		`promote_channel "${image_major}" "${promote_major}"`,
		"release-compare-semver.py",
		`source="${repository}@${expected_digest}"`,
		"docker buildx imagetools create",
		`test "${promoted_digest}" = "${expected_digest}"`,
		"ghcr.io/dabengba/gpt-load:latest",
		"dabengba/gpt-load:latest",
	} {
		if !strings.Contains(promotion, required) {
			t.Fatalf("promotion script missing %q", required)
		}
	}
	for _, forbidden := range []string{"v2beta", "image_minor", `:${GITHUB_REF_NAME}`} {
		if strings.Contains(promotion, forbidden) {
			t.Fatalf("image channel promotion contains retired contract %q:\n%s", forbidden, promotion)
		}
	}
}

func TestCommunityTemplatesCaptureVersionCompatibilityAndSecretSafety(t *testing.T) {
	bug := readRepositoryFile(t, ".github/ISSUE_TEMPLATE/bug_report.md")
	for _, required := range []string{
		"当前主版本线的最新补丁版本",
		"GPT-Load 版本",
		"1.x 或 2.x",
		"部署方式",
		"操作系统与架构",
		"数据库",
		"客户端协议",
		"实际结果及脱敏日志",
		"AUTH_KEY",
		"ENCRYPTION_KEY",
		"AccessKey",
	} {
		if !strings.Contains(bug, required) {
			t.Fatalf("bug report template does not contain %q", required)
		}
	}

	feature := readRepositoryFile(t, ".github/ISSUE_TEMPLATE/feature_request.md")
	for _, required := range []string{
		"当前主版本线的最新补丁版本",
		"目标版本线",
		"1.x 维护线或 2.x",
		"应用场景",
		"兼容性、数据与安全影响",
		"不要提交任何凭据或令牌",
	} {
		if !strings.Contains(feature, required) {
			t.Fatalf("feature request template does not contain %q", required)
		}
	}

	pullRequest := readRepositoryFile(t, ".github/pull_request_template.md")
	for _, heading := range []string{
		"### 关联 Issue / Related Issue",
		"### 变更内容 / Change Content",
		"### 自查清单 / Checklist",
	} {
		if count := strings.Count(pullRequest, heading); count != 1 {
			t.Fatalf("pull request template contains heading %q %d times, want once", heading, count)
		}
	}
	for _, required := range []string{
		"make check",
		"未包含无关改动",
		"敏感信息",
		"兼容性或数据迁移",
	} {
		if !strings.Contains(pullRequest, required) {
			t.Fatalf("pull request template does not contain %q", required)
		}
	}
}

func TestReleaseNativeSmokeVerifiesBinaryAndGeneratedKeys(t *testing.T) {
	nativeImplementation := readRepositoryFile(t, ".github/scripts/release-native-smoke.sh")
	for _, required := range []string{
		"sha256sum",
		"auth.key",
		"encryption.key",
		"Idempotency-Key",
		"uuid.uuid4()",
		"stat -c '%a'",
	} {
		if !strings.Contains(nativeImplementation, required) {
			t.Fatalf("Linux native smoke does not contain %q", required)
		}
	}
	for _, forbidden := range []string{
		"shasum -a 256",
		"stat -f",
		"Get-FileHash",
		"WindowsIdentity",
		"CreateProcessW",
		"powershell",
		".ps1",
	} {
		if strings.Contains(nativeImplementation, forbidden) {
			t.Fatalf("Linux native smoke retains platform fallback %q", forbidden)
		}
	}
	if strings.Contains(nativeImplementation, "AUTH_KEY=release-native-smoke") {
		t.Fatal("native smoke bypasses generated auth.key with an explicit AUTH_KEY")
	}
}

func TestReleaseDockerSmokeChecksLocalImage(t *testing.T) {
	script := readRepositoryFile(t, ".github/scripts/release-docker-smoke.sh")
	for _, required := range []string{
		"RELEASE_SMOKE_TRIVY_IMAGE",
		"--severity CRITICAL,HIGH",
		"--ignore-unfixed",
		"--exit-code 1",
		"10001:10001",
		"/app/data",
		"auth.key",
		"encryption.key",
		"gpt-load.db",
		"/api/usage",
		"/api/model-prices",
		"/api/groups",
		"/api/access-keys",
		"value.data.items.some(item=>item.name===\"Task13 Release Smoke Access\")",
		"/v1/chat/completions",
		"finish_reason",
		"prompt_tokens",
		"completion_tokens",
		"docker stop --time 15",
		"container-first.log",
		"container-second.log",
		"secret_free=true",
		"Idempotency-Key",
	} {
		if !strings.Contains(script, required) {
			t.Fatalf("release Docker smoke does not contain %q", required)
		}
	}
	if strings.Contains(script, "/app/licenses/MPL-2.0.txt") {
		t.Fatal("release Docker smoke requires an unshipped MPL license file")
	}
	if strings.Contains(script, "00000000-0000-4000-8000-") {
		t.Fatal("release Docker smoke reuses fixed Idempotency-Keys")
	}
	if strings.Count(script, "uuid.uuid4()") < 2 {
		t.Fatal("release Docker smoke does not generate independent UUIDv4 keys for its writes")
	}
}

func TestReleaseDockerSmokeUsesIsolatedFakeUpstreamNetwork(t *testing.T) {
	script := readRepositoryFile(t, ".github/scripts/release-docker-smoke.sh")
	for _, required := range []string{
		`fake_container="gpt-load-release-fake-${suffix}"`,
		`network="gpt-load-release-network-${suffix}"`,
		`fake_alias="fake-upstream"`,
		`docker network create "${network}"`,
		`--network-alias "${fake_alias}"`,
		`exec nc -lk -p 8080 -e /tmp/respond`,
		`"http://${fake_alias}:8080/v1"`,
		`docker network rm "${network}"`,
		"release Docker smoke failed at stage %s; captured output withheld to protect credentials",
	} {
		if !strings.Contains(script, required) {
			t.Fatalf("release Docker smoke does not contain %q", required)
		}
	}
	for _, forbidden := range []string{
		"host.docker.internal",
		"fake_upstream.py",
		"RELEASE_SMOKE_FAKE_PORT",
	} {
		if strings.Contains(script, forbidden) {
			t.Fatalf("release Docker smoke retains host-dependent fake upstream contract %q", forbidden)
		}
	}
}

func TestReleaseDockerSmokeUsesCompleteModelPriceReplacement(t *testing.T) {
	script := readRepositoryFile(t, ".github/scripts/release-docker-smoke.sh")
	start := strings.Index(script, `api_write PUT "/api/model-prices/${model_price_id}"`)
	if start < 0 {
		t.Fatal("release Docker smoke does not update the selected model price")
	}
	endOffset := strings.Index(script[start:], `>"${task_tmp}/price-update.json"`)
	if endOffset < 0 {
		t.Fatal("release Docker smoke model price update has no response target")
	}
	request := script[start : start+endOffset]
	for _, required := range []string{
		`"input":"1"`,
		`"output":"2"`,
		`"cache_read":"3"`,
		`"cache_write":"4"`,
		`"context_tiers":[]`,
		`"mode_schedules":{}`,
		`"confirm_unpriced":false`,
	} {
		if !strings.Contains(request, required) {
			t.Fatalf("release Docker smoke model price replacement does not contain %q", required)
		}
	}
}

func TestReleaseDockerSmokeDefersOwnedResourceCleanupUntilAfterConflictChecks(t *testing.T) {
	script := readRepositoryFile(t, ".github/scripts/release-docker-smoke.sh")
	tempTrapIndex := strings.Index(script, "trap cleanup_temp EXIT")
	containerCheckIndex := strings.Index(script, `for target in "${container}" "${probe}" "${fake_container}"; do`)
	conflictExitIndex := strings.Index(script, "task owned Docker resource already exists")
	fullTrapIndex := strings.Index(script, "trap cleanup EXIT")
	workStartIndex := strings.Index(script, `if [[ -n "${source_image}" ]]; then`)
	preflightExitIndex := -1
	if conflictExitIndex >= 0 {
		if offset := strings.Index(script[conflictExitIndex:], "exit 1"); offset >= 0 {
			preflightExitIndex = conflictExitIndex + offset
		}
	}
	for name, index := range map[string]int{
		"temporary cleanup trap":       tempTrapIndex,
		"container conflict check":     containerCheckIndex,
		"owned resource conflict exit": conflictExitIndex,
		"completed conflict exit":      preflightExitIndex,
		"owned-resource cleanup trap":  fullTrapIndex,
		"owned-resource work":          workStartIndex,
	} {
		if index < 0 {
			t.Fatalf("release Docker smoke is missing %s", name)
		}
	}
	if tempTrapIndex >= containerCheckIndex ||
		containerCheckIndex >= conflictExitIndex ||
		conflictExitIndex >= preflightExitIndex ||
		preflightExitIndex >= fullTrapIndex ||
		fullTrapIndex >= workStartIndex {
		t.Fatalf(
			"cleanup ownership order is unsafe: temp=%d container=%d conflict=%d exit=%d full=%d work=%d",
			tempTrapIndex,
			containerCheckIndex,
			conflictExitIndex,
			preflightExitIndex,
			fullTrapIndex,
			workStartIndex,
		)
	}
}

func TestReleaseImageDigestFailsClosedOnOperationalInspectionErrors(t *testing.T) {
	for _, message := range []string{"rate limit exceeded", "docker: command not found"} {
		t.Run(message, func(t *testing.T) {
			script := filepath.Join("..", "..", ".github", "scripts", "release-image-digest.sh")
			fakeBin := t.TempDir()
			fakeDocker := filepath.Join(fakeBin, "docker")
			if err := os.WriteFile(
				fakeDocker,
				[]byte("#!/usr/bin/env sh\nprintf '"+message+"\\n' >&2\nexit 1\n"),
				0o700,
			); err != nil {
				t.Fatalf("write fake docker: %v", err)
			}
			command := exec.Command("bash", script, "example.test/gpt-load:latest")
			command.Env = append(os.Environ(), "PATH="+fakeBin+":"+os.Getenv("PATH"))
			output, err := command.CombinedOutput()
			if err == nil {
				t.Fatalf("operational inspect failure returned success: %s", output)
			}
			if !strings.Contains(string(output), message) {
				t.Fatalf("operational inspect failure output = %q", output)
			}
		})
	}
}

func TestReleaseSemverComparatorOrdersChannelCandidates(t *testing.T) {
	script := filepath.Join("..", "..", ".github", "scripts", "release-compare-semver.py")
	for _, test := range []struct {
		name  string
		left  string
		right string
		want  string
	}{
		{name: "beta sequence", left: "v2.0.0-beta.24", right: "v2.0.0-beta.25", want: "-1"},
		{name: "beta before rc", left: "v2.0.0-beta.25", right: "v2.0.0-rc.1", want: "-1"},
		{name: "rc before stable", left: "v2.0.0-rc.2", right: "v2.0.0", want: "-1"},
		{name: "stable after rc", left: "v2.0.0", right: "v2.0.0-rc.99", want: "1"},
		{name: "next minor", left: "v2.0.9", right: "2.1.0", want: "-1"},
		{name: "equal with optional prefix", left: "v2.1.0", right: "2.1.0", want: "0"},
	} {
		t.Run(test.name, func(t *testing.T) {
			command := exec.Command("python3", script, test.left, test.right)
			output, err := command.CombinedOutput()
			if err != nil {
				t.Fatalf("compare %s and %s: %v\n%s", test.left, test.right, err, output)
			}
			if got := strings.TrimSpace(string(output)); got != test.want {
				t.Fatalf("compare %s and %s = %q, want %q", test.left, test.right, got, test.want)
			}
		})
	}

	for _, invalid := range []string{"2.01.0", "v2.0", "2.0.0-rc.01", "$(touch pwned)"} {
		t.Run("invalid/"+invalid, func(t *testing.T) {
			command := exec.Command("python3", script, invalid, "2.0.0")
			if output, err := command.CombinedOutput(); err == nil {
				t.Fatalf("invalid version %q accepted: %s", invalid, output)
			}
		})
	}
}

func TestReleaseImageChannelPromotionIsMonotonicAndPreservesLatest(t *testing.T) {
	repositoryRoot, err := filepath.Abs(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("resolve repository root: %v", err)
	}
	statePath := filepath.Join(t.TempDir(), "registry.json")
	fakeBin := t.TempDir()
	fakeDocker := filepath.Join(fakeBin, "docker")
	fakeDockerBody := `#!/usr/bin/env python3
import json
import os
import sys

state_path = os.environ["FAKE_REGISTRY_STATE"]
with open(state_path, encoding="utf-8") as source:
    state = json.load(source)

args = sys.argv[1:]
if args[:3] == ["buildx", "imagetools", "inspect"]:
    image = args[3]
    record = state.get(image)
    if record is None:
        print(f"ERROR: {image}: not found", file=sys.stderr)
        raise SystemExit(1)
    output_format = args[args.index("--format") + 1]
    if output_format == "{{.Manifest.Digest}}":
        print(record["digest"], end="")
    else:
        labels = {
            "org.opencontainers.image.revision": record["revision"],
            "org.opencontainers.image.version": record["version"],
        }
        print(json.dumps({"image": {
            "linux/amd64": {"config": {"Labels": labels}},
            "linux/arm64": {"config": {"Labels": labels}},
        }}), end="")
elif args[:3] == ["buildx", "imagetools", "create"]:
    target = args[args.index("--tag") + 1]
    source = args[-1]
    repository, digest = source.rsplit("@", 1)
    matches = [
        record for image, record in state.items()
        if image.startswith(repository + ":") and record["digest"] == digest
    ]
    if not matches:
        print(f"source not found: {source}", file=sys.stderr)
        raise SystemExit(1)
    state[target] = dict(matches[0])
    with open(state_path, "w", encoding="utf-8") as destination:
        json.dump(state, destination, sort_keys=True)
else:
    print(f"unsupported docker invocation: {args}", file=sys.stderr)
    raise SystemExit(2)
`
	if err := os.WriteFile(fakeDocker, []byte(fakeDockerBody), 0o700); err != nil {
		t.Fatalf("write fake docker: %v", err)
	}

	type imageRecord struct {
		Digest   string `json:"digest"`
		Revision string `json:"revision"`
		Version  string `json:"version"`
	}
	writeState := func(state map[string]imageRecord) {
		t.Helper()
		encoded, marshalErr := json.Marshal(state)
		if marshalErr != nil {
			t.Fatalf("marshal registry state: %v", marshalErr)
		}
		if writeErr := os.WriteFile(statePath, encoded, 0o600); writeErr != nil {
			t.Fatalf("write registry state: %v", writeErr)
		}
	}
	readState := func() map[string]imageRecord {
		t.Helper()
		encoded, readErr := os.ReadFile(statePath)
		if readErr != nil {
			t.Fatalf("read registry state: %v", readErr)
		}
		var state map[string]imageRecord
		if unmarshalErr := json.Unmarshal(encoded, &state); unmarshalErr != nil {
			t.Fatalf("decode registry state: %v", unmarshalErr)
		}
		return state
	}

	candidateDigest := "sha256:" + strings.Repeat("a", 64)
	previousDigest := "sha256:" + strings.Repeat("b", 64)
	latestDigest := "sha256:" + strings.Repeat("c", 64)
	candidateRevision := strings.Repeat("1", 40)
	previousRevision := strings.Repeat("2", 40)
	state := map[string]imageRecord{}
	for _, repository := range []string{"ghcr.io/dabengba/gpt-load", "dabengba/gpt-load"} {
		state[repository+":2.0.0-beta.25"] = imageRecord{
			Digest: candidateDigest, Revision: candidateRevision, Version: "v2.0.0-beta.25",
		}
		state[repository+":2.0-beta"] = imageRecord{
			Digest: previousDigest, Revision: previousRevision, Version: "v2.0.0-beta.24",
		}
		state[repository+":latest"] = imageRecord{
			Digest: latestDigest, Revision: previousRevision, Version: "v1.4.10",
		}
	}
	writeState(state)

	runPromotion := func(version, exact, revision string) map[string]string {
		t.Helper()
		outputPath := filepath.Join(t.TempDir(), "github-output")
		command := exec.Command(
			"bash", ".github/scripts/release-promote-image-channels.sh",
		)
		command.Dir = repositoryRoot
		command.Env = append(os.Environ(),
			"PATH="+fakeBin+string(os.PathListSeparator)+os.Getenv("PATH"),
			"FAKE_REGISTRY_STATE="+statePath,
			"RELEASE_VERSION="+version,
			"IMAGE_EXACT="+exact,
			"IMAGE_BETA=2.0-beta",
			"IMAGE_MAJOR=2",
			"PROMOTE_BETA=true",
			"PROMOTE_MAJOR=true",
			"EXPECTED_REVISION="+revision,
			"EXPECTED_GHCR_LATEST="+latestDigest,
			"EXPECTED_DOCKERHUB_LATEST="+latestDigest,
			"GITHUB_OUTPUT="+outputPath,
		)
		if output, runErr := command.CombinedOutput(); runErr != nil {
			t.Fatalf("promote %s: %v\n%s", version, runErr, output)
		}
		encoded, readErr := os.ReadFile(outputPath)
		if readErr != nil {
			t.Fatalf("read promotion outputs: %v", readErr)
		}
		outputs := map[string]string{}
		for _, line := range strings.Split(strings.TrimSpace(string(encoded)), "\n") {
			key, value, found := strings.Cut(line, "=")
			if !found {
				t.Fatalf("malformed promotion output %q", line)
			}
			outputs[key] = value
		}
		return outputs
	}

	outputs := runPromotion("v2.0.0-beta.25", "2.0.0-beta.25", candidateRevision)
	if outputs["beta_current"] != "true" || outputs["major_current"] != "true" {
		t.Fatalf("promotion outputs = %#v, want both channels current", outputs)
	}
	state = readState()
	for _, repository := range []string{"ghcr.io/dabengba/gpt-load", "dabengba/gpt-load"} {
		for _, alias := range []string{"2.0-beta", "2"} {
			if got := state[repository+":"+alias].Digest; got != candidateDigest {
				t.Fatalf("%s:%s digest = %q, want %q", repository, alias, got, candidateDigest)
			}
		}
		if got := state[repository+":latest"].Digest; got != latestDigest {
			t.Fatalf("%s:latest digest = %q, want preserved %q", repository, got, latestDigest)
		}
	}

	delete(state, "dabengba/gpt-load:2")
	writeState(state)
	outputs = runPromotion("v2.0.0-beta.25", "2.0.0-beta.25", candidateRevision)
	if outputs["major_current"] != "true" {
		t.Fatalf("repair outputs = %#v, want major channel current", outputs)
	}
	state = readState()
	if got := state["dabengba/gpt-load:2"].Digest; got != candidateDigest {
		t.Fatalf("partial Docker Hub channel repair digest = %q, want %q", got, candidateDigest)
	}

	olderDigest := "sha256:" + strings.Repeat("d", 64)
	olderRevision := strings.Repeat("3", 40)
	for _, repository := range []string{"ghcr.io/dabengba/gpt-load", "dabengba/gpt-load"} {
		state[repository+":2.0.0-beta.24"] = imageRecord{
			Digest: olderDigest, Revision: olderRevision, Version: "v2.0.0-beta.24",
		}
	}
	writeState(state)
	outputs = runPromotion("v2.0.0-beta.24", "2.0.0-beta.24", olderRevision)
	if outputs["beta_current"] != "false" || outputs["major_current"] != "false" {
		t.Fatalf("older promotion outputs = %#v, want both channels skipped", outputs)
	}
	state = readState()
	for _, repository := range []string{"ghcr.io/dabengba/gpt-load", "dabengba/gpt-load"} {
		for _, alias := range []string{"2.0-beta", "2"} {
			if got := state[repository+":"+alias].Digest; got != candidateDigest {
				t.Fatalf("older run rolled back %s:%s to %q", repository, alias, got)
			}
		}
	}
}

func TestReleaseImageDigestReturnsAbsentOnlyForMissingManifest(t *testing.T) {
	script := filepath.Join("..", "..", ".github", "scripts", "release-image-digest.sh")
	fakeBin := t.TempDir()
	fakeDocker := filepath.Join(fakeBin, "docker")
	if err := os.WriteFile(
		fakeDocker,
		[]byte("#!/usr/bin/env sh\nprintf 'manifest unknown\\n' >&2\nexit 1\n"),
		0o700,
	); err != nil {
		t.Fatalf("write fake docker: %v", err)
	}
	command := exec.Command("bash", script, "example.test/gpt-load:latest")
	command.Env = append(os.Environ(), "PATH="+fakeBin+":"+os.Getenv("PATH"))
	output, err := command.CombinedOutput()
	if err != nil {
		t.Fatalf("missing manifest returned error: %v\n%s", err, output)
	}
	if strings.TrimSpace(string(output)) != "absent" {
		t.Fatalf("missing manifest output = %q, want absent", output)
	}
}

func TestReleaseDockerSmokeCanUsePublishedSourceWithoutDeletingIt(t *testing.T) {
	script := readRepositoryFile(t, ".github/scripts/release-docker-smoke.sh")
	for _, required := range []string{
		"RELEASE_SMOKE_SOURCE_IMAGE",
		`docker pull --platform "${platform}" "${source_image}"`,
		`docker image tag "${source_image}" "${image}"`,
		`docker image rm "${image}"`,
		`model_price_list_path="/api/model-prices?usage=in_use&status=all&page=1&page_size=100"`,
		`api_write PUT "/api/model-prices/${model_price_id}"`,
		`item.channel_id==="openai_compatible"&&item.model_id===modelID`,
		`item.model_id===modelID`,
		`!Number.isSafeInteger(matches[0].id)||matches[0].id<=0`,
		`api_get "${model_price_list_path}" >"${task_tmp}/prices-second.json"`,
		`matches[0].id!==priceID`,
		`matches[0].method!=="user_set"||matches[0].pricing_status!=="configured"`,
		`persisted.input!=="1"||persisted.output!=="2"`,
		`persisted.cache_read!=="3"||persisted.cache_write!=="4"`,
	} {
		if !strings.Contains(script, required) {
			t.Fatalf("release Docker smoke source-image mode does not contain %q", required)
		}
	}
	for _, legacy := range []string{
		"prices.data.overrides",
		`"pattern":"task13-release-model"`,
		`"cache_write_5m"`,
		`"cache_write_1h"`,
	} {
		if strings.Contains(script, legacy) {
			t.Fatalf("release Docker smoke retains legacy model-price contract %q", legacy)
		}
	}
	if strings.Contains(script, `docker image rm "${source_image}"`) {
		t.Fatal("release Docker smoke deletes the externally owned source image")
	}
}

func TestReadmesDoNotExposeInternalReleaseTaskNames(t *testing.T) {
	for _, name := range []string{"README.md", "README_CN.md"} {
		content := readRepositoryFile(t, name)
		if strings.Contains(content, "T18") {
			t.Fatalf("%s exposes the completed internal T18 task name", name)
		}
	}
}

func TestDockerfileCopiesWebInstallPolicyBeforeInstalling(t *testing.T) {
	content := readRepositoryFile(t, "Dockerfile")
	copyInputs := "COPY web/package.json web/pnpm-lock.yaml web/pnpm-workspace.yaml ./web/"
	install := "RUN pnpm --dir web install --frozen-lockfile"

	copyIndex := strings.Index(content, copyInputs)
	if copyIndex < 0 {
		t.Fatalf("Dockerfile does not copy the complete web install policy")
	}
	installIndex := strings.Index(content, install)
	if installIndex < 0 {
		t.Fatalf("Dockerfile does not install frozen web dependencies")
	}
	if copyIndex >= installIndex {
		t.Fatal("Dockerfile copies the web install policy after installing dependencies")
	}
}

func TestDockerfilePinsBuildAndRuntimeImagesByVersionAndDigest(t *testing.T) {
	content := readRepositoryFile(t, "Dockerfile")
	for _, required := range []string{
		"node:26.15.1-alpine3.24@sha256:dd6f241b9c59c6b93629e3b597f4581a834bce342b9834a68cd6cb264abe113f",
		"npm install --global pnpm@12.30.1",
		"golang:1.27.5-alpine3.24@sha256:b06f2e2c1335c73a9a528db388690cf5190e2d93d1352bfe962ddd2cfc21b968",
		"alpine:3.24.4@sha256:f59abe656b692d901e184be3445e084786602108599d2a51d229c0f5a48c71bf",
	} {
		if !strings.Contains(content, required) {
			t.Errorf("Dockerfile does not contain %q", required)
		}
	}
}

func TestDockerfileRuntimePinsPatchedAlpinePackages(t *testing.T) {
	content := readRepositoryFile(t, "Dockerfile")
	runtimeStart := strings.Index(content, "\nFROM alpine:")
	if runtimeStart < 0 {
		t.Fatal("Dockerfile does not contain the shared runtime stage")
	}
	runtimeEnd := strings.Index(content[runtimeStart+1:], "\nFROM ")
	if runtimeEnd < 0 {
		t.Fatal("Dockerfile runtime stage has no following stage")
	}
	runtimeStage := content[runtimeStart : runtimeStart+1+runtimeEnd]

	upgrade := "apk add --no-cache libcrypto3=3.5.9-r0 libssl3=3.5.9-r0 zlib=1.4-r0"
	upgradeIndex := strings.Index(runtimeStage, upgrade)
	if upgradeIndex < 0 {
		t.Fatalf("Dockerfile runtime stage does not pin patched Alpine packages via %q", upgrade)
	}
	packageInstallIndex := strings.Index(runtimeStage, "apk add --no-cache ca-certificates tzdata")
	if packageInstallIndex < 0 {
		t.Fatal("Dockerfile runtime stage does not install certificate and timezone packages")
	}
	if upgradeIndex >= packageInstallIndex {
		t.Fatal("Dockerfile upgrades patched packages after installing certificate and timezone packages")
	}
}

func readRepositoryFile(t *testing.T, name string) string {
	t.Helper()
	content, err := os.ReadFile(filepath.Join("..", "..", name))
	if err != nil {
		t.Fatalf("read %s: %v", name, err)
	}
	return string(content)
}

func markedScript(t *testing.T, content, marker string) string {
	t.Helper()
	startMarker := "# " + marker + ":start"
	endMarker := "# " + marker + ":end"
	start := strings.Index(content, startMarker)
	end := strings.Index(content, endMarker)
	if start < 0 || end <= start {
		t.Fatalf("script does not contain marked script %s", marker)
	}
	body := content[start+len(startMarker) : end]
	lines := strings.Split(body, "\n")
	for index, line := range lines {
		lines[index] = strings.TrimPrefix(line, "          ")
	}
	return strings.TrimSpace(strings.Join(lines, "\n")) + "\n"
}

func TestReleaseAssetManifestIsSortedAndComplete(t *testing.T) {
	manifest := readRepositoryFile(t, ".github/release-assets.txt")
	var assets []string
	for _, line := range strings.Split(manifest, "\n") {
		if name := strings.TrimSpace(line); name != "" {
			assets = append(assets, name)
		}
	}
	if len(assets) != 9 {
		t.Fatalf("release asset manifest lists %d assets, want 9", len(assets))
	}
	sorted := append([]string(nil), assets...)
	sort.Strings(sorted)
	for index := range assets {
		if assets[index] != sorted[index] {
			t.Fatalf("release asset manifest is not sorted: %v", assets)
		}
	}
}
