"""Credential verification against the isolated rehearsal container API."""

import json
import re
import shlex
import subprocess
import time


def validate_reveal(response, credential_id):
    if not isinstance(response, dict) or response.get("code") != 0:
        raise ValueError("credential reveal failed")
    data = response.get("data")
    if not isinstance(data, dict) or data.get("credential_id") != credential_id:
        raise ValueError("credential reveal identity mismatch")
    if not isinstance(data.get("credential"), dict) or not data["credential"]:
        raise ValueError("credential reveal is empty")


def reveal(call, group_id, credential_id):
    validate_reveal(
        call(f"/api/groups/{group_id}/credential/reveal", "POST", credential_id),
        credential_id,
    )


def envelope(value):
    if not isinstance(value, dict) or value.get("code") != 0 or "data" not in value:
        raise ValueError("admin API failed")
    return value["data"]


def docker_api(command, name, path, method="GET", credential_id=None):
    # Secrets are read inside the isolated container, never placed in command arguments.
    if not re.fullmatch(r"/[A-Za-z0-9_/?=&.-]+", path):
        raise ValueError("unsafe API path")
    script = (
        'wget -qO- -T 10 --header="Authorization: Bearer $(cat /app/data/auth.key)"'
    )
    if method == "POST":
        if not isinstance(credential_id, int) or credential_id <= 0:
            raise ValueError("invalid credential id")
        script += f' --header="X-Credential-ID: {credential_id}" --header="Content-Type: application/json" --post-data="{{}}"'
    elif method != "GET":
        raise ValueError("invalid method")
    script += " " + shlex.quote("http://127.0.0.1:3001" + path)
    result = command(
        ["docker", "exec", name, "sh", "-c", script],
        timeout=20,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return json.loads(result.stdout)


def verify_container(command, docker_api, name):
    deadline = time.monotonic() + 120
    while True:
        try:
            result = command(
                [
                    "docker",
                    "exec",
                    name,
                    "wget",
                    "-qO-",
                    "-T",
                    "5",
                    "http://127.0.0.1:3001/health",
                ],
                timeout=10,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            health = json.loads(result.stdout)
            if health.get("status") != "ok":
                raise ValueError("health not ok")
            break
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
            if time.monotonic() >= deadline:
                raise RuntimeError("container health timeout")
            time.sleep(1)

    def call(path, method="GET", credential_id=None):
        return docker_api(name, path, method, credential_id)

    page, count, decrypted = 1, 0, 0
    while True:
        data = envelope(call(f"/api/groups?page={page}&page_size=100"))
        items = data["items"]
        for group in items:
            group_id = group["id"]
            if not isinstance(group_id, int) or group_id <= 0:
                raise ValueError("invalid group id")
            detail = envelope(call(f"/api/groups/{group_id}/credential"))
            credential = detail["credential"]
            if credential is not None:
                cid = credential["credential_id"]
                reveal(call, group_id, cid)
                decrypted += 1
            count += 1
        pagination = data["pagination"]
        if page >= pagination["total_pages"]:
            break
        page += 1
        if page > 100000:
            raise ValueError("invalid pagination")
    if count != pagination["total_items"]:
        raise ValueError("incomplete group listing")
    if not decrypted:
        raise ValueError("no credential was available to verify decryption")
    return (
        f"health version={health.get('version')} groups={count} decrypted={decrypted}"
    )
