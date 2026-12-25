"""Debug capture fixture used to verify fresh installs and old-image upgrades."""

import io
import json
import zipfile

# Debug captures written by the old image as plain rows. Migration 0026 adds the
# encoding column, so these bytes and their order must survive it unchanged.
CAPTURE_ID = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"
ATTEMPT_ID = "0a1b2c3d4e5f60718293a4b5c6d7e8f9"
CAPTURE_PARTS = (
    (
        "headers",
        "request",
        (
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: captured.invalid\r\n"
            b"Content-Type: application/json\r\n\r\n"
        ),
    ),
    (
        "body",
        "request",
        (
            b'{"model":"capture-upgrade-proof","stream":false,"messages":[{"role":"user",'
            b'"content":"raw captured bytes must survive the debug capture chunk encoding migration"}]}'
        ),
    ),
    (
        "headers",
        "response",
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n",
    ),
    (
        "body",
        "response",
        (
            b'{"id":"capture-upgrade-proof","choices":[{"message":{"role":"assistant",'
            b'"content":"preserved through the upgrade"}}]}'
        ),
    ),
)
CAPTURE_CHUNK_SIZE = 48


def capture_chunks():
    # Chunks are rows, one append operation each, and their ids define the order.
    for part, direction, data in CAPTURE_PARTS:
        for offset in range(0, len(data), CAPTURE_CHUNK_SIZE):
            yield part, direction, data[offset : offset + CAPTURE_CHUNK_SIZE]


def exported_parts():
    return {(direction, part): data for part, direction, data in CAPTURE_PARTS}


def check_export(bundle):
    expected = exported_parts()
    try:
        archive = zipfile.ZipFile(io.BytesIO(bundle))
    except zipfile.BadZipFile as error:
        raise ValueError("debug capture export is not a ZIP archive") from error
    with archive:
        try:
            manifest = json.loads(archive.read("manifest.json"))
        except KeyError as error:
            raise ValueError("debug capture export has no manifest") from error
        if manifest.get("id") != CAPTURE_ID:
            raise ValueError("debug capture export manifest id differs")
        for (direction, part), data in expected.items():
            entry = f"attempts/{ATTEMPT_ID}/parts/{direction}.{part}"
            try:
                exported = archive.read(entry)
            except KeyError as error:
                raise ValueError("debug capture export is missing " + entry) from error
            if exported != data:
                raise ValueError(
                    "debug capture export part "
                    + entry
                    + " differs from the captured bytes"
                )
