import hashlib
import json
import os
import shutil
import tarfile


def receive_archive(archive, snapshot, work):
    with tarfile.open(archive, "r:") as tar:
        members = tar.getmembers()
        expected = {"manifest.json", "snapshot.db", "auth.key", "encryption.key"}
        if (
            len(members) != 4
            or {m.name for m in members} != expected
            or any(not m.isfile() for m in members)
        ):
            raise ValueError("invalid snapshot archive")
        manifest_file = tar.extractfile("manifest.json")
        if manifest_file is None or tar.getmember("manifest.json").size > 4096:
            raise ValueError("missing manifest")
        manifest = json.load(manifest_file)
        for name in ("auth.key", "encryption.key"):
            member = tar.getmember(name)
            if not 0 < member.size <= 65536:
                raise ValueError("invalid key size")
            source = tar.extractfile(member)
            with (work / name).open("xb") as target:
                shutil.copyfileobj(source, target)
        member = tar.getmember("snapshot.db")
        if member.size <= 0 or member.size != manifest.get("size"):
            raise ValueError("snapshot size mismatch")
        if shutil.disk_usage(snapshot.parent).free <= member.size * 2:
            raise ValueError("insufficient local disk space for snapshot and work copy")
        digest = hashlib.sha256()
        with snapshot.open("xb") as target:
            source = tar.extractfile(member)
            for block in iter(lambda: source.read(1024 * 1024), b""):
                target.write(block)
                digest.update(block)
        if digest.hexdigest() != manifest.get("sha256"):
            snapshot.unlink()
            raise ValueError("snapshot checksum mismatch")
    os.chmod(snapshot, 0o400)
