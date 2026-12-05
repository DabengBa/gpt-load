REMOTE = r"""
import atexit, hashlib, io, json, os, pathlib, shutil, signal, sqlite3, subprocess, sys, tarfile
os.umask(0o077)
op, token = sys.argv[1:]
assert len(token) == 32 and all(c in '0123456789abcdef' for c in token)
root = pathlib.Path('/opt/gpt-load')
stage = root / ('.local-rehearsal-' + token)
src = pathlib.Path('/var/lib/docker/volumes/gpt-load_gpt-load-data/_data')
if root.is_symlink() or not root.is_dir(): raise SystemExit('unsafe remote root')
if subprocess.check_output(['findmnt','-n','-o','FSTYPE','-T',str(root)], text=True).strip() in ('tmpfs','ramfs','overlay'):
    raise SystemExit('remote root is not persistent storage')
if op == 'size':
    connection = sqlite3.connect('file:' + str(src / 'gpt-load.db') + '?mode=ro', uri=True, timeout=30)
    try: print(connection.execute('PRAGMA page_count').fetchone()[0] * connection.execute('PRAGMA page_size').fetchone()[0])
    finally: connection.close()
elif op == 'make':
    if shutil.disk_usage(root).free <= (src / 'gpt-load.db').stat().st_size * 2:
        raise SystemExit('insufficient remote disk space')
    info = json.loads(subprocess.check_output(['docker','inspect','gpt-load']))[0]
    if not info['State']['Running']: raise SystemExit('production container is not running')
    if not any(m.get('Name') == 'gpt-load_gpt-load-data' and m.get('Destination') == '/app/data' for m in info['Mounts']):
        raise SystemExit('unexpected production data mount')
    env = dict(x.split('=',1) for x in info['Config']['Env'] if '=' in x)
    if env.get('DATABASE_DSN'): raise SystemExit('custom DATABASE_DSN requires manual snapshot')
    if env.get('DATA_DIR', '/app/data') != '/app/data': raise SystemExit('unexpected production DATA_DIR')
    secrets = {}
    for key, filename in [('AUTH_KEY','auth.key'), ('ENCRYPTION_KEY','encryption.key')]:
        value = env.get(key, '').encode() or (src / filename).read_bytes().strip()
        if not value: raise SystemExit('missing required key')
        secrets[filename] = value
    stage.mkdir(mode=0o700)
    def cleanup():
        for name in ('snapshot.db', 'snapshot.db-journal', 'snapshot.db-wal', 'snapshot.db-shm'):
            path = stage / name
            if path.is_file() and not path.is_symlink(): path.unlink()
        stage.rmdir()
    atexit.register(cleanup)
    def terminate(signum, frame): raise SystemExit('remote snapshot interrupted')
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGHUP, terminate)
    db = stage / 'snapshot.db'
    source = sqlite3.connect('file:' + str(src / 'gpt-load.db') + '?mode=ro', uri=True, timeout=30)
    try:
        dest = sqlite3.connect(str(db))
        try: source.backup(dest)
        finally: dest.close()
    finally: source.close()
    os.chmod(db, 0o600)
    digest = hashlib.sha256()
    with db.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): digest.update(block)
    manifest = json.dumps({'sha256':digest.hexdigest(), 'size':db.stat().st_size}).encode()
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|') as tar:
        for name, value in [('manifest.json',manifest), *secrets.items()]:
            info = tarfile.TarInfo(name); info.size = len(value); info.mode = 0o600
            tar.addfile(info, io.BytesIO(value))
        tar.add(db, arcname='snapshot.db', recursive=False)
    cleanup()
    atexit.unregister(cleanup)
else: raise SystemExit('invalid remote operation')
"""
