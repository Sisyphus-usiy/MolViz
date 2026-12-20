"""Plan and perform non-destructive upgrades of job JSON documents."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

from .engine.protocol import PROTOCOL_VERSION, ProtocolError


def _reject_constant(value):
    raise ValueError(f"non-JSON constant {value}")


def _read(path):
    try:
        raw = path.read_bytes()
        doc = json.loads(raw.decode("utf-8-sig"), parse_constant=_reject_constant)
    except (OSError, ValueError) as exc:
        raise ProtocolError(f"{path}: {exc}", code="E_SCHEMA") from exc
    if not isinstance(doc, dict):
        raise ProtocolError(f"{path}: expected a JSON object", code="E_SCHEMA")
    version = doc.get("schema_version", 0)
    if type(version) is not int or version not in (0, PROTOCOL_VERSION):
        raise ProtocolError(f"{path}: unsupported schema_version {version!r}", code="E_SCHEMA")
    return raw, _upgrade(raw, doc) if version == 0 else None, version


def _upgrade(raw, doc):
    """Edit the version token while keeping all existing JSON lexemes intact."""
    bom = b"\xef\xbb\xbf" if raw.startswith(b"\xef\xbb\xbf") else b""
    text = raw.decode("utf-8-sig")
    opening = text.index("{") + 1
    if "schema_version" not in doc:
        separator = "," if doc else ""
        result = text[:opening] + f'"schema_version": {PROTOCOL_VERSION}{separator}' + text[opening:]
        return bom + result.encode("utf-8")

    pos = opening
    bounds = []
    decoder = json.JSONDecoder()

    def skip(pos):
        while text[pos] in " \t\r\n":
            pos += 1
        return pos

    while text[pos := skip(pos)] != "}":
        key, pos = decoder.raw_decode(text, pos)
        start = skip(skip(pos) + 1)
        _, pos = decoder.raw_decode(text, start)
        if key == "schema_version":
            bounds.append((start, pos))
        pos = skip(pos)
        if text[pos] == ",":
            pos += 1
    if len(bounds) != 1:
        raise ProtocolError("Duplicate root schema_version fields", code="E_SCHEMA")
    first, last = bounds[0]
    return bom + (text[:first] + str(PROTOCOL_VERSION) + text[last:]).encode("utf-8")


def _replace(file, raw):
    fd, name = tempfile.mkstemp(dir=file.parent, prefix=".molviz-schema-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, file)
    finally:
        Path(name).unlink(missing_ok=True)


def migrate(path, write=False):
    path = Path(path)
    targets = ([entry for name in ("task.json", "status.json", "result.json")
                if (entry := path / name).exists()] if path.is_dir() else [path])
    if not targets:
        raise ProtocolError(f"{path}: no job JSON files", code="E_SCHEMA")
    plans = [(file, *_read(file)) for file in targets]  # validate every file before writing any
    operations = []
    for file, raw, updated, version in plans:
        change = dict(path=str(file), from_version=version, to_version=PROTOCOL_VERSION,
                      changed=version != PROTOCOL_VERSION, backup=None, written=False)
        if write and change["changed"]:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = file.with_name(f"{file.name}.bak-{stamp}-{uuid4().hex[:8]}")
            if file.read_bytes() != raw:
                raise ProtocolError(f"{file}: file changed during migration", code="E_SCHEMA")
            with backup.open("xb") as out:
                out.write(raw)
                out.flush()
                os.fsync(out.fileno())
            _replace(file, updated)
            change.update(backup=str(backup), written=True)
        operations.append(change)
    return operations


def cmd_migrate(args):
    items = migrate(args.input, write=args.write)
    if args.json:
        print(json.dumps(items, ensure_ascii=False, indent=2))
    else:
        for item in items:
            action = "wrote" if item["written"] else ("would write" if item["changed"] else "unchanged")
            print(f"{item['path']}: {action} {item['from_version']} → {item['to_version']}")
            if item["backup"]:
                print(f"  backup: {item['backup']}")
    return 0
