"""Bounds and content identity for new native CPU previews; not authentication."""
import ast
import hashlib
import io
import math
import os
from pathlib import Path
import re
import stat
import struct
import zipfile
import zlib

MODES_PATH = "output/modes.npz"
SCHEMA = "molviz.pyscf.modes-integrity/1"
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_EXPANDED_BYTES = 16 * 1024 * 1024
MAX_ATOMS, MAX_MODES = 512, 1536
MAX_NPY_HEADER, MAX_DIRECTORY_BYTES = 1024, 4096
_MEMBERS = {"frequencies.npy", "displacements.npy", "symbols.npy",
            "displacement_convention.npy"}
_ZIP_END = struct.Struct("<4s4H2IH")
_DIGEST = re.compile("[0-9a-f]{64}")
_TEXT = re.compile("[<>]U([1-9]|[12][0-9]|3[0-2])")


class ModeIntegrityError(ValueError):
    """An optional animation preview does not meet the local v1 contract."""


def _read_bytes(path, expected_size=None):
    path = Path(path)
    try:
        if path.resolve(strict=True) != path or not stat.S_ISREG(path.stat().st_mode):
            raise ModeIntegrityError("Not a regular canonical run mode file")
        flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0)
                 | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        with os.fdopen(os.open(path, flags), "rb") as fh:
            before = os.fstat(fh.fileno())
            size = before.st_size
            if (not stat.S_ISREG(before.st_mode) or not 0 < size <= MAX_FILE_BYTES
                    or (expected_size is not None and size != expected_size)):
                raise ModeIntegrityError("Unexpected or unsupported mode file size")
            blob = fh.read(size + 1)
            after = os.fstat(fh.fileno())
        if (len(blob) != size or size != after.st_size or before.st_mtime_ns != after.st_mtime_ns
                or before.st_ctime_ns != after.st_ctime_ns):
            raise ModeIntegrityError("Mode file changed while reading")
    except (OSError, RuntimeError) as exc:
        raise ModeIntegrityError("Cannot read the run mode file") from exc
    return blob


def _check_header(stream, info, natm, nmodes):
    magic = stream.read(8)
    width = {b"\x93NUMPY\x01\x00": 2, b"\x93NUMPY\x02\x00": 4}.get(magic)
    if width is None:
        raise ModeIntegrityError("Unsupported native mode header version")
    length = stream.read(width)
    size = int.from_bytes(length, "little")
    if len(length) != width or not 0 < size <= MAX_NPY_HEADER:
        raise ModeIntegrityError("Unsupported native mode header size")
    header = stream.read(size)
    if len(header) != size or not header.endswith(b"\n"):
        raise ModeIntegrityError("Incomplete native mode header")
    try:
        meta = ast.literal_eval(header.decode("ascii").strip())
    except (TypeError, ValueError, SyntaxError, RecursionError) as exc:
        raise ModeIntegrityError("Invalid native mode header") from exc
    if (not isinstance(meta, dict) or set(meta) != {"shape", "descr", "fortran_order"}
            or type(meta["fortran_order"]) is not bool or type(meta["shape"]) is not tuple
            or any(type(dim) is not int or dim < 0 for dim in meta["shape"])
            or type(meta["descr"]) is not str):
        raise ModeIntegrityError("Unsupported native mode array metadata")
    shape, dtype = meta["shape"], meta["descr"]
    if info.filename == "frequencies.npy":
        expected, itemsize = (nmodes,), 8 if dtype in ("<f8", ">f8") else 0
    elif info.filename == "displacements.npy":
        expected, itemsize = (nmodes, natm, 3), 4 if dtype in ("<f4", ">f4") else 0
    else:
        expected = (natm,) if info.filename == "symbols.npy" else ()
        text = _TEXT.fullmatch(dtype)
        itemsize = 4 * int(text[1]) if text else 0
    consumed = 8 + width + size
    if (shape != expected or not itemsize
            or consumed + math.prod(shape) * itemsize != info.file_size):
        raise ModeIntegrityError("Unsupported native mode shape, dtype or payload size")
    return consumed


def _check_archive(blob, natm, nmodes, *, record=False):
    """Check bounded stock NPY headers before NumPy can allocate decoded arrays."""
    if (type(natm) is not int or type(nmodes) is not int
            or not 1 <= natm <= MAX_ATOMS or not 1 <= nmodes <= min(MAX_MODES, 3 * natm)):
        raise ModeIntegrityError("Unsupported native mode dimensions")
    if not _ZIP_END.size <= len(blob) <= MAX_FILE_BYTES:
        raise ModeIntegrityError("Unsupported native mode container size")
    # Limit the classic central directory before constructing ZipFile. NumPy's
    # small ZIP64 local headers are handled by ZipFile and do not alter this.
    mark, disk, cd_disk, here, count, cd_size, offset, comment = _ZIP_END.unpack_from(
        blob, len(blob) - _ZIP_END.size)
    if (mark != b"PK\x05\x06" or disk or cd_disk or comment or count != len(_MEMBERS)
            or here != count or not 0 < cd_size <= MAX_DIRECTORY_BYTES
            or offset + cd_size != len(blob) - _ZIP_END.size):
        raise ModeIntegrityError("Unsupported native mode archive directory")
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zipped:
            infos = zipped.infolist()
            if (len(infos) != len(_MEMBERS) or {i.filename for i in infos} != _MEMBERS
                    or any(i.flag_bits or i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                           or i.file_size <= 0 for i in infos)
                    or sum(i.file_size for i in infos) > MAX_EXPANDED_BYTES):
                raise ModeIntegrityError("Unsupported mode members or expanded size")
            for info in infos:
                with zipped.open(info) as stream:
                    consumed = _check_header(stream, info, natm, nmodes)
                    if record:
                        # Count the actually drained body as well as the header.
                        # ZIP metadata is not evidence that the body reached EOF.
                        while consumed < info.file_size:
                            chunk = stream.read(min(65536, info.file_size - consumed))
                            if not chunk:
                                raise ModeIntegrityError("Truncated native mode array body")
                            consumed += len(chunk)
                        if consumed != info.file_size or stream.read(1):
                            raise ModeIntegrityError("Native mode member length mismatch")
    except ModeIntegrityError:
        raise
    except (OSError, EOFError, ValueError, struct.error, zipfile.BadZipFile,
            zlib.error, RuntimeError) as exc:
        raise ModeIntegrityError("Unreadable native mode archive") from exc


def record(run_dir, declared, natm, nmodes):
    if declared not in ("modes.npz", MODES_PATH):
        raise ModeIntegrityError("Noncanonical native mode filename")
    try:
        root = Path(run_dir).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ModeIntegrityError("Cannot resolve the run directory") from exc
    blob = _read_bytes(root / MODES_PATH)
    _check_archive(blob, natm, nmodes, record=True)
    return {"schema": SCHEMA, "path": MODES_PATH,
            "size_bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}


def checked_bytes(path, receipt, natm, nmodes):
    """Return the immutable blob whose digest, size and bounded headers were checked."""
    if (not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA
            or receipt.get("path") != MODES_PATH or type(receipt.get("size_bytes")) is not int
            or not 0 < receipt["size_bytes"] <= MAX_FILE_BYTES or type(receipt.get("sha256")) is not str
            or not _DIGEST.fullmatch(receipt["sha256"])):
        raise ModeIntegrityError("Invalid native mode integrity record")
    blob = _read_bytes(path, receipt["size_bytes"])
    if hashlib.sha256(blob).hexdigest() != receipt["sha256"]:
        raise ModeIntegrityError("Native mode file differs from the recorded bytes")
    _check_archive(blob, natm, nmodes)
    return blob
