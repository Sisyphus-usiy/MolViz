"""Open bounded workflow inputs without following the final link."""
import os
import stat


def open_regular(path):
    if os.name != "nt":
        return os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb")
    before = os.lstat(path)
    if not stat.S_ISREG(before.st_mode) or before.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError("expected a regular input file, not a reparse point")
    stream = open(path, "rb")
    try:
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise OSError("input changed while opening")
        return stream
    except BaseException:
        stream.close()
        raise
