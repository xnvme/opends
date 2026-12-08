# SPDX-License-Identifier: BSD-3-Clause
"""OpenDS Python bindings: a ctypes layer over the OpenDS C ABI.

OPENDS_BACKEND selects libopends_<backend>.so (default aisio);
OPENDS_LIBRARY loads a specific file instead.
"""

from .batch import READ, WRITE, Batch, BatchEvent, BatchOp, Status
from .buffer import (
    MEM_CPU,
    MEM_GPU,
    HostBuffer,
    alloc,
    deregister_buffer,
    free,
    register_buffer,
)
from .cdll import ErrorCode
from .driver import (
    Driver,
    DriverProperties,
    OpenDSError,
    cleanup,
    get_properties,
    get_version,
    set_max_direct_io_size,
    use_count,
)
from .file import Future, OpenDSFile
from .stream import (
    STREAM_FIXED,
    STREAM_FIXED_BUF_OFFSET,
    STREAM_FIXED_FILE_OFFSET,
    STREAM_FIXED_FILE_SIZE,
    STREAM_PAGE_ALIGNED_INPUTS,
    StreamOp,
    deregister_stream,
    register_stream,
)

__all__ = [
    "Batch",
    "BatchEvent",
    "BatchOp",
    "Driver",
    "DriverProperties",
    "ErrorCode",
    "Future",
    "HostBuffer",
    "MEM_CPU",
    "MEM_GPU",
    "OpenDSError",
    "OpenDSFile",
    "READ",
    "STREAM_FIXED",
    "STREAM_FIXED_BUF_OFFSET",
    "STREAM_FIXED_FILE_OFFSET",
    "STREAM_FIXED_FILE_SIZE",
    "STREAM_PAGE_ALIGNED_INPUTS",
    "Status",
    "StreamOp",
    "WRITE",
    "alloc",
    "cleanup",
    "deregister_buffer",
    "deregister_stream",
    "free",
    "get_properties",
    "get_version",
    "register_buffer",
    "register_stream",
    "set_max_direct_io_size",
    "use_count",
]
