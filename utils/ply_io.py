"""Standalone binary little-endian and ASCII PLY reader and writer."""

from collections.abc import Mapping
import os
import struct

import numpy as np

_PLY_TO_DTYPE = {
    "char": "<i1",
    "int8": "<i1",
    "uchar": "<u1",
    "uint8": "<u1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}

_DTYPE_TO_STRUCT = {
    "<i1": ("<b", 1),
    "<u1": ("<B", 1),
    "<i2": ("<h", 2),
    "<u2": ("<H", 2),
    "<i4": ("<i", 4),
    "<u4": ("<I", 4),
    "<f4": ("<f", 4),
    "<f8": ("<d", 8),
}

_DTYPE_TO_CANONICAL = {
    np.dtype("<i1"): ("char", "<i1"),
    np.dtype("<u1"): ("uchar", "<u1"),
    np.dtype("<i2"): ("short", "<i2"),
    np.dtype("<u2"): ("ushort", "<u2"),
    np.dtype("<i4"): ("int", "<i4"),
    np.dtype("<u4"): ("uint", "<u4"),
    np.dtype("<f4"): ("float", "<f4"),
    np.dtype("<f8"): ("double", "<f8"),
}


def _parse_header(fh, path):
    """Parse ASCII PLY header up to end_header and return (format_name, elements)."""
    saw_magic = False
    fmt = None
    elements = []
    current_props = None

    while True:
        raw = fh.readline()
        if not raw:
            raise ValueError(f"{path}: truncated PLY header before end_header")
        try:
            line = raw.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise ValueError(f"{path}: non-ASCII bytes in PLY header") from exc

        if not line:
            continue
        if not saw_magic:
            if line != "ply":
                raise ValueError(f"{path}: invalid PLY header (expected 'ply', got {line!r})")
            saw_magic = True
            continue
        if line == "end_header":
            break

        tokens = line.split()
        keyword = tokens[0]
        if keyword in ("comment", "obj_info"):
            continue
        if keyword == "format":
            if fmt is not None:
                raise ValueError(f"{path}: duplicate PLY format declaration")
            if len(tokens) != 3 or tokens[2] != "1.0" or tokens[1] not in ("binary_little_endian", "ascii"):
                raise ValueError(f"{path}: unsupported PLY format {line!r}")
            fmt = tokens[1]
        elif keyword == "element":
            if len(tokens) != 3:
                raise ValueError(f"{path}: malformed element line {line!r}")
            try:
                count = int(tokens[2])
            except ValueError as exc:
                raise ValueError(f"{path}: invalid element count in {line!r}") from exc
            if count < 0:
                raise ValueError(f"{path}: negative element count in {line!r}")
            current_props = []
            elements.append((tokens[1], count, current_props))
        elif keyword == "property":
            if current_props is None:
                raise ValueError(f"{path}: property declared before any element: {line!r}")
            if len(tokens) >= 2 and tokens[1] == "list":
                if len(tokens) != 5:
                    raise ValueError(f"{path}: malformed list property line {line!r}")
                count_dt = _PLY_TO_DTYPE.get(tokens[2])
                item_dt = _PLY_TO_DTYPE.get(tokens[3])
                if count_dt is None or item_dt is None:
                    raise ValueError(f"{path}: unsupported list property type in {line!r}")
                if not np.issubdtype(np.dtype(count_dt), np.integer):
                    raise ValueError(f"{path}: list count type must be integer in {line!r}")
                current_props.append((tokens[4], True, count_dt, item_dt))
            else:
                if len(tokens) != 3:
                    raise ValueError(f"{path}: malformed scalar property line {line!r}")
                dt = _PLY_TO_DTYPE.get(tokens[1])
                if dt is None:
                    raise ValueError(f"{path}: unsupported property type in {line!r}")
                current_props.append((tokens[2], False, dt, None))
        else:
            raise ValueError(f"{path}: unknown PLY header directive {keyword!r}")

    if fmt is None:
        raise ValueError(f"{path}: missing PLY format declaration")
    return fmt, elements


def _read_exact(fh, nbytes, path, context):
    """Read exactly nbytes from binary stream or raise ValueError on truncation."""
    data = fh.read(nbytes)
    if len(data) != nbytes:
        raise ValueError(f"{path}: truncated binary PLY in {context}")
    return data


def _skip_element(fh, fmt, name, count, props, path):
    """Advance stream past an element declared before the requested element."""
    if count == 0:
        return
    if fmt == "ascii":
        for row_idx in range(count):
            if not fh.readline():
                raise ValueError(f"{path}: truncated ASCII PLY while skipping {name!r} at row {row_idx}")
        return

    has_lists = any(is_list for _, is_list, _, _ in props)
    if not has_lists:
        rec_size = sum(np.dtype(dt).itemsize for _, _, dt, _ in props)
        skip_bytes = count * rec_size
        if skip_bytes:
            cur = fh.tell()
            fh.seek(0, os.SEEK_END)
            end = fh.tell()
            if cur + skip_bytes > end:
                raise ValueError(f"{path}: truncated binary PLY while skipping {name!r}")
            fh.seek(cur + skip_bytes, os.SEEK_SET)
        return

    compiled = []
    for prop_name, is_list, dt1, dt2 in props:
        if is_list:
            c_fmt, c_sz = _DTYPE_TO_STRUCT[dt1]
            i_sz = np.dtype(dt2).itemsize
            compiled.append((True, prop_name, c_fmt, c_sz, i_sz))
        else:
            compiled.append((False, prop_name, None, np.dtype(dt1).itemsize, 0))

    for row_idx in range(count):
        ctx = f"skipped element {name!r} record {row_idx}"
        for is_list, prop_name, c_fmt, sz, item_sz in compiled:
            if not is_list:
                _read_exact(fh, sz, path, ctx)
            else:
                k = struct.unpack(c_fmt, _read_exact(fh, sz, path, ctx))[0]
                if k < 0:
                    raise ValueError(f"{path}: negative list length {k} in {prop_name!r} ({ctx})")
                if k:
                    _read_exact(fh, k * item_sz, path, ctx)


def _parse_ascii_scalar(token, dt, path, prop_name, row_idx):
    """Convert one ASCII token to the scalar value for NumPy dtype dt."""
    try:
        if np.issubdtype(dt, np.integer):
            val = int(token)
            info = np.iinfo(dt)
            if val < info.min or val > info.max:
                raise ValueError("integer out of range")
            return val
        return float(token)
    except ValueError as exc:
        raise ValueError(
            f"{path}: malformed value {token!r} for property {prop_name!r} at row {row_idx}"
        ) from exc


def _read_binary_target(fh, element, count, props, include_lists, path):
    """Read a binary_little_endian target element into a dict of arrays/lists."""
    has_lists = any(is_list for _, is_list, _, _ in props)
    if count == 0:
        out = {}
        for name, is_list, dt1, _ in props:
            if is_list:
                if include_lists:
                    out[name] = []
            else:
                out[name] = np.empty((0,), dtype=dt1)
        return out

    if not has_lists:
        if not props:
            return {}
        struct_dt = np.dtype([(name, dt) for name, _, dt, _ in props], align=False)
        total_bytes = count * struct_dt.itemsize
        raw = np.empty(total_bytes, dtype=np.uint8)
        view = memoryview(raw)
        offset = 0
        while offset < total_bytes:
            got = fh.readinto(view[offset:])
            if not got:
                raise EOFError(
                    f"{path}: truncated binary PLY payload for element {element!r} "
                    f"(read {offset} of {total_bytes} bytes)"
                )
            offset += got
        records = raw.view(struct_dt)
        return {name: records[name] for name, _, _, _ in props}

    out = {}
    specs = []
    for name, is_list, dt1, dt2 in props:
        if is_list:
            c_fmt, c_sz = _DTYPE_TO_STRUCT[dt1]
            item_dtype = np.dtype(dt2)
            if include_lists:
                out[name] = [None] * count
            specs.append((True, name, c_fmt, c_sz, item_dtype, item_dtype.itemsize))
        else:
            s_fmt, s_sz = _DTYPE_TO_STRUCT[dt1]
            out[name] = np.empty(count, dtype=dt1)
            specs.append((False, name, s_fmt, s_sz, None, 0))

    for row_idx in range(count):
        ctx = f"element {element!r} record {row_idx}"
        for is_list, name, s_fmt, sz, item_dtype, item_sz in specs:
            if not is_list:
                out[name][row_idx] = struct.unpack(s_fmt, _read_exact(fh, sz, path, ctx))[0]
            else:
                k = struct.unpack(s_fmt, _read_exact(fh, sz, path, ctx))[0]
                if k < 0:
                    raise ValueError(f"{path}: negative list length {k} in {name!r} ({ctx})")
                raw_items = _read_exact(fh, k * item_sz, path, ctx) if k else b""
                if include_lists:
                    out[name][row_idx] = (
                        np.frombuffer(raw_items, dtype=item_dtype, count=k).copy()
                        if k
                        else np.empty((0,), dtype=item_dtype)
                    )
    return out


def _read_ascii_target(fh, element, count, props, include_lists, path):
    """Read an ASCII target element into a dict of arrays/lists."""
    out = {}
    specs = []
    for name, is_list, dt1, dt2 in props:
        if is_list:
            if include_lists:
                out[name] = [None] * count
            specs.append((True, name, np.dtype(dt1), np.dtype(dt2)))
        else:
            out[name] = np.empty(count, dtype=dt1)
            specs.append((False, name, np.dtype(dt1), None))

    if count == 0:
        return out

    has_lists = any(is_list for is_list, _, _, _ in specs)
    n_props = len(specs)

    for row_idx in range(count):
        raw = fh.readline()
        if not raw:
            raise ValueError(
                f"{path}: truncated ASCII PLY in element {element!r} "
                f"(expected {count} rows, got {row_idx})"
            )
        try:
            tokens = raw.decode("ascii").split()
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"{path}: non-ASCII bytes in element {element!r} at row {row_idx}"
            ) from exc

        if not has_lists:
            if len(tokens) < n_props:
                raise ValueError(
                    f"{path}: short ASCII PLY row {row_idx} in element {element!r} "
                    f"(expected {n_props} values, got {len(tokens)})"
                )
            for col_idx, (_, name, dt, _) in enumerate(specs):
                out[name][row_idx] = _parse_ascii_scalar(tokens[col_idx], dt, path, name, row_idx)
        else:
            pos = 0
            ntok = len(tokens)
            for is_list, name, dt1, dt2 in specs:
                if pos >= ntok:
                    raise ValueError(
                        f"{path}: short ASCII PLY row {row_idx} in element {element!r}"
                    )
                if not is_list:
                    out[name][row_idx] = _parse_ascii_scalar(tokens[pos], dt1, path, name, row_idx)
                    pos += 1
                else:
                    k = _parse_ascii_scalar(tokens[pos], dt1, path, name, row_idx)
                    pos += 1
                    if k < 0:
                        raise ValueError(
                            f"{path}: negative list length {k} for {name!r} at row {row_idx}"
                        )
                    if pos + k > ntok:
                        raise ValueError(
                            f"{path}: truncated list {name!r} at row {row_idx} in element {element!r}"
                        )
                    if include_lists:
                        vals = [
                            _parse_ascii_scalar(tokens[pos + j], dt2, path, name, row_idx)
                            for j in range(k)
                        ]
                        out[name][row_idx] = np.asarray(vals, dtype=dt2)
                    pos += k
    return out


def read_ply(path, element="vertex", include_lists=False):
    """Read one PLY element into a dict of 1D NumPy arrays (and optional list fields)."""
    with open(path, "rb") as fh:
        fmt, elements = _parse_header(fh, path)
        target_idx = None
        for idx, (ename, _, _) in enumerate(elements):
            if ename == element:
                target_idx = idx
                break
        if target_idx is None:
            raise KeyError(f"{path}: PLY element {element!r} not found")

        for ename, count, props in elements[:target_idx]:
            _skip_element(fh, fmt, ename, count, props, path)

        _, target_count, target_props = elements[target_idx]
        if fmt == "binary_little_endian":
            return _read_binary_target(fh, element, target_count, target_props, include_lists, path)
        return _read_ascii_target(fh, element, target_count, target_props, include_lists, path)


def write_ply(path, properties, element="vertex"):
    """Write 1D NumPy scalar properties as a packed little-endian binary PLY file."""
    if not isinstance(element, str) or not element or any(ch.isspace() for ch in element):
        raise ValueError(f"invalid PLY element name {element!r}")

    pairs = list(properties.items()) if isinstance(properties, Mapping) else list(properties)
    if not pairs:
        raise ValueError("write_ply requires at least one property")

    parsed = []
    seen = set()
    n_rows = None
    for raw_name, raw_arr in pairs:
        if not isinstance(raw_name, str) or not raw_name or any(ch.isspace() for ch in raw_name):
            raise ValueError(f"invalid PLY property name {raw_name!r}")
        if raw_name in seen:
            raise ValueError(f"duplicate PLY property name {raw_name!r}")
        seen.add(raw_name)

        arr = np.asarray(raw_arr)
        if arr.ndim != 1:
            raise ValueError(f"property {raw_name!r} must be 1D, got shape {arr.shape}")
        if n_rows is None:
            n_rows = int(arr.shape[0])
        elif arr.shape[0] != n_rows:
            raise ValueError(
                f"property {raw_name!r} has length {arr.shape[0]}, expected {n_rows}"
            )
        mapped = _DTYPE_TO_CANONICAL.get(arr.dtype.newbyteorder("<"))
        if mapped is None:
            raise ValueError(f"unsupported PLY dtype {arr.dtype} for property {raw_name!r}")
        canon, le_code = mapped
        parsed.append((raw_name, canon, le_code, arr))

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element {element} {n_rows}",
        *(f"property {canon} {name}" for name, canon, _, _ in parsed),
        "end_header",
    ]
    header_bytes = ("\n".join(header_lines) + "\n").encode("ascii")

    with open(path, "wb") as fh:
        fh.write(header_bytes)
        if n_rows == 0:
            return
        le_codes = {code for _, _, code, _ in parsed}
        if len(le_codes) == 1:
            # Uniform-dtype checkpoints pack into a 2D array to avoid per-field struct overhead.
            uniform_dt = next(iter(le_codes))
            table = np.empty((n_rows, len(parsed)), dtype=uniform_dt)
            for col_idx, (_, _, _, arr) in enumerate(parsed):
                table[:, col_idx] = arr
            fh.write(table.reshape(-1).view(np.uint8))
        else:
            struct_dt = np.dtype([(name, code) for name, _, code, _ in parsed], align=False)
            records = np.empty(n_rows, dtype=struct_dt)
            for name, _, _, arr in parsed:
                records[name] = arr
            fh.write(records.view(np.uint8))
