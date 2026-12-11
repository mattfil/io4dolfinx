# Copyright (C) 2026
# SPDX-License-Identifier: MIT

"""Reusable checkpoint correspondence and heterogeneous function batches.

Correspondence is bound to the file, stored field, target space and partition.
Times belong to read/write operations, not to the correspondence. No backend file
handles are retained: backend methods keep their existing open/close behaviour.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

from mpi4py import MPI

import dolfinx
import fenicsx_compat
import numpy as np

from .backends import FileMode, ReadMode, get_backend, get_mesh_name, with_mesh_name
from .comm_helpers import all_to_all, numpy_to_mpi, run_on_all, send_and_recv_cell_perm
from .format import check_appendable, check_readable, object_metadata
from .utils import (
    check_file_exists,
    compute_dofmap_pos,
    compute_insert_position,
    compute_local_range,
    index_owner,
    unroll_insert_position,
)
from .writers import prepare_functiondata_for_storage as create_function_data

__all__ = [
    "FunctionRequest",
    "FunctionReader",
    "FunctionWriter",
    "read_functions",
    "write_functions",
]


@dataclass(frozen=True)
class FunctionRequest:
    """A field and its in-memory function, shared by the read and write interfaces.

    Args:
        function: Function to fill or write. Uncollapsed subfunction views are not
            accepted; use a full function or a collapsed subfunction.
        name: Stored field name; defaults to the function's name when the batch is created.
        mesh_name: Stored mesh name; defaults to the batch's mesh name.

    A request contains no times. Different fields may have different spaces, but
    every function in a batch must use the same MPI communicator (or a congruent one).
    """

    function: dolfinx.fem.Function
    name: str | None = None
    mesh_name: str | None = None


class _IndexExchange:
    """Request indices once, then reuse the reverse graph to exchange only values."""

    def __init__(self, comm, owners, indices, stack, start):
        # A cell dofmap repeats shared DOFs; request each source value only once.
        indices, first, self.expand = np.unique(indices, return_index=True, return_inverse=True)
        owners = owners[first]
        self.start = start
        destinations, counts = np.unique(owners, return_counts=True)
        self.counts = counts.astype(np.int32)
        self.insert = compute_insert_position(owners, destinations, self.counts)
        forward = comm.Create_dist_graph(
            [comm.rank], [len(destinations)], destinations.tolist(), reorder=False
        )
        try:
            sources, destinations, _ = forward.Get_dist_neighbors()
            self.incoming_counts = np.zeros(len(sources), dtype=np.int32)
            all_to_all(forward, self.counts, self.incoming_counts)
            packed = np.empty(len(indices), dtype=np.int64)
            packed[self.insert] = indices
            self.indices = np.empty(int(self.incoming_counts.sum()), dtype=np.int64)
            forward.Neighbor_alltoallv(
                [packed, self.counts, MPI.INT64_T],
                [self.indices, self.incoming_counts, MPI.INT64_T],
            )
            self.reverse = comm.Create_dist_graph_adjacent(destinations, sources, reorder=False)
            stack.callback(self.reverse.Free)
        finally:
            forward.Free()
        self.comm = comm
        self.local = self.indices - start
        self.minimum = int(self.local.min()) if self.local.size else 0
        self.maximum = int(self.local.max()) if self.local.size else -1

    def exchange(self, values, start):
        valid = start == self.start and self.minimum >= 0 and self.maximum < len(values)
        if not self.comm.allreduce(valid, op=MPI.LAND):
            raise ValueError("Checkpoint values do not match the prepared correspondence")
        received = np.empty(len(self.insert), dtype=values.dtype)
        mpi_type = numpy_to_mpi[np.dtype(values.dtype.str).type]
        self.reverse.Neighbor_alltoallv(
            [np.ascontiguousarray(values[self.local]), self.incoming_counts, mpi_type],
            [received, self.counts, mpi_type],
        )
        return received[self.insert][self.expand]


class _ReadMesh:
    """Cell correspondence shared only by fields on the same target mesh/namespace."""

    def __init__(self, backend, filename, mesh, args):
        self.comm = mesh.comm
        self.num_cells = mesh.topology.index_map(mesh.topology.dim).size_global
        num_owned = mesh.topology.index_map(mesh.topology.dim).size_local
        cells = mesh.topology.original_cell_index[:num_owned]
        perms = fenicsx_compat.cell_permutation_info(mesh.topology)[:num_owned]
        owners = self.owners(backend, cells, self.num_cells)
        self.cells, self.perms = send_and_recv_cell_perm(cells, perms, owners, self.comm)
        self.start = (
            compute_local_range(self.comm, self.num_cells)[0]
            if backend.read_mode == ReadMode.parallel
            else 0
        )
        self._input_perms = None
        self.backend, self.filename, self.args = backend, filename, args

    def owners(self, backend, indices, num_global):
        if backend.read_mode == ReadMode.parallel:
            return index_owner(self.comm, indices, num_global)
        if backend.read_mode == ReadMode.serial:
            return np.zeros(len(indices), dtype=np.int32)
        raise NotImplementedError(f"{backend.read_mode} not implemented")

    def input_perms(self):
        if self._input_perms is None:
            self._input_perms = run_on_all(
                self.comm, lambda: self.backend.read_cell_perms(self.comm, self.filename, self.args)
            )
        return self._input_perms


def _transformation_blocks(V, offset=0):
    """Transform mixed elements through their subelements, as DOLFINx does in C++.

    Direct FiniteElement.Tt_apply accesses the underlying Basix element, which a
    mixed element does not have. A mixed cell's DOFs are contiguous subelement
    blocks. Construct these slices once, without collapsing or splitting vectors.
    """
    if V.ufl_element().is_mixed:
        blocks = []
        for i in range(V.element.num_sub_elements):
            sub = V.sub(i)
            blocks.extend(_transformation_blocks(sub, offset))
            offset += sub.element.space_dimension
        return blocks
    if V.element.needs_dof_transformations:
        return [(slice(offset, offset + V.element.space_dimension), V.element, V.dofmap.bs)]
    return []


class _ReadField:
    def __init__(self, batch, request, args, mesh_data, positions):
        self.request, self.args, self.mesh_data = request, args, mesh_data
        self.backend, self.filename, self.comm = batch.backend, batch.filename, batch.comm
        function = request.function
        V = function.function_space
        check_readable(
            object_metadata(self.backend, self.filename, self.comm, "function", request.name, args),
            f"Function '{request.name}' in {self.filename}",
        )
        dmap = run_on_all(
            self.comm,
            lambda: self.backend.read_dofmap(self.filename, self.comm, request.name, args),
        )
        lengths = np.diff(dmap.offsets)
        self.width = V.dofmap.list.shape[1] * V.dofmap.bs
        expected_cells = (
            compute_local_range(self.comm, mesh_data.num_cells)[1] - mesh_data.start
            if self.backend.read_mode == ReadMode.parallel
            else (mesh_data.num_cells if self.comm.rank == 0 else 0)
        )
        compatible = len(lengths) == expected_cells and bool(np.all(lengths == self.width))
        if not self.comm.allreduce(compatible, op=MPI.LAND):
            raise ValueError(f"Stored dofmap for '{request.name}' does not match the target space")
        num_global = V.dofmap.index_map.size_global * V.dofmap.index_map_bs
        indices = np.asarray(dmap.array, dtype=np.int64)
        valid = bool(np.all((indices >= 0) & (indices < num_global)))
        if not self.comm.allreduce(valid, op=MPI.LAND):
            raise ValueError(f"Stored dofs for '{request.name}' do not match the target space")
        start = (
            compute_local_range(self.comm, num_global)[0]
            if self.backend.read_mode == ReadMode.parallel
            else 0
        )
        self.blocks = _transformation_blocks(V)
        local_cells, dof_pos = positions
        cells = V.mesh.topology.original_cell_index[local_cells]
        owners = mesh_data.owners(self.backend, cells, mesh_data.num_cells)
        cell_start = mesh_data.start * self.width
        with ExitStack() as lookup_stack:
            cells_to_target = _IndexExchange(
                self.comm,
                owners,
                cells * self.width + dof_pos,
                batch.stack if self.blocks else lookup_stack,
                cell_start,
            )
            # Resolve each target DOF to its stored DOF number during setup. When
            # transforms are required, each snapshot still needs whole cell rows.
            self.cells_to_target = cells_to_target if self.blocks else None
            if self.cells_to_target is None:
                indices = cells_to_target.exchange(indices, cell_start)

        owners = mesh_data.owners(self.backend, indices, num_global)
        self.values_exchange = _IndexExchange(self.comm, owners, indices, batch.stack, start)
        if self.blocks:
            local_input_cells = mesh_data.cells - mesh_data.start
            self.input_perms = mesh_data.input_perms()[local_input_cells]
            self.order = unroll_insert_position(local_input_cells, self.width)
            self.inverse = np.argsort(self.order)

    def read(self, time):
        values, start = run_on_all(
            self.comm,
            lambda: self.backend.read_dofs(
                self.filename, self.comm, self.request.name, time, self.args
            ),
        )
        target_dtype = self.request.function.x.array.dtype
        if not np.can_cast(values.dtype, target_dtype, casting="same_kind"):
            raise ValueError(f"Cannot read {values.dtype} values into {target_dtype}")
        values = self.values_exchange.exchange(values, start)
        if self.cells_to_target is None:
            return values

        ordered = values[self.order].copy()
        rows = ordered.reshape(-1, self.width)
        for selection, element, bs in self.blocks:
            block = np.ascontiguousarray(rows[:, selection]).reshape(-1)
            if block.size:
                element.Tt_apply(block, self.input_perms, bs)
                element.Tt_inv_apply(block, self.mesh_data.perms, bs)
                rows[:, selection] = block.reshape(rows.shape[0], selection.stop - selection.start)
        return self.cells_to_target.exchange(
            ordered[self.inverse], self.mesh_data.start * self.width
        )


class _FunctionBatch:
    def __init__(self, filename, requests, backend, backend_args, mesh_name):
        self.filename = Path(filename)
        self.backend = get_backend(backend)
        self.args = self.backend.get_default_backend_args(with_mesh_name(backend_args, mesh_name))
        self.requests = tuple(
            request if isinstance(request, FunctionRequest) else FunctionRequest(request)
            for request in requests
        )
        if not self.requests:
            raise ValueError("At least one function is required")
        self.requests = tuple(
            replace(request, name=request.function.name if request.name is None else request.name)
            for request in self.requests
        )
        self.comm = self.requests[0].function.function_space.mesh.comm
        self.stack = ExitStack()
        self.active = False
        self.closed = False
        self._spaces = tuple(request.function.function_space for request in self.requests)
        self._arrays = tuple(
            (r.function.x.array.size, r.function.x.array.dtype) for r in self.requests
        )

    def _validate(self):
        names = [request.name for request in self.requests]
        if len(set(names)) != len(names):
            raise ValueError("Function names must be unique within a batch")
        if len({id(r.function) for r in self.requests}) != len(self.requests):
            raise ValueError("Each request must have a distinct target function")
        for request in self.requests:
            V = request.function.function_space
            if MPI.Comm.Compare(self.comm, V.mesh.comm) not in (MPI.IDENT, MPI.CONGRUENT):
                raise ValueError("All functions must use the same or congruent MPI communicators")
            if V.component():
                raise ValueError("Uncollapsed subfunction views are not supported; collapse first")
            owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
            if request.function.x.array.size < owned:
                raise ValueError("Function vector does not match its space")

    def _agree(self, value):
        values = self.comm.allgather(value)
        if any(other != values[0] for other in values[1:]):
            raise ValueError("Batch requests and operations must be identical on every MPI rank")

    def _arguments(self, request):
        return self.args if request.mesh_name is None else self.args | {"name": request.mesh_name}

    def __enter__(self) -> Self:
        if self.closed or self.active:
            raise RuntimeError("A function batch may only be entered once")
        run_on_all(self.comm, self._validate)
        self._agree(
            (
                str(self.filename.absolute()),
                getattr(self.backend, "__name__", None),
                tuple(
                    (
                        r.name,
                        get_mesh_name(self._arguments(r)),
                        str(r.function.x.array.dtype),
                        str(r.function.function_space.ufl_element()),
                    )
                    for r in self.requests
                ),
            )
        )
        self.active = True
        try:
            self._prepare()
        except BaseException:
            self.close()
            raise
        return self

    def _prepare(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        """Release cached MPI communicators. Collective; safe to call more than once."""
        self.stack.close()
        if hasattr(self, "fields"):
            self.fields.clear()
        self.active, self.closed = False, True

    def __exit__(self, *exc):
        self.close()

    def _operation(self, time, names):
        def validate():
            if not self.active:
                raise RuntimeError("Use a function batch inside its with context")
            for r, space, array in zip(self.requests, self._spaces, self._arrays):
                if (
                    r.function.function_space is not space
                    or (r.function.x.array.size, r.function.x.array.dtype) != array
                ):
                    raise ValueError("The function space or vector changed; recreate the batch")
            selected = tuple(r.name for r in self.requests) if names is None else tuple(names)
            if len(set(selected)) != len(selected) or not set(selected) <= {
                r.name for r in self.requests
            }:
                raise ValueError("Select distinct field names registered in this batch")
            value = float(time)
            if not np.isfinite(value):
                raise ValueError("Time must be finite")
            return value, selected

        time, selected = run_on_all(self.comm, validate)
        self._agree((time, selected))
        return time, [r for r in self.requests if r.name in selected]


class FunctionReader(_FunctionBatch):
    """Read many snapshots using correspondence prepared once per stored field.

    Use as a context manager on every rank. ``requests`` is a sequence of
    :class:`FunctionRequest` or full DOLFINx functions. Fields may use different
    spaces and mesh namespaces. Field names must be unique within the batch.

    The stored dofmaps, target meshes, topology, partition, spaces and numbering
    must remain unchanged during the context. Geometry and function values may
    change. A new partition or a replacement checkpoint requires a new reader.
    The context owns MPI communicators; it does not retain backend file handles.

    Args:
        filename: Checkpoint to read.
        requests: Functions and optional stored names/mesh names.
        backend: Checkpoint backend, e.g. ``h5py`` or ``adios2``.
        backend_args: Arguments forwarded to the backend.
        mesh_name: Default mesh namespace for the requests.
    """

    def __init__(
        self,
        filename: Path | str,
        requests: Sequence[FunctionRequest | dolfinx.fem.Function],
        *,
        backend: str | None = None,
        backend_args: dict[str, Any] | None = None,
        mesh_name: str | None = None,
    ):
        super().__init__(filename, requests, backend, backend_args, mesh_name)

    def _prepare(self):
        check_file_exists(self.filename)
        self.fields = {}
        meshes, positions = {}, {}
        for request in self.requests:
            V = request.function.function_space
            key = id(V)
            if key not in positions:
                positions[key] = run_on_all(self.comm, lambda: compute_dofmap_pos(V))
            args = self._arguments(request)
            mesh_key = (id(V.mesh), get_mesh_name(args))
            if mesh_key not in meshes:
                meshes[mesh_key] = _ReadMesh(self.backend, self.filename, V.mesh, args)
            self.fields[request.name] = _ReadField(
                self, request, args, meshes[mesh_key], positions[key]
            )

    def read(self, time: float = 0.0, *, names: Sequence[str] | None = None) -> None:
        """Fill selected functions at ``time`` and update ghosts on every snapshot.

        Omit ``names`` to read all fields. All ranks must select the same fields
        and time. A missing snapshot leaves the target functions unchanged.
        """
        time, selected = self._operation(time, names)
        # Read all fields first, so a missing time cannot leave partially updated functions.
        data = [(r, self.fields[r.name].read(time)) for r in selected]
        for request, owned in data:
            request.function.x.array[: len(owned)] = owned
            request.function.x.scatter_forward()

    def read_times(
        self,
        times: Sequence[float],
        *,
        out: Mapping[str, np.ndarray] | None = None,
        names: Sequence[str] | None = None,
    ) -> dict[str, np.ndarray]:
        """Collect owned DOFs in columns, returning a dictionary keyed by field name.

        ``out`` may provide writable arrays or memory maps with shape
        ``(owned_dofs, len(times))``. If omitted, arrays are allocated explicitly
        by this method. Ghost values are updated in the functions but not stored
        in these matrices. For streaming, call :meth:`read` in a loop instead.
        """
        _, selected = self._operation(0.0, names)

        def validate_times():
            values = tuple(float(t) for t in times)
            if not all(np.isfinite(t) for t in values):
                raise ValueError("Times must be finite")
            return values

        times = run_on_all(self.comm, validate_times)
        self._agree(times)

        def buffers():
            result = {}
            if out is not None and set(out) != {r.name for r in selected}:
                raise ValueError("Output keys must match the selected field names")
            for request in selected:
                V = request.function.function_space
                size = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
                shape = (size, len(times))
                array = (
                    np.empty(shape, dtype=request.function.x.array.dtype)
                    if out is None
                    else out[request.name]
                )
                if (
                    array.shape != shape
                    or not array.flags.writeable
                    or not np.can_cast(request.function.x.array.dtype, array.dtype, casting="safe")
                ):
                    raise ValueError(
                        f"Output for '{request.name}' must be writable with shape {shape} "
                        "and a compatible dtype"
                    )
                result[request.name] = array
            return result

        result = run_on_all(self.comm, buffers)
        for column, time in enumerate(times):
            self.read(time, names=names)
            for request in selected:
                result[request.name][:, column] = request.function.x.array[
                    : result[request.name].shape[0]
                ]
        return result


class FunctionWriter(_FunctionBatch):
    """Write snapshots incrementally, preparing static function layouts once.

    Requests follow :class:`FunctionReader`. Function values may change between
    calls, but spaces, meshes, partition and input numbering must remain fixed.
    With ``on_input_mesh=True`` the input-order redistribution is prepared once.
    ``mode=FileMode.write`` truncates only on the first field actually written;
    subsequent fields and snapshots append. Entering the context does not write.

    A heterogeneous write is a sequence of ordinary field writes, not a file
    transaction: a failure on a later field does not undo earlier fields.
    """

    def __init__(
        self,
        filename: Path | str,
        requests: Sequence[FunctionRequest | dolfinx.fem.Function],
        *,
        mode: FileMode = FileMode.append,
        on_input_mesh: bool = False,
        backend: str | None = None,
        backend_args: dict[str, Any] | None = None,
        mesh_name: str | None = None,
    ):
        super().__init__(filename, requests, backend, backend_args, mesh_name)
        self.mode = mode
        self.on_input_mesh = on_input_mesh

    def _prepare(self):
        if self.mode not in (FileMode.write, FileMode.append):
            raise ValueError("FunctionWriter mode must be write or append")
        self._agree((self.mode.value, self.on_input_mesh))
        layouts = {}
        self.fields = {}
        for request in self.requests:
            if self.mode == FileMode.append:
                args = self._arguments(request)
                for kind, name in (("mesh", None), ("function", request.name)):
                    check_appendable(
                        object_metadata(self.backend, self.filename, self.comm, kind, name, args),
                        f"{kind} '{name}' in {self.filename}",
                    )
            key = id(request.function.function_space)
            if key not in layouts:
                layout = create_function_data(
                    request.function, request.name, on_input_mesh=self.on_input_mesh
                )
                layouts[key] = replace(layout, values=np.empty(0, dtype=layout.values.dtype))
            self.fields[request.name] = replace(layouts[key], name=request.name)

    def write(self, time: float = 0.0, *, names: Sequence[str] | None = None) -> None:
        """Write the current owned values of selected fields at ``time``.

        All ranks must call with the same time/selection. Different selections
        on different calls allow fields to have different sampling rates.
        """
        time, selected = self._operation(time, names)
        for request in selected:
            template = self.fields[request.name]
            size = template.dof_range[1] - template.dof_range[0]
            data = replace(template, values=request.function.x.array[:size].copy())
            self.backend.write_function(
                self.filename, self.comm, data, time, self.mode, self._arguments(request)
            )
            self.mode = FileMode.append


def read_functions(
    filename: Path | str,
    requests: Sequence[FunctionRequest | dolfinx.fem.Function],
    time: float = 0.0,
    *,
    times: Sequence[float] | None = None,
    out: Mapping[str, np.ndarray] | None = None,
    backend: str | None = None,
    backend_args: dict[str, Any] | None = None,
    mesh_name: str | None = None,
) -> dict[str, np.ndarray] | None:
    """Read a heterogeneous batch once, or collect ``times`` into snapshot matrices.

    Without ``times``, fill the supplied functions at ``time`` and return ``None``.
    With ``times``, return owned-DOF matrices, one per field, using ``out`` if supplied.
    For incremental or streaming reads, retain a :class:`FunctionReader` context.
    """
    if times is None and out is not None:
        raise ValueError("out requires times")
    with FunctionReader(
        filename, requests, backend=backend, backend_args=backend_args, mesh_name=mesh_name
    ) as reader:
        if times is None:
            reader.read(time)
            return None
        return reader.read_times(times, out=out)


def write_functions(
    filename: Path | str,
    requests: Sequence[FunctionRequest | dolfinx.fem.Function],
    time: float = 0.0,
    *,
    mode: FileMode = FileMode.append,
    on_input_mesh: bool = False,
    backend: str | None = None,
    backend_args: dict[str, Any] | None = None,
    mesh_name: str | None = None,
) -> None:
    """Write a heterogeneous batch at one time using the standard checkpoint format.

    For repeated writes without rebuilding layout correspondence, retain a
    :class:`FunctionWriter` context and update its functions before each write.
    """
    with FunctionWriter(
        filename,
        requests,
        mode=mode,
        on_input_mesh=on_input_mesh,
        backend=backend,
        backend_args=backend_args,
        mesh_name=mesh_name,
    ) as writer:
        writer.write(time)
