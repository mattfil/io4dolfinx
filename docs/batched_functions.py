# # Writing and reading batches of functions
#
# In [Writing a function checkpoint](./writing_functions_checkpoint), we stored one
# function at one time. Here we store a sequence of velocity and pressure fields,
# and read them back using a different number of processes.
#
# We use {py:class}`io4dolfinx.FunctionWriter` and
# {py:class}`io4dolfinx.FunctionReader` to prepare the correspondence between the
# checkpoint and each function space once, then reuse it for every snapshot.
#
# First, we create a mesh, a vector-valued velocity space, and a scalar pressure
# space. The two fields share a mesh but have different DOF maps, as in a
# Taylor-Hood discretization.

# +
import logging
from pathlib import Path

from mpi4py import MPI

import dolfinx
import ipyparallel as ipp
import numpy as np
import pandas as pd

import io4dolfinx

mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 8, 8)
u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,))), name="u")
p = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1)), name="p")
requests = [io4dolfinx.FunctionRequest(u), io4dolfinx.FunctionRequest(p)]
filename = Path("batched_functions.h5")
mesh_filename = Path("batched_mesh.h5")
io4dolfinx.write_mesh(mesh_filename, mesh, backend="h5py", on_input_mesh=True)
# -

# Next, we write three velocity snapshots and two pressure snapshots. A
# {py:class}`io4dolfinx.FunctionRequest` identifies a function and optionally its
# stored name and mesh name. Times are passed to each operation, so the same
# correspondence can be used as new solutions become available.

# +
with io4dolfinx.FunctionWriter(
    filename, requests, backend="h5py", mode=io4dolfinx.FileMode.write, on_input_mesh=True
) as writer:
    for time in (0.0, 0.5, 1.0):
        u.interpolate(lambda x: np.vstack((x[0] + time, x[1] - time)))
        p.interpolate(lambda x: x[0] + x[1] + time)
        writer.write(time, names=["u"] if time == 0.5 else None)
# -

# This is a function-only file. We use `on_input_mesh=True` to read onto the input
# mesh already held in memory; see {ref}`input-ordering`. With the default
# `on_input_mesh=False`, read the mesh from its matching checkpoint first.
# `mode=FileMode.write` replaces a file on the first field actually written;
# all later fields and snapshots append. Entering the context does not write.
# Each write is an ordinary field write: a failure on a later field does not roll
# back earlier writes in the batch.
#
# Fields can have different sampling rates. All ranks must execute the same calls,
# with identical ordered requests, selected names and times.

# +
with io4dolfinx.FunctionReader(filename, requests, backend="h5py") as reader:
    reader.read(0.0)
    reader.read(0.5, names=["u"])
    expected = dolfinx.fem.Function(u.function_space)
    expected.interpolate(lambda x: np.vstack((x[0] + 0.5, x[1] - 0.5)))
    np.testing.assert_allclose(u.x.array, expected.x.array, atol=1e-14)
    reader.read(1.0)
# -

# Every read updates owned values and synchronizes ghosts. Reading several fields
# at a time stages their values before changing the target functions, so a missing
# timestamp leaves the functions unchanged.
#
# ## Reading on a different number of processes
#
# As in [Writing a function checkpoint](./writing_functions_checkpoint), we read
# the mesh from its file before constructing the target function spaces. Here we
# use three MPI processes, and verify both fields against their expressions.


# +
def verify_checkpoint(mesh_filename: Path, filename: Path):
    from mpi4py import MPI

    import dolfinx
    import numpy as np

    import io4dolfinx

    mesh = io4dolfinx.read_mesh(mesh_filename, MPI.COMM_WORLD, backend="h5py")
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,))), name="u")
    p = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1)), name="p")
    with io4dolfinx.FunctionReader(filename, [u, p], backend="h5py") as reader:
        for time in (0.0, 0.5, 1.0):
            reader.read(time, names=["u"] if time == 0.5 else None)
            expected = dolfinx.fem.Function(u.function_space)
            expected.interpolate(lambda x: np.vstack((x[0] + time, x[1] - time)))
            np.testing.assert_allclose(u.x.array, expected.x.array, atol=1e-14)
            pressure_time = 0.0 if time == 0.5 else time
            expected = dolfinx.fem.Function(p.function_space)
            expected.interpolate(lambda x: x[0] + x[1] + pressure_time)
            np.testing.assert_allclose(p.x.array, expected.x.array, atol=1e-14)
    print(f"{MPI.COMM_WORLD.rank + 1}/{MPI.COMM_WORLD.size}: Successfully read both fields")


with ipp.Cluster(engines="mpi", n=3, log_level=logging.ERROR) as cluster:
    query = cluster[:].apply_async(verify_checkpoint, mesh_filename, filename)
    query.wait()
    assert query.successful(), query.error
    print("".join(query.stdout))
# -

# ## Collecting snapshots
#
# To process snapshots without retaining them, call `reader.read(time)` in a loop
# inside the context. The same functions are overwritten each time; copy values
# explicitly if you need to retain them. All ranks must iterate together.
#
# To collect snapshots, `reader.read_times(times)` returns a dictionary of matrices
# shaped `(owned_dofs, number_of_times)`, one per field. Ghost DOFs are omitted
# from the matrices. You can instead supply writable arrays or NumPy memory maps
# through `out`, avoiding an additional matrix allocation.

# +
with io4dolfinx.FunctionReader(filename, [u], backend="h5py") as reader:
    owned = u.function_space.dofmap.index_map.size_local * u.function_space.dofmap.index_map_bs
    basis = np.empty((owned, 3), dtype=u.x.array.dtype)
    snapshots = reader.read_times([1.0, 0.0, 0.5], out={"u": basis})
    assert snapshots["u"] is basis
    print("Owned snapshot matrix:", basis.shape)
# -

# Times preserve the requested order, including repeated times. Functions hold the
# last requested snapshot after collection. At one million owned DOFs per rank,
# 100 float64 snapshots need 800 MB per rank; streaming needs one snapshot per
# function plus correspondence and communication buffers.
#
# {py:func}`io4dolfinx.read_functions` and {py:func}`io4dolfinx.write_functions`
# provide one-call conveniences. Pass `times` to collect snapshots explicitly:

snapshots = io4dolfinx.read_functions(filename, [u], times=[0.0, 0.5, 1.0], backend="h5py")
io4dolfinx.read_functions(filename, requests, time=1.0, backend="h5py")

# ```{note}
# Recreate the reader or writer after changing the partition, topology, function
# spaces or stored DOF maps. Changing function values or geometry alone is allowed.
# Full mixed functions are supported; collapse subfunction views before using them
# as separate requests. See {py:class}`io4dolfinx.FunctionReader` for the full contract.
# ```
#
# ## Measuring reuse
#
# Below, four MPI ranks compare repeated single-function calls with retained
# readers and writers, using two fields and eight snapshots. Timings include the
# initial correspondence setup and ordinary backend file operations. Writes use
# input ordering, and both paths use the same filters and checkpoint format.
# The slowest rank determines each timing; the table reports medians of three
# timed runs after one warm-up. Results depend on the mesh, backend and machine.


# +
def benchmark(directory):
    from pathlib import Path

    from mpi4py import MPI

    import dolfinx
    import numpy as np

    import io4dolfinx

    comm = MPI.COMM_WORLD
    mesh = dolfinx.mesh.create_unit_square(comm, 48, 48)
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,))), name="u")
    p = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("Lagrange", 1)), name="p")
    times = np.arange(8, dtype=float)
    rows = []
    for repeat in range(-1, 3):
        order = (False, True) if repeat % 2 else (True, False)
        for reuse in order:
            path = Path(directory) / f"reuse-{int(reuse)}.h5"
            comm.barrier()
            start = MPI.Wtime()
            if reuse:
                with io4dolfinx.FunctionWriter(
                    path, [u, p], backend="h5py", mode=io4dolfinx.FileMode.write, on_input_mesh=True
                ) as writer:
                    for time in times:
                        u.x.array[:] = time
                        p.x.array[:] = time + 1
                        writer.write(time)
            else:
                for index, time in enumerate(times):
                    u.x.array[:] = time
                    p.x.array[:] = time + 1
                    for field in (u, p):
                        mode = (
                            io4dolfinx.FileMode.write
                            if index == 0 and field is u
                            else io4dolfinx.FileMode.append
                        )
                        io4dolfinx.write_function(
                            path, field, time=time, backend="h5py", mode=mode, on_input_mesh=True
                        )
            write = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
            comm.barrier()
            start = MPI.Wtime()
            if reuse:
                with io4dolfinx.FunctionReader(path, [u, p], backend="h5py") as reader:
                    for time in times:
                        reader.read(time)
            else:
                for time in times:
                    for field in (u, p):
                        io4dolfinx.read_function(path, field, time=time, backend="h5py")
            read = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
            np.testing.assert_allclose(u.x.array, times[-1])
            np.testing.assert_allclose(p.x.array, times[-1] + 1)
            if comm.rank == 0:
                if repeat >= 0:
                    rows.append(
                        {
                            "mode": "reused" if reuse else "single calls",
                            "write (ms)": 1000 * write,
                            "read (ms)": 1000 * read,
                        }
                    )
                path.unlink()
            comm.barrier()
    return rows


directory = Path("function_io_benchmark").absolute()
directory.mkdir(exist_ok=True)
with ipp.Cluster(engines="mpi", n=4, log_level=logging.ERROR) as cluster:
    query = cluster[:].apply_async(benchmark, directory)
    query.wait()
    assert query.successful(), query.error
    rows = next(result for result in query.get() if result)
directory.rmdir()
results = pd.DataFrame(rows).groupby("mode").median()
results.round(2)
# -
