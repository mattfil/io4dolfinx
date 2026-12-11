"""Reusable correspondence, heterogeneous fields, and snapshot collection."""

import importlib.util

from mpi4py import MPI

import basix.ufl
import dolfinx
import numpy as np
import pytest

import io4dolfinx as io
from io4dolfinx import function_io

BACKENDS = ["h5py", "h5py-serial"]
if importlib.util.find_spec("adios2") is not None:
    import adios2

    BACKENDS.append("adios2-serial")
    if adios2.is_built_with_mpi:
        BACKENDS.append("adios2")


@pytest.fixture(params=BACKENDS)
def batch_backend(request):
    try:
        io.get_backend(request.param)
    except ImportError as exc:
        pytest.skip(f"Backend unavailable in this installation: {exc}")
    return request.param


def make_fields(mesh, dtype=np.float64):
    velocity = dolfinx.fem.functionspace(mesh, ("Lagrange", 2, (2,)))
    pressure = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    return (
        dolfinx.fem.Function(velocity, name="u", dtype=dtype),
        dolfinx.fem.Function(pressure, name="p", dtype=dtype),
    )


def fill(function, time):
    shape = function.ufl_shape

    def expression(x):
        value = x[0] + 2 * x[1] + time
        if np.issubdtype(function.x.array.dtype, np.complexfloating):
            value = value + 1j * (x[0] - x[1] - time)
        return np.vstack((value, 2 * value)) if shape else value

    function.interpolate(expression)
    return function


def assert_field(function, time):
    expected = fill(
        dolfinx.fem.Function(function.function_space, dtype=function.x.array.dtype), time
    )
    # Include ghosts, which must be synchronized after each read.
    np.testing.assert_allclose(function.x.array, expected.x.array, atol=2e-13)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("on_input_mesh", [False, True])
def test_heterogeneous_incremental(shared_tmp_path, batch_backend, dtype, on_input_mesh):
    filename = shared_tmp_path / "batch.h5"
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 3)
    fields = make_fields(mesh, dtype)
    io.write_mesh(filename, mesh, backend=batch_backend, on_input_mesh=on_input_mesh)
    with io.FunctionWriter(
        filename, fields, backend=batch_backend, on_input_mesh=on_input_mesh
    ) as writer:
        for time in (0.0, 1.0, 2.0):
            for u in fields:
                fill(u, time)
            writer.write(time, names=["u"] if time == 1.0 else None)
    # Read on a freshly reconstructed mesh (default numbering) or the input mesh.
    target = mesh if on_input_mesh else io.read_mesh(filename, mesh.comm, backend=batch_backend)
    u, p = make_fields(target, dtype)
    with io.FunctionReader(filename, [u, p], backend=batch_backend) as reader:
        reader.read(0.0)
        assert_field(u, 0.0)
        assert_field(p, 0.0)
        reader.read(1.0, names=["u"])
        assert_field(u, 1.0)
        assert_field(p, 0.0)
        saved = u.x.array.copy(), p.x.array.copy()
        with pytest.raises((ValueError, RuntimeError, KeyError)):
            reader.read(1.0)
        np.testing.assert_array_equal(u.x.array, saved[0])
        np.testing.assert_array_equal(p.x.array, saved[1])
        reader.read(2.0)
        assert_field(u, 2.0)
        assert_field(p, 2.0)
    with pytest.raises(RuntimeError, match="context"):
        reader.read(0.0)
    reader.close()


@pytest.mark.parametrize("on_input_mesh", [False, True])
@pytest.mark.parametrize("family, degree", [("Lagrange", 2), ("DG", 1), ("N1curl", 2), ("RT", 2)])
def test_reuse_and_orientation(
    shared_tmp_path, batch_backend, on_input_mesh, family, degree, monkeypatch
):
    filename = shared_tmp_path / "orient.h5"
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 4, 4)
    V = dolfinx.fem.functionspace(mesh, (family, degree))
    u = dolfinx.fem.Function(V, name="u")

    # Vector-valued Piola elements have a vector expression even though dofmap.bs=1.
    def expression(x, t):
        return x[0] + t if not u.ufl_shape else np.vstack((x[1] + t, x[0] - 2 * t))

    original_prepare = function_io.create_function_data
    preparations = []

    def prepare(*args, **kwargs):
        preparations.append(1)
        return original_prepare(*args, **kwargs)

    monkeypatch.setattr(function_io, "create_function_data", prepare)
    io.write_mesh(filename, mesh, backend=batch_backend, on_input_mesh=on_input_mesh)
    with io.FunctionWriter(
        filename, [u], backend=batch_backend, on_input_mesh=on_input_mesh
    ) as writer:
        for time in (0.0, 0.5, 1.0):
            u.interpolate(lambda x: expression(x, time))
            writer.write(time)
    assert len(preparations) == 1
    target = mesh if on_input_mesh else io.read_mesh(filename, mesh.comm, backend=batch_backend)
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(target, (family, degree)), name="u")
    backend = io.get_backend(batch_backend)
    original_read = backend.read_dofmap
    reads = []

    def read_dofmap(*args, **kwargs):
        reads.append(1)
        return original_read(*args, **kwargs)

    monkeypatch.setattr(backend, "read_dofmap", read_dofmap)
    with io.FunctionReader(filename, [v], backend=batch_backend) as reader:
        # Index requests and graph construction must finish before value application.
        def no_setup(*args, **kwargs):
            raise AssertionError("Correspondence was rebuilt during a snapshot read")

        exchange = function_io._IndexExchange.exchange
        exchanges = []

        def exchange_values(*args, **kwargs):
            exchanges.append(1)
            return exchange(*args, **kwargs)

        monkeypatch.setattr(function_io._IndexExchange, "exchange", exchange_values)
        monkeypatch.setattr(function_io, "_IndexExchange", no_setup)
        expected_exchanges = 2 if family in ("N1curl", "RT") else 1
        for time in (1.0, 0.0, 0.5):
            exchanges.clear()
            reader.read(time)
            assert len(exchanges) == expected_exchanges
            expected = dolfinx.fem.Function(v.function_space)
            expected.interpolate(lambda x: expression(x, time))
            np.testing.assert_allclose(v.x.array, expected.x.array, atol=2e-13)
    assert len(reads) == 1


def test_collection_and_convenience(shared_tmp_path, batch_backend):
    filename = shared_tmp_path / "columns.h5"
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 3, 3)
    u, p = make_fields(mesh)
    requests = [io.FunctionRequest(u, name="velocity"), io.FunctionRequest(p, name="pressure")]
    # write mode applies only to the first field, not to every field or snapshot.
    with io.FunctionWriter(
        filename, requests, backend=batch_backend, mode=io.FileMode.write, on_input_mesh=True
    ) as writer:
        assert not filename.exists()
        for time in (0.0, 1.0, 2.0):
            fill(u, time)
            fill(p, time)
            writer.write(time)
    times = [2.0, 0.0, 2.0, 1.0]
    matrices = io.read_functions(filename, requests, times=times, backend=batch_backend)
    assert matrices is not None
    for request in requests:
        V = request.function.function_space
        owned = V.dofmap.index_map.size_local * V.dofmap.index_map_bs
        matrix = matrices[request.name]
        assert matrix.shape == (owned, len(times))
        for column, time in enumerate(times):
            expected = fill(dolfinx.fem.Function(V), time)
            np.testing.assert_allclose(matrix[:, column], expected.x.array[:owned], atol=1e-14)
    buffers = {key: np.empty_like(value) for key, value in matrices.items()}
    returned = io.read_functions(
        filename, requests, times=times, out=buffers, backend=batch_backend
    )
    for key in buffers:
        assert returned[key] is buffers[key]
        np.testing.assert_array_equal(returned[key], matrices[key])
    with io.FunctionReader(filename, requests, backend=batch_backend) as reader:
        with pytest.raises(ValueError, match="Output keys"):
            reader.read_times(times, out={})
        bad = dict(buffers)
        bad["velocity"] = bad["velocity"][:, :1]
        with pytest.raises(ValueError, match="shape"):
            reader.read_times(times, out=bad)
        empty = reader.read_times([])
        assert empty["velocity"].shape[1] == 0
    for function in (u, p):
        fill(function, 3.0)
    io.write_functions(filename, requests, time=3.0, backend=batch_backend, on_input_mesh=True)
    io.read_functions(filename, requests, time=0.0, backend=batch_backend)
    assert_field(u, 0.0)
    assert_field(p, 0.0)


@pytest.mark.parametrize("on_input_mesh", [False, True])
@pytest.mark.parametrize("kind", ["Taylor-Hood", "Darcy"])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_full_mixed_function(shared_tmp_path, batch_backend, on_input_mesh, kind, dtype):
    filename = shared_tmp_path / "mixed.h5"
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 3, 3)
    velocity = (
        basix.ufl.element("Lagrange", mesh.basix_cell(), 2, shape=(2,))
        if kind == "Taylor-Hood"
        else basix.ufl.element("RT", mesh.basix_cell(), 2)
    )
    pressure = basix.ufl.element(
        "Lagrange" if kind == "Taylor-Hood" else "DG", mesh.basix_cell(), 1
    )
    element = basix.ufl.mixed_element([velocity, pressure])
    V = dolfinx.fem.functionspace(mesh, element)
    u = dolfinx.fem.Function(V, name="mixed", dtype=dtype)
    io.write_mesh(filename, mesh, backend=batch_backend, on_input_mesh=on_input_mesh)
    with io.FunctionWriter(
        filename, [u], backend=batch_backend, on_input_mesh=on_input_mesh
    ) as writer:
        for time in (0.0, 1.0):
            for i in (0, 1):
                sub = u.sub(i)
                # Subfunction views are filled by DOLFINx but only the full vector is written.
                fill(sub, time)
            writer.write(time)
    target = mesh if on_input_mesh else io.read_mesh(filename, mesh.comm, backend=batch_backend)
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(target, element), name="mixed", dtype=dtype)
    with io.FunctionReader(filename, [v], backend=batch_backend) as reader:
        for time in (1.0, 0.0):
            reader.read(time)
            for i in (0, 1):
                assert_field(v.sub(i).collapse(), time)
    with pytest.raises(ValueError, match="collapse"):
        with io.FunctionWriter(filename, [u.sub(0)], backend=batch_backend):
            pass


def test_validation(shared_tmp_path, batch_backend):
    filename = shared_tmp_path / "validate.h5"
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    u, p = make_fields(mesh)
    with pytest.raises(ValueError, match="At least"):
        io.FunctionWriter(filename, [], backend=batch_backend)
    with pytest.raises(ValueError, match="unique"):
        with io.FunctionWriter(filename, [u, u], backend=batch_backend):
            pass
    with io.FunctionWriter(
        filename, [u, p], backend=batch_backend, mode=io.FileMode.write
    ) as writer:
        with pytest.raises(ValueError, match="field names"):
            writer.write(0.0, names=["absent"])
        writer.write(0.0)
        with pytest.raises(RuntimeError, match="once"):
            writer.__enter__()
    with pytest.raises(RuntimeError, match="context"):
        writer.write(1.0)
    if MPI.COMM_WORLD.size > 1:
        with io.FunctionWriter(filename, [u, p], backend=batch_backend) as writer:
            with pytest.raises(ValueError, match="identical"):
                writer.write(1.0, names=["u"] if mesh.comm.rank else ["p"])
    # A same-named field on the wrong target element is rejected before transfers.
    q = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0)), name="u")
    with pytest.raises(ValueError, match="dofmap"):
        with io.FunctionReader(filename, [q], backend=batch_backend):
            pass


def test_different_mesh_names(shared_tmp_path, batch_backend):
    filename = shared_tmp_path / "meshes.h5"
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 3, 3)
    other = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    u = make_fields(mesh)[0]
    p = make_fields(other)[1]
    fill(u, 1.0)
    fill(p, 2.0)
    requests = [io.FunctionRequest(u, mesh_name="first"), io.FunctionRequest(p, mesh_name="second")]
    io.write_functions(
        filename, requests, backend=batch_backend, mode=io.FileMode.write, on_input_mesh=True
    )
    u.x.array[:] = 0
    p.x.array[:] = 0
    io.read_functions(filename, requests, backend=batch_backend)
    assert_field(u, 1.0)
    assert_field(p, 2.0)


def test_n_to_m(shared_tmp_path, batch_backend):
    """One rank writes; all ranks restore, then the reverse direction."""
    comm = MPI.COMM_WORLD
    filename = shared_tmp_path / "one_to_many.h5"
    if comm.rank == 0:
        mesh = dolfinx.mesh.create_unit_square(MPI.COMM_SELF, 4, 4)
        u, p = make_fields(mesh)
        io.write_mesh(filename, mesh, backend=batch_backend)
        with io.FunctionWriter(filename, [u, p], backend=batch_backend) as writer:
            for time in (0.0, 1.0):
                fill(u, time)
                fill(p, time)
                writer.write(time)
    comm.barrier()
    mesh = io.read_mesh(filename, comm, backend=batch_backend)
    fields = make_fields(mesh)
    with io.FunctionReader(filename, fields, backend=batch_backend) as reader:
        for time in (1.0, 0.0):
            reader.read(time)
            for u in fields:
                assert_field(u, time)
    filename = shared_tmp_path / "many_to_one.h5"
    io.write_mesh(filename, mesh, backend=batch_backend)
    io.write_functions(filename, fields, time=0.0, backend=batch_backend)
    comm.barrier()
    if comm.rank == 0:
        restored = io.read_mesh(filename, MPI.COMM_SELF, backend=batch_backend)
        targets = make_fields(restored)
        io.read_functions(filename, targets, backend=batch_backend)
        for u in targets:
            assert_field(u, 0.0)
    comm.barrier()


def test_empty_ranks(shared_tmp_path, batch_backend):
    """Fewer cells than ranks still participate in both cached exchanges."""
    filename = shared_tmp_path / "tiny.h5"
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
    u = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("RT", 2)), name="u")
    io.write_mesh(filename, mesh, backend=batch_backend)
    with io.FunctionWriter(filename, [u], backend=batch_backend) as writer:
        for time in (0.0, 1.0):
            fill(u, time)
            writer.write(time)
    target = io.read_mesh(filename, mesh.comm, backend=batch_backend)
    v = dolfinx.fem.Function(dolfinx.fem.functionspace(target, ("RT", 2)), name="u")
    with io.FunctionReader(filename, [v], backend=batch_backend) as reader:
        for time in (1.0, 0.0):
            reader.read(time)
            assert_field(v, time)


def test_distinct_sources_on_same_space(shared_tmp_path, batch_backend):
    filename = shared_tmp_path / "same_space.h5"
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 3, 3)
    V = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
    a, b = (dolfinx.fem.Function(V, name=name) for name in ("a", "b"))
    fill(a, 1.0)
    fill(b, 3.0)
    io.write_functions(
        filename, [a, b], backend=batch_backend, mode=io.FileMode.write, on_input_mesh=True
    )
    a.x.array[:] = 0
    b.x.array[:] = 0
    io.read_functions(filename, [a, b], backend=batch_backend)
    assert_field(a, 1.0)
    assert_field(b, 3.0)
    with pytest.raises(ValueError, match="distinct target"):
        with io.FunctionReader(
            filename,
            [io.FunctionRequest(a, "a"), io.FunctionRequest(a, "b")],
            backend=batch_backend,
        ):
            pass


def test_rank_local_read_error(shared_tmp_path, batch_backend, monkeypatch):
    """A local backend error is raised everywhere before the next value exchange."""
    filename = shared_tmp_path / "read_error.h5"
    mesh = dolfinx.mesh.create_unit_square(MPI.COMM_WORLD, 2, 2)
    u = make_fields(mesh)[0]
    fill(u, 1.0)
    io.write_functions(
        filename, [u], backend=batch_backend, mode=io.FileMode.write, on_input_mesh=True
    )
    backend = io.get_backend(batch_backend)
    original = backend.read_dofmap

    def fail_dofmap(*args, **kwargs):
        data = original(*args, **kwargs)
        if mesh.comm.rank == 0:
            raise ValueError("rank-local dofmap error")
        return data

    monkeypatch.setattr(backend, "read_dofmap", fail_dofmap)
    with pytest.raises(ValueError, match="rank-local dofmap"):
        with io.FunctionReader(filename, [u], backend=batch_backend):
            pass
    monkeypatch.undo()
    with io.FunctionReader(filename, [u], backend=batch_backend) as reader:
        original_values = backend.read_dofs

        def fail_values(*args, **kwargs):
            data = original_values(*args, **kwargs)
            if mesh.comm.rank == 0:
                raise ValueError("rank-local values error")
            return data

        monkeypatch.setattr(backend, "read_dofs", fail_values)
        with pytest.raises(ValueError, match="rank-local values"):
            reader.read(0.0)
        monkeypatch.undo()
        reader.read(0.0)
        assert_field(u, 1.0)
        bad_time = ["invalid"] if mesh.comm.rank == 0 else [0.0]
        with pytest.raises(ValueError):
            reader.read_times(bad_time)


def test_two_to_many_and_back(shared_tmp_path, batch_backend):
    """Exercise different nontrivial writer/reader partitions (2 -> M -> 2)."""
    comm = MPI.COMM_WORLD
    if comm.size < 3:
        pytest.skip("Requires at least three ranks")
    pair = comm.Split(0 if comm.rank < 2 else MPI.UNDEFINED)
    first = shared_tmp_path / "two_to_many.h5"
    second = shared_tmp_path / "many_to_two.h5"
    try:
        if pair != MPI.COMM_NULL:
            mesh = dolfinx.mesh.create_unit_square(pair, 4, 4)
            fields = make_fields(mesh)
            for u in fields:
                fill(u, 1.0)
            io.write_mesh(first, mesh, backend=batch_backend)
            io.write_functions(first, fields, time=1.0, backend=batch_backend)
        comm.barrier()
        mesh = io.read_mesh(first, comm, backend=batch_backend)
        fields = make_fields(mesh)
        io.read_functions(first, fields, time=1.0, backend=batch_backend)
        for u in fields:
            assert_field(u, 1.0)
        io.write_mesh(second, mesh, backend=batch_backend)
        io.write_functions(second, fields, time=1.0, backend=batch_backend)
        comm.barrier()
        if pair != MPI.COMM_NULL:
            mesh = io.read_mesh(second, pair, backend=batch_backend)
            fields = make_fields(mesh)
            io.read_functions(second, fields, time=1.0, backend=batch_backend)
            for u in fields:
                assert_field(u, 1.0)
        comm.barrier()
    finally:
        if pair != MPI.COMM_NULL:
            pair.Free()
