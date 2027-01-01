"""Models sent to the card in one go: which ones, and what their bindings accept."""

import re
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.processors.models_data import trt_rtx_models
from app.processors.utils import grouped_launch, trt_rtx


def _value(name, shape, kind="tensor(float)"):
    return SimpleNamespace(name=name, shape=shape, type=kind)


def _session(inputs, outputs):
    return SimpleNamespace(get_inputs=lambda: inputs, get_outputs=lambda: outputs)


def _binding(memory):
    return grouped_launch._Binding(grouped_launch._Recorded(memory, lambda _: None))


@pytest.mark.parametrize(
    ("shape", "kind", "fixed"),
    [
        ([1, 3, 512, 512], "tensor(float)", True),
        (["batch", 3, 512, 512], "tensor(float)", False),
        ([1, 0], "tensor(float)", False),
        ([1, 3], "tensor(string)", False),
    ],
)
def test_only_fixed_sizes_can_be_grouped(shape, kind, fixed):
    session = _session([_value("x", shape, kind)], [_value("y", [1])])
    assert grouped_launch.has_fixed_sizes(session) is fixed


def test_grouped_models_run_on_tensorrt_rtx():
    assert trt_rtx.GROUPED_MODELS <= set(trt_rtx_models)


def test_binding_refuses_another_size():
    binding = _binding({"x": torch.zeros(1, 3)})
    binding.bind_input("x", "cuda", 0, None, [1, 3], 1234)
    assert binding.inputs == {"x": 1234}
    with pytest.raises(ValueError):
        binding.bind_input("x", "cuda", 0, None, [2, 3], 1234)
    with pytest.raises(ValueError):
        binding.bind_input("x", "cpu", 0, None, [1, 3], 1234)


def test_binding_gives_its_own_memory_to_an_output_without_address():
    binding = _binding({"y": torch.zeros(2, 2)})
    binding.bind_output("y")
    address, memory = binding.outputs["y"]
    assert address == memory.data_ptr()
    memory.fill_(3)
    (result,) = binding.copy_outputs_to_cpu()
    assert result.tolist() == [[3, 3], [3, 3]]

    binding.bind_output("y", "cuda", 0, None, [2, 2], 5678)
    with pytest.raises(RuntimeError):
        binding.copy_outputs_to_cpu()
    binding.clear_binding_outputs()
    assert not binding.outputs


def test_binding_takes_a_number_from_the_processor():
    """CodeFormer: its fidelity weight is not on the card."""
    binding = _binding({"w": torch.zeros(1, dtype=torch.float32)})
    binding.bind_cpu_input("w", np.array([0.5], np.float64))
    assert binding.cpu_inputs["w"].dtype == np.float32
    assert binding.cpu_inputs["w"].tolist() == [0.5]
    with pytest.raises(ValueError):
        binding.bind_cpu_input("w", np.zeros(2))
    binding.clear_binding_inputs()
    assert not binding.cpu_inputs


def test_binding_offers_all_that_the_program_calls():
    """Every method of the bindings that app/ uses, or the face is not swapped."""
    folder = Path(grouped_launch.__file__).parents[2]
    used = set()
    for path in folder.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        used |= set(re.findall(r"\b\w*binding\.(\w+)\(", text))
    used -= {"get", "values", "get_outputs"}  # dictionaries, and the DFM models
    assert "bind_cpu_input" in used
    missing = {name for name in used if not hasattr(grouped_launch._Binding, name)}
    assert not missing


def test_a_stream_is_used_by_one_model_at_a_time(monkeypatch):
    created = []

    class Driver:
        @staticmethod
        def cuStreamCreate(pointer, flags):
            assert flags == 1  # never waits for the default stream
            created.append(1000 + len(created))
            pointer._obj.value = created[-1]
            return 0

    class Stream:
        def __init__(self, handle, device):
            self.cuda_stream = handle

    monkeypatch.setattr(grouped_launch, "_driver", lambda: Driver)
    monkeypatch.setattr(grouped_launch, "_free_streams", {})
    monkeypatch.setattr(torch.cuda, "ExternalStream", Stream)
    monkeypatch.setattr(torch.cuda, "device", lambda gpu_id: nullcontext())
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(synchronize=lambda: None),
    )

    streams = [grouped_launch.own_stream(0) for _ in range(40)]
    assert len({stream.cuda_stream for stream in streams}) == 40

    freed = streams.pop().cuda_stream
    assert grouped_launch.own_stream(0).cuda_stream == freed
    assert len(created) == 40


def test_sizes_known_at_the_call_choose_the_recording():
    """The denoiser: they depend on the number of reference faces."""
    asked = []

    def choose(shapes):
        asked.append(dict(shapes))
        height = shapes["x"][2]
        return grouped_launch._Recorded(
            {"x": torch.zeros(shapes["x"]), "y": torch.zeros(1, height)}, None
        )

    binding = grouped_launch._Binding(None, choose)
    for size in (512, 640):
        binding.bind_input("x", "cuda", 0, None, [1, 3, size, size], 1234)
        binding.bind_output("y", "cuda", 0)
        assert binding.outputs["y"][1].shape == (1, size)
        with pytest.raises(ValueError):
            binding.bind_input("x", "cuda", 0, None, [1, 3, 8, 8], 1234)
        binding.clear_binding_inputs()
        binding.clear_binding_outputs()
    assert [shapes["x"][2] for shapes in asked] == [512, 640]


def test_binding_refuses_another_type_or_a_smaller_result():
    """The copy would read or write outside of the memory of the caller."""
    binding = _binding({"x": torch.zeros(1, 3), "y": torch.zeros(1, 4)})
    binding.bind_input("x", "cuda", 0, np.float32, [1, 3], 1234)
    binding.bind_output("y", "cuda", 0, np.float32, [1, 4], 1234)
    with pytest.raises(ValueError):
        binding.bind_input("x", "cuda", 0, np.float16, [1, 3], 1234)
    with pytest.raises(ValueError):
        binding.bind_output("y", "cuda", 0, np.float32, [1, 2], 1234)
    with pytest.raises(ValueError):
        binding.bind_output("y", "cuda", 0, np.float64, [1, 4], 1234)


@pytest.mark.parametrize("again", [1, 4])  # The new size, or the one already known
def test_other_sizes_replace_the_recording_even_for_what_is_already_bound(
    monkeypatch, again
):
    """The denoiser with a CFG scale: two sizes at each step."""
    opened, copies = [], []

    class Session:
        def __init__(self, kind):
            self._sess = SimpleNamespace(kind=kind)

        def get_inputs(self):
            return [_value("x", [1, "n"])]

        def get_outputs(self):
            return [_value("y", [1, 1])]

    def record(session, gpu_id, given, alone, runs=4, open_plain=None, outputs=None):
        kind = session._sess.kind
        return grouped_launch._Recorded(
            {"x": torch.zeros(given["x"]), "y": torch.zeros(1, 1)},
            lambda options: copies.append(kind),
        )

    def open_plain():
        opened.append(session._sess)  # the recorded one must be gone already
        if len(opened) == 1:
            raise RuntimeError("no memory left")
        return Session("plain")

    def copy(*arguments):
        return 0

    monkeypatch.setattr(grouped_launch, "_copies", lambda: (copy, copy))
    monkeypatch.setattr(grouped_launch, "_record", record)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda gpu_id: None)
    session = Session("recorded")
    grouped_launch.group_launches(session, 0, 1, open_plain=open_plain)

    def bind(size):
        binding = session.io_binding()
        binding.bind_input("x", "cuda", 0, np.float32, [1, size], 1234)
        binding.bind_output("y", "cuda", 0, np.float32, [1, 1], 1234)
        return binding

    first = bind(4)
    session.run_with_iobinding(first)
    with pytest.raises(RuntimeError, match="no memory left"):
        bind(1)
    with pytest.raises(RuntimeError, match="loaded again"):
        session.run_with_iobinding(first)
    second = bind(again)  # there is memory again
    session.run_with_iobinding(first)
    session.run_with_iobinding(second)
    assert opened == [None, None] and copies == ["recorded", "plain", "plain"]
    # From now on the addresses of the callers are used, without any copy.
    monkeypatch.setattr(
        "onnxruntime.IOBinding", lambda used: SimpleNamespace(_iobinding=used)
    )
    session._sess.run_with_iobinding = lambda given, _: copies.append(given)
    session.run_with_iobinding(session.io_binding())
    assert copies[-1] is session


def test_a_number_can_be_a_list_of_one():
    """VQFR: its fidelity has no dimension in the file, the caller sends [1]."""
    binding = _binding({"ratio": torch.zeros(())})
    binding.bind_input("ratio", "cuda", 0, None, [1], 1234)
    assert binding.inputs == {"ratio": 1234}
    with pytest.raises(ValueError):
        binding.bind_input("ratio", "cuda", 0, None, [2], 1234)


def test_recorded_tensorrt_models_exist():
    from app.processors.models_data import models_list

    known = {model["model_name"] for model in models_list}
    assert grouped_launch.TENSORRT_MODELS <= known
    # They work on two sizes of pictures, and are slower once recorded.
    assert not {"RetinaFace", "SCRFD2.5g"} & grouped_launch.TENSORRT_MODELS


def test_a_thread_ignores_the_recordings_of_the_others(monkeypatch):
    """Else the driver refuses its calls while a model is recorded."""
    asked = []

    class Driver:
        @staticmethod
        def cuInit(flags):  # The card may not have been used yet
            return 0

        @staticmethod
        def cuThreadExchangeStreamCaptureMode(mode):
            asked.append((threading.get_ident(), mode._obj.value))
            return 0

    monkeypatch.setattr(grouped_launch, "_driver", lambda: Driver)
    monkeypatch.setattr(grouped_launch, "_THREAD", threading.local())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)

    def work():
        grouped_launch.ignore_recordings()
        grouped_launch.ignore_recordings()  # asked once per thread

    work()
    other = threading.Thread(target=work)
    other.start()
    other.join()
    assert [mode for _, mode in asked] == [1, 1]  # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
    assert len({thread for thread, _ in asked}) == 2


def _small_session():
    """A real session on the processor, y = x + x."""
    import onnxruntime
    from onnx import TensorProto, helper

    sizes = {"x": [1, 2], "y": ["unknown", 2]}
    x, y = (
        helper.make_tensor_value_info(name, TensorProto.FLOAT, size)
        for name, size in sizes.items()
    )
    graph = helper.make_graph([helper.make_node("Add", ["x", "x"], ["y"])], "g", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return onnxruntime.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )


def test_a_replaced_model_is_really_released():
    """Its description keeps it in VRAM too, whatever the session object says."""
    session = _small_session()
    inside = session._sess
    grouped_launch._free(session)
    assert sys.getrefcount(inside) == 2  # Only this test
    assert session.get_inputs()[0].name == "x" and session.get_inputs()[0].shape == [1, 2]
    assert session.get_modelmeta().graph_name == "g"


def test_recording_and_replacing_take_their_locks_in_the_same_order(monkeypatch):
    """Two models at the same time would else wait for each other for ever."""
    taken = []

    class Lock:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            taken.append(self.name)

        def __exit__(self, *_):
            taken.append(f"/{self.name}")

    monkeypatch.setattr(grouped_launch, "_RECORDING", Lock("recording"))
    monkeypatch.setattr(grouped_launch, "_copies", lambda: (None, None))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda gpu_id: None)
    monkeypatch.setattr(
        torch, "zeros", lambda size, dtype=None, device=None: torch.empty(size)
    )
    run = SimpleNamespace(run_with_iobinding=lambda *_: None)

    class Session:
        def __init__(self):
            self._sess = run

        def get_inputs(self):
            return [_value("x", [1, "n"])]

        def get_outputs(self):
            return [_value("y", [1, 1])]

    plain = SimpleNamespace(
        _iobinding=None, bind_input=lambda *_: None, bind_output=lambda *_: None
    )
    monkeypatch.setattr("onnxruntime.IOBinding", lambda used: plain)
    session = Session()
    grouped_launch.group_launches(
        session, 0, 1, lambda: Lock("models"), open_plain=Session
    )
    for size in (4, 5):  # Recorded, then replaced
        binding = session.io_binding()
        binding.bind_input("x", "cuda", 0, np.float32, [1, size], 1234)
        binding.bind_output("y", "cuda", 0, np.float32, [1, 1], 1234)
    held = []
    for name in taken:
        if name == "recording":
            assert "models" not in held or "recording" in held
        held.remove(name[1:]) if name[0] == "/" else held.append(name)
    assert taken.count("models") >= 2


def test_immutable_inputs_skip_redundant_d2d_copies(monkeypatch):
    """Static external K/V buffers marked immutable copy once instead of every step."""
    copy_calls: list[tuple[int, int, int]] = []

    class Session:
        def __init__(self):
            self._sess = SimpleNamespace()

        def get_inputs(self):
            return [_value("x", [1, 4]), _value("kv", [1, 8])]

        def get_outputs(self):
            return [_value("y", [1, 4])]

    def record(session, gpu_id, given, alone, runs=4, open_plain=None, outputs=None):
        return grouped_launch._Recorded(
            {
                "x": torch.zeros(1, 4),
                "kv": torch.zeros(1, 8),
                "y": torch.zeros(1, 4),
            },
            lambda options: None,
        )

    def copy(dst, src, nbytes, stream):
        copy_calls.append((dst, src, nbytes))
        return 0

    monkeypatch.setattr(grouped_launch, "_copies", lambda: (copy, copy))
    monkeypatch.setattr(grouped_launch, "_record", record)
    session = Session()
    grouped_launch.group_launches(session, 0, 1)

    x_buf = torch.zeros(1, 4)
    kv_a = torch.ones(1, 8)
    kv_b = torch.ones(1, 8) * 2.0
    y_buf = torch.zeros(1, 4)

    b1 = session.io_binding()
    b1.bind_input("x", "cuda", 0, np.float32, [1, 4], x_buf.data_ptr())
    b1.bind_input("kv", "cuda", 0, np.float32, [1, 8], kv_a.data_ptr())
    b1.mark_immutable("kv", kv_a)
    b1.bind_output("y", "cuda", 0, np.float32, [1, 4], y_buf.data_ptr())

    # First run copies x, kv_a, and y (3 copies); second run skips kv_a (2 copies)
    session.run_with_iobinding(b1)
    assert len(copy_calls) == 3
    session.run_with_iobinding(b1)
    assert len(copy_calls) == 5  # only x + y

    # Switching to a different immutable tensor (e.g. uncond K/V) copies again once
    b2 = session.io_binding()
    b2.bind_input("x", "cuda", 0, np.float32, [1, 4], x_buf.data_ptr())
    b2.bind_input("kv", "cuda", 0, np.float32, [1, 8], kv_b.data_ptr())
    b2.mark_immutable("kv", kv_b)
    b2.bind_output("y", "cuda", 0, np.float32, [1, 4], y_buf.data_ptr())
    session.run_with_iobinding(b2)
    assert len(copy_calls) == 8  # x + kv_b + y
    session.run_with_iobinding(b2)
    assert len(copy_calls) == 10  # only x + y
