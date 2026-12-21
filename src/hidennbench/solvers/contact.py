"""Compile the contact implementation and exercise both sides of an offset platen."""

import ctypes as ct
from pathlib import Path
import subprocess

SRC = Path(__file__).resolve().parent
FLAGS = ["g++", "-fPIC", "-shared", "-O3", "-std=c++17"]

def compile_contact(source, target, flags, probe=False):
    command = flags + ["-I", str(SRC)]
    if probe:
        command += ["-include", str(source), str(SRC / "probe.cpp")]
    else:
        command.append(str(source))
    subprocess.run(command + ["-o", str(target)], check=True)


def probes(library):
    function = ct.CDLL(str(library)).test_platen
    function.argtypes = [ct.c_double, ct.c_double, ct.POINTER(ct.c_double)]
    function.restype = ct.c_double
    outputs = {}
    for name, x, z in [
        ("front", 0.4, 0.5),
        ("back", 0.4, -0.5),
        ("far", 0.4, -10.0),
        ("edge", 2.7, -0.4),
        ("outside", 4.0, -0.4),
    ]:
        values = (ct.c_double * 4)()
        reaction = function(x, z, values)
        assert abs(reaction + values[1]) < 1.0e-9
        outputs[name] = dict(
            force_x_kN=values[0], force_z_kN=values[1], penetration_mm=values[2], energy_J=values[3]
        )
    return outputs


def check_contact(after):
    """Synthetic contact invariants in kN and J, including inactive regions."""
    if not (
        after["front"]["force_z_kN"] == -after["back"]["force_z_kN"] == 32
        and after["back"]["energy_J"] == after["front"]["energy_J"] == 8
        and after["edge"]["force_x_kN"] > 0 and after["edge"]["force_z_kN"] < 0
        and all(value == 0 for name in ("far", "outside") for value in after[name].values())
    ):
        raise ValueError("finite, two-sided contact regression")
