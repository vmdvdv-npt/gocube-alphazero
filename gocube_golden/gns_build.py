"""Build once, outside both operator and immutable child worktrees."""
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import sys
import sysconfig


def library():
    source = Path(__file__).resolve().parents[1] / "native/gns"
    digest = hashlib.sha256()
    for name in ("CMakeLists.txt", "search.cpp"):
        digest.update((source / name).read_bytes())
    return Path.home() / ".cache/gocube/gns" / digest.hexdigest() / ("_gns" + sysconfig.get_config_var("EXT_SUFFIX"))


def load():
    name = "gocube_golden._gns"
    if name not in sys.modules:
        path = library()
        if not path.is_file():
            raise RuntimeError("Build GNS first with python -m gocube_golden.gns_build")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


if __name__ == "__main__":
    source = Path(__file__).resolve().parents[1] / "native/gns"
    output = library()
    checkout = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    build = output.parent / f"build-{sys.implementation.cache_tag}-{checkout}"
    subprocess.run(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                    "-DPython_EXECUTABLE=" + sys.executable], check=True)
    subprocess.run(["cmake", "--build", build, "--parallel", "2"], check=True)
    (build / output.name).replace(output)
    load()
    print(output)
