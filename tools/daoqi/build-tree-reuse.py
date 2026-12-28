"""Build the opt-in session Analysis binary using a pinned existing CUDA build.

Leave the upstream checkout, original CUDA executable, model, and objects intact.
The only rebuilt translation unit is upstream command/analysis.cpp.
"""
import argparse
import hashlib
import json
import pathlib
import shlex
import subprocess
import tempfile

UPSTREAM = "38e31dd05177a3fc6668c006eca74a4c9e983811"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def build(installation, *, protocol=1, eigen_test_output=None):
    source = installation / "KataGo"
    if protocol not in (1, 2) or (eigen_test_output is not None and protocol != 2):
        raise ValueError("Unsupported Daoqi reuse build mode")
    old = installation / ("build/eigen" if eigen_test_output is not None else "build/cuda")
    build_source = installation / "build/cuda-source"
    path = "cpp/command/analysis.cpp"
    pinned = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if pinned != UPSTREAM:
        raise ValueError("unexpected Daoqi revision")
    original = subprocess.check_output(["git", "-C", str(source), "show", f"HEAD:{path}"])
    if (build_source / path).read_bytes() != original:
        raise ValueError("unrecognized original analysis build source")
    patch = pathlib.Path(__file__).with_name("analysis-tree-reuse.patch")
    pcr_patch = patch.with_name("analysis-tree-reuse-pcr.patch")
    default_output = "build/cuda-reuse" if protocol == 1 else "build/cuda-reuse-pcr"
    output = pathlib.Path(eigen_test_output) if eigen_test_output is not None else installation / default_output
    if eigen_test_output is not None and not output.resolve().is_relative_to(pathlib.Path("/tmp")):
        raise ValueError("CPU diagnostic build must be isolated under /tmp")
    output.mkdir(parents=True, exist_ok=True)
    exe = output / "katago"
    manifest = output / "build.json"
    flags_path = old / "CMakeFiles/katago.dir/flags.make"
    link_path = old / "CMakeFiles/katago.dir/link.txt"
    identity = {"upstream": UPSTREAM, "patch_sha256": sha(patch),
                "original_binary_sha256": sha(old / "katago"),
                "flags_sha256": sha(flags_path), "link_sha256": sha(link_path)}
    if protocol == 2:
        identity.update(protocol=2, pcr_patch_sha256=sha(pcr_patch))
    if exe.exists():
        if not manifest.exists() or json.loads(manifest.read_text()) != {**identity, "executable_sha256": sha(exe)}:
            raise ValueError("existing reuse build does not match pinned sources; use a fresh installation")
        return exe
    with tempfile.TemporaryDirectory(prefix="reuse-", dir=output) as tmp:
        tmp = pathlib.Path(tmp)
        # Export only original pinned source, no weights or replay.
        archive = subprocess.check_output(["git", "-C", str(source), "archive", "HEAD", "cpp"])
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive, check=True)
        subprocess.run(["patch", "-p1", "-i", str(patch)], cwd=tmp, check=True)
        if protocol == 2:
            subprocess.run(["patch", "-p1", "-i", str(pcr_patch)], cwd=tmp, check=True)
        flags = {}
        for line in flags_path.read_text().splitlines():
            if " = " in line:
                k, v = line.split(" = ", 1)
                flags[k] = shlex.split(v)
        obj = tmp / "analysis.cpp.o"
        link = shlex.split(link_path.read_text())
        compiler = link[0]
        subprocess.run([compiler, *flags["CXX_DEFINES"], *flags["CXX_INCLUDES"], *flags["CXX_FLAGS"],
                        "-c", str(tmp / path), "-o", str(obj)], cwd=old, check=True)
        original_obj = "CMakeFiles/katago.dir/command/analysis.cpp.o"
        if link.count(original_obj) != 1 or link.count("-o") != 1 or link[link.index("-o")+1] != "katago":
            raise ValueError("unrecognized CUDA link layout")
        link = [str(obj) if arg == original_obj else arg for arg in link
                if not arg.startswith("-Wl,--dependency-file=")]
        candidate = tmp / "katago"
        link[link.index("-o")+1] = str(candidate)
        subprocess.run(link, cwd=old, check=True)
        identity["executable_sha256"] = sha(candidate)
        candidate.replace(exe)
        manifest.write_text(json.dumps(identity, indent=2) + "\n")
    return exe


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installation", type=pathlib.Path)
    parser.add_argument("--protocol", type=int, choices=(1, 2), default=1)
    parser.add_argument("--eigen-test-output", type=pathlib.Path)
    args = parser.parse_args()
    print(build(args.installation.resolve(), protocol=args.protocol, eigen_test_output=args.eigen_test_output))
