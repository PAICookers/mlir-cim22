"""Private, cross-process cache for the three fixed CIM22 example graphs.

Set CIM22_FORCE_RECOMPILE=1 to bypass reads and refresh on successful validation.
Only files from this user's cache are eligible. Never scan past Web tasks for
executable libraries. Each run owns its session and keeps its own downloads.
"""

import hashlib
import json
import os
import platform
import sys
import tempfile
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from uuid import uuid4
from zipfile import ZIP_STORED, BadZipFile, ZipFile

from cim22.apps import framework_example
from cim22.runtime import (
    MODEL_SUFFIX,
    Session,
    TensorArray,
    UsbConfig,
    compile_tool,
    runtime_library,
)
from cim22.web.storage import digest

_DEPENDENCIES = {
    "jax": ("jax", "jaxlib", "jax2onnx", "onnx", "onnxruntime"),
    "tensorflow": ("tensorflow", "tf2onnx", "onnx"),
    "pytorch": (),
}


def _identity(
    script: Path,
    framework: str,
    runtime: str,
    sample: TensorArray,
    parameters: tuple[TensorArray, ...],
) -> str:
    """Bind the library to the frozen model, toolchain and native backend."""
    package = Path(framework_example.__file__).parents[1]
    opt = "mlir-cim22-opt.exe" if os.name == "nt" else "mlir-cim22-opt"
    sources = [
        script,
        Path(__file__),
        Path(framework_example.__file__),
        runtime_library(),
        compile_tool(),
        Path(os.environ.get("CIM22_OPT") or package / "bin" / opt),
        *sorted(package.glob("*.py")),
    ]
    packages = (
        "mlir-cim22",
        "torch",
        "torch-mlir",
        "numpy",
        *_DEPENDENCIES[framework],
    )
    identity = (
        framework,
        runtime,
        sys.version,
        sys.platform,
        platform.machine(),
        [version(name) for name in packages],
        [digest(path) for path in sources],
        sample.shape,
        sample.dtype.str,
        [
            (a.shape, a.dtype.str, hashlib.sha256(a.tobytes()).hexdigest())
            for a in parameters
        ],
    )
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


class ArtifactCache:
    """Keep one atomically replaced bundle per example and runtime."""

    def __init__(
        self,
        script: str,
        framework: str,
        runtime: str,
        output: Path,
        debug: Path,
        sample: TensorArray,
        *parameters: TensorArray,
    ) -> None:
        self.output = output
        self.debug = debug
        self.sample = sample
        self.runtime = runtime
        self.status = "MISS"
        self.before = set(output.glob(f"graph-*{MODEL_SUFFIX}"))
        self.ir_names = [
            "model.linalg.mlir",
            "model.packet.mlir",
            "model.obj" if os.name == "nt" else "model.o",
        ]
        if framework != "pytorch":
            self.ir_names.append("model.onnx")
        self.key: str | None = None
        try:
            source = Path(script).resolve()
            # Web tasks have different UUIDs under a shared examples directory.
            # Isolate different installations and independent workspaces.
            workspace = (str(source.parent), str(output.resolve().parent))
            scope = hashlib.sha256(json.dumps(workspace).encode()).hexdigest()[
                :16
            ]
            root = Path.home() / ".cache" / "cim22" / "examples" / scope
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            if root.is_symlink() or root.is_junction():
                return
            if os.name != "nt" and (
                root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077
            ):
                return
            self.archive = root / f"{framework}-{runtime}.zip"
            self.key = _identity(source, framework, runtime, sample, parameters)
        except (OSError, PackageNotFoundError, RuntimeError):
            # A read-only home or an unpackaged development tree can still compile.
            return

    def _files(self, library: Path) -> dict[str, Path]:
        return {
            "model" + MODEL_SUFFIX: library,
            **{
                name: self.debug / library.stem / name for name in self.ir_names
            },
        }

    def _manifest(self, files: dict[str, Path]) -> bytes:
        return json.dumps(
            [self.key, {name: digest(path) for name, path in files.items()}]
        ).encode()

    def _restore(self) -> Session | None:
        if not self.archive.is_file() or self.archive.is_symlink():
            return None
        library = self.output / f"graph-{uuid4().hex}{MODEL_SUFFIX}"
        files = self._files(library)
        with tempfile.TemporaryDirectory(dir=self.output) as temp:
            stage = Path(temp)
            with ZipFile(self.archive) as bundle:
                if bundle.namelist() != list(files) or any(
                    item.compress_type != ZIP_STORED
                    for item in bundle.infolist()
                ):
                    raise ValueError("Invalid example archive")
                staged = {name: stage / name for name in files}
                for name, path in staged.items():
                    path.write_bytes(bundle.read(name))
                if bundle.comment != self._manifest(staged):
                    return None
            # Load only after checking all bytes. Loading and USB setup are
            # separate so a device error can never trigger a second attempt.
            with ExitStack() as rollback:
                folder = self.debug / library.stem
                folder.mkdir(parents=True)
                rollback.callback(folder.rmdir)
                for name, path in files.items():
                    staged[name].rename(path)
                    rollback.callback(path.unlink)
                session = Session(library)
                rollback.callback(session.close)
                if (
                    session.input_shapes != (self.sample.shape,)
                    or session.input_dtypes != (self.sample.dtype,)
                    or len(session.output_shapes) != 1
                    or not session.num_transactions
                ):
                    raise ValueError("Incompatible cached graph")
                rollback.pop_all()
                return session

    def load(self, config: UsbConfig | None) -> Session | None:
        """Return a fresh, configured Session on hit. Never retry hardware."""
        if config is not None and self.runtime != "usb":
            raise ValueError("usb_config requires runtime='usb'")
        session = None
        if os.environ.get("CIM22_FORCE_RECOMPILE") == "1":
            self.status = "FORCED"
        elif self.key:
            try:
                session = self._restore()
            except (
                BadZipFile,
                OSError,
                RuntimeError,
                ValueError,
                EOFError,
                KeyError,
            ):
                self.status = "INVALID"
        else:
            self.status = "DISABLED"
        if session is not None:
            self.status = "HIT"
        # The standalone CLI has a five-line stdout contract.
        if (self.output / "state.json").is_file():
            framework_example.logger.info("Compilation cache: %s", self.status)
        if session is not None and config is not None:
            try:
                session.configure_usb(config)
            except BaseException:
                session.close()
                raise
        return session

    def publish(self) -> None:
        """Only publish a complete, verified run, leaving older hits intact."""
        if not self.key or self.status == "HIT":
            return
        try:
            new = set(self.output.glob(f"graph-*{MODEL_SUFFIX}")) - self.before
            if len(new) != 1:
                return
            files = self._files(new.pop())
            with tempfile.TemporaryDirectory(dir=self.archive.parent) as temp:
                staged = Path(temp) / "bundle.zip"
                with ZipFile(staged, "w") as bundle:
                    for name, path in files.items():
                        bundle.write(path, name)
                    bundle.comment = self._manifest(files)
                staged.replace(self.archive)
        except (OSError, ValueError) as error:
            framework_example.logger.warning(
                "Could not cache example: %s", error
            )
