"""
MOTO System Launcher (Python)
This is an internal script. Use "Click To Launch MOTO.bat" on Windows or "linux-ubuntu-launcher.sh" on Ubuntu 24.04.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import importlib
import json
import ntpath
import os
from pathlib import Path
import platform
from random import randint
import re
import secrets
import socket
import shlex
from shutil import copyfileobj, rmtree, which
import stat
import struct
import subprocess
import sys
import sysconfig
import tarfile
import time
from typing import Callable, Sequence
from urllib.error import URLError
from urllib.request import Request, urlopen
import webbrowser
import zipfile

from backend.shared.lean_workspace_paths import (
    WORKSPACE_PATH_GUIDANCE,
    describe_workspace_path_problem,
    is_moto_lean_workspace,
    lean_workspace_dir_for,
    windows_workspace_path_problem,
)
from launcher_https import verified_urlopen
from moto_updater import (
    apply_update,
    build_update_prompt,
    check_for_updates,
    classify_install_state,
    cleanup_launcher_state,
    cleanup_path,
    consume_internal_launcher_args,
    load_last_instance_record,
    register_active_instance,
    replace_active_instance_backend,
    save_last_instance_record,
    show_yes_no_dialog,
    windows_kernel32,
    windows_process_handle,
    windows_process_table,
    windows_process_times,
    write_update_notice,
)

SCRIPT_DIR = Path(__file__).resolve().parent

CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
WHITE = "\033[97m"
RESET = "\033[0m"

MIN_PYTHON_VERSION = (3, 10)
MIN_NODE_VERSION = (20, 19, 0)
MIN_NODE_ALT_VERSION = (22, 12, 0)
WINDOWS_VC_REDIST_PACKAGE_IDS = {
    "x64": "Microsoft.VCRedist.2015+.x64",
    "x86": "Microsoft.VCRedist.2015+.x86",
    "arm64": "Microsoft.VCRedist.2015+.arm64",
}
WINDOWS_VC_REDIST_URLS = {
    architecture: f"https://aka.ms/vs/17/release/vc_redist.{architecture}.exe"
    for architecture in WINDOWS_VC_REDIST_PACKAGE_IDS
}
TRUSTSTORE_REQUIREMENT = "truststore>=0.10.0,<1.0"


@dataclass(frozen=True)
class InstanceRuntime:
    instance_id: str
    backend_host: str
    backend_port: int
    frontend_port: int
    data_root: str
    log_root: str
    secret_namespace: str | None
    storage_prefix: str | None
    is_default: bool
    # True when the caller used MOTO_INSTANCE_ID / MOTO_DATA_ROOT / etc. to
    # override the default runtime. Explicit launches are treated as one-off
    # overrides: we NEVER persist them to `.moto_last_instance.json`, so a
    # plain subsequent launch still points back at the user's stable default
    # / previously-recorded isolated instance.
    explicit_override: bool


@dataclass(frozen=True)
class LaunchedService:
    title: str
    pid: int
    mode: str
    log_path: str | None = None


def _enable_ansi_on_windows() -> None:
    if sys.platform != "win32":
        return

    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except (AttributeError, OSError, ValueError):
        return


def cprint(message: str, colour: str = RESET) -> None:
    print(f"{colour}{message}{RESET}")


def launcher_is_noninteractive() -> bool:
    """True when `moto launch` runs the launcher for an agent or script."""
    return os.environ.get("MOTO_LAUNCHER_NONINTERACTIVE", "").strip().lower() in {"1", "true", "yes", "on"}


def exit_with_pause(code: int = 0) -> None:
    if not launcher_is_noninteractive():
        print()
        cprint("Press Enter to close...", YELLOW)
        with contextlib.suppress(EOFError):
            input()
    sys.exit(code)


def resolve_command(*names: str) -> str | None:
    for name in names:
        resolved = which(name)
        if resolved:
            return resolved
    return None


def resolve_existing_file(*paths: str | Path) -> str | None:
    for path in paths:
        try:
            candidate = Path(path).expanduser()
            if candidate.is_file():
                return str(candidate)
        except (OSError, RuntimeError):
            continue
    return None


def command_exists(name: str) -> bool:
    return resolve_command(name) is not None


def get_python_command() -> str:
    return sys.executable or resolve_command("python3", "python") or "python"


def parse_version_tuple(raw: str) -> tuple[int, int, int] | None:
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", raw)
    if not match:
        return None
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch or 0)


def format_version_tuple(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def node_version_is_supported(version: tuple[int, int, int]) -> bool:
    return (version[0] == 20 and version >= MIN_NODE_VERSION) or version >= MIN_NODE_ALT_VERSION


def _path_is_within(root: Path, candidate: str | Path) -> bool:
    try:
        Path(candidate).resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def _stored_keyring_namespace(record: dict | None) -> str | None:
    """Read current launcher state while accepting legacy records."""
    if not isinstance(record, dict):
        return None
    value = record.get("keyring_namespace")
    if value is None:
        value = record.get("secret_namespace")
    return value if isinstance(value, str) and value.strip() else None


def using_repo_local_venv() -> bool:
    return _path_is_within(SCRIPT_DIR / ".venv", get_python_command())


def is_linux() -> bool:
    return sys.platform.startswith("linux")


def shell_join(args: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in args)


def get_standard_windows_node_file(filename: str) -> str | None:
    local_app_data = os.environ.get("LocalAppData")
    local_node_path = (
        Path(local_app_data) / "Programs" / "nodejs" / filename
        if local_app_data
        else Path.home() / "AppData" / "Local" / "Programs" / "nodejs" / filename
    )
    return resolve_existing_file(
        local_node_path,
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "nodejs" / filename,
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "nodejs" / filename,
    )


def get_standard_windows_git_file() -> str | None:
    local_app_data = os.environ.get("LocalAppData")
    local_git_path = (
        Path(local_app_data) / "Programs" / "Git" / "cmd" / "git.exe"
        if local_app_data
        else Path.home() / "AppData" / "Local" / "Programs" / "Git" / "cmd" / "git.exe"
    )
    program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
    program_files_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    return resolve_existing_file(
        local_git_path,
        program_files / "Git" / "cmd" / "git.exe",
        program_files / "Git" / "bin" / "git.exe",
        program_files_x86 / "Git" / "cmd" / "git.exe",
    )


def refresh_windows_path_from_registry() -> None:
    """Refresh PATH after installers update Windows environment variables."""
    if sys.platform != "win32":
        return

    try:
        import winreg
    except ImportError:
        return

    registry_paths: list[str] = []
    keys = [
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
        (winreg.HKEY_CURRENT_USER, "Environment"),
    ]
    for hive, subkey in keys:
        try:
            with winreg.OpenKey(hive, subkey) as key:
                value, _ = winreg.QueryValueEx(key, "Path")
        except OSError:
            continue
        if isinstance(value, str) and value.strip():
            registry_paths.extend(
                os.path.expandvars(part.strip())
                for part in value.split(os.pathsep)
                if part.strip()
            )

    for path_entry in reversed(registry_paths):
        prepend_process_path_entry(path_entry)


def prepend_process_path_entry(path_entry: str | Path | None) -> None:
    """Prepend a directory to this launcher's PATH if it is not already present."""
    if not path_entry:
        return

    try:
        normalized_entry = str(Path(path_entry).resolve())
    except OSError:
        normalized_entry = str(path_entry)

    current_parts = [part for part in os.environ.get("PATH", "").split(os.pathsep) if part]
    normalized_parts = set()
    for part in current_parts:
        try:
            normalized_parts.add(str(Path(part).resolve()))
        except OSError:
            normalized_parts.add(part)

    if normalized_entry not in normalized_parts:
        os.environ["PATH"] = normalized_entry + os.pathsep + os.environ.get("PATH", "")


def ensure_windows_node_on_path(*commands: str | None) -> None:
    """Ensure npm child scripts can resolve plain `node` after a fresh install."""
    if sys.platform != "win32":
        return

    for filename in ("node.exe", "npm.cmd"):
        standard_path = get_standard_windows_node_file(filename)
        if standard_path:
            prepend_process_path_entry(Path(standard_path).parent)

    for command in commands:
        if not command:
            continue
        candidate = Path(command)
        if candidate.is_absolute() and candidate.parent.is_dir():
            prepend_process_path_entry(candidate.parent)


def get_node_command() -> str | None:
    if sys.platform == "win32":
        return resolve_command("node.exe", "node") or get_standard_windows_node_file("node.exe")
    return resolve_command("node")


def get_npm_command() -> str | None:
    if sys.platform == "win32":
        return resolve_command("npm.cmd", "npm.exe", "npm") or get_standard_windows_node_file("npm.cmd")
    return resolve_command("npm")


def get_git_command() -> str | None:
    if sys.platform == "win32":
        return resolve_command("git.exe", "git") or get_standard_windows_git_file()
    return resolve_command("git")


def get_lean_command() -> str | None:
    if sys.platform == "win32":
        return resolve_command("lean.exe", "lean")
    return resolve_command("lean")


def get_lake_command() -> str | None:
    if sys.platform == "win32":
        return resolve_command("lake.exe", "lake")
    return resolve_command("lake")


def get_z3_command() -> str | None:
    if sys.platform == "win32":
        return resolve_command("z3.exe", "z3")
    return resolve_command("z3")


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        try:
            connection.bind(("127.0.0.1", port))
            return False
        except OSError:
            return True


def find_free_port(start: int, exclude: set[int] | None = None) -> int:
    blocked_ports = exclude or set()
    for candidate in range(start, start + 2000):
        if candidate in blocked_ports:
            continue
        if not port_in_use(candidate):
            return candidate
    raise RuntimeError(f"Could not find a free port starting from {start}.")


def resolve_launcher_path(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    path = Path(raw)
    if path.is_absolute():
        return str(path.resolve())
    return str((SCRIPT_DIR / path).resolve())


def _runtime_lock_path(data_root: str) -> Path:
    return Path(data_root) / ".moto_runtime.lock"


def read_runtime_lock(data_root: str) -> dict[str, object]:
    try:
        payload = json.loads(_runtime_lock_path(data_root).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def read_runtime_lock_pid(data_root: str) -> int | None:
    payload = read_runtime_lock(data_root)
    if not payload:
        return None
    try:
        pid = int(payload.get("backend_pid"))
    except (AttributeError, TypeError, ValueError):
        return None
    return pid if pid > 0 else None


def windows_listening_ports_for_pid(pid: int) -> list[int]:
    """Return loopback TCP listener ports owned by one Windows process."""
    if sys.platform != "win32" or pid <= 0:
        return []
    try:
        output = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                (
                    f"Get-NetTCPConnection -State Listen -OwningProcess {pid} "
                    "-ErrorAction SilentlyContinue | "
                    "Where-Object {$_.LocalAddress -in @('127.0.0.1','0.0.0.0','::1','::')} | "
                    "Select-Object -ExpandProperty LocalPort -Unique"
                ),
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    ports = []
    for line in output.splitlines():
        try:
            port = int(line.strip())
        except ValueError:
            continue
        if 0 < port <= 65535:
            ports.append(port)
    return sorted(set(ports))


def windows_parent_pid(pid: int) -> int | None:
    if sys.platform != "win32" or pid <= 0:
        return None
    try:
        output = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').ParentProcessId",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        ).strip()
        parent_pid = int(output)
    except (OSError, subprocess.SubprocessError, TypeError, ValueError):
        return None
    return parent_pid if parent_pid > 0 else None


def backend_health_identity(port: int) -> str | None:
    """Return the instance ID exposed by a responsive local MOTO backend."""
    try:
        request = Request(
            f"http://127.0.0.1:{port}/api/health",
            headers={"Accept": "application/json"},
        )
        with urlopen(request, timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, TimeoutError, ValueError, json.JSONDecodeError):
        return None
    if response.status != 200 or payload.get("status") != "healthy":
        return None
    instance_id = payload.get("instance_id")
    return instance_id if isinstance(instance_id, str) else None


def backend_lease_is_held(data_root: str) -> bool:
    """Return whether the authoritative backend byte-range lease is active."""
    lock_path = Path(data_root) / ".moto_backend.lock"
    if not lock_path.is_file():
        return False
    try:
        with lock_path.open("r+b", buffering=0) as stream:
            stream.seek(0)
            if sys.platform == "win32":
                import msvcrt

                # Legacy buffered backends locked a read-ahead offset, not byte
                # zero. Include EOF, where an old reader may have locked.
                lock_length = os.fstat(stream.fileno()).st_size + 1
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, lock_length)
                except OSError:
                    return True
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, lock_length)
            else:
                import fcntl

                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    return True
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    except OSError:
        return True
    return False


def backend_byte_zero_is_held(data_root: str) -> bool:
    """Distinguish modern byte-zero leases from legacy misplaced locks."""
    if sys.platform != "win32":
        return backend_lease_is_held(data_root)
    try:
        import msvcrt

        with (Path(data_root) / ".moto_backend.lock").open("r+b", buffering=0) as stream:
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                return True
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    except OSError:
        return True
    return False


def read_backend_lease_owner(data_root: str) -> int | None:
    """Read bounded legacy append records without crossing a locked byte."""
    try:
        with (Path(data_root) / ".moto_backend.lock").open("rb", buffering=0) as stream:
            size = os.fstat(stream.fileno()).st_size
            if size > 1024 * 1024:
                return None
            content = bytearray(size)
            offset = 0
            while offset < size:
                stream.seek(offset)
                try:
                    chunk = stream.read(min(64 * 1024, size - offset))
                except OSError:
                    # Find the single inaccessible legacy lock byte, then
                    # continue with bounded chunk reads on either side.
                    chunk = b""
                    while offset < size:
                        stream.seek(offset)
                        try:
                            byte = stream.read(1)
                        except OSError:
                            content[offset] = ord("{")
                            offset += 1
                            break
                        content[offset:offset + len(byte)] = byte
                        offset += len(byte)
                    continue
                content[offset:offset + len(chunk)] = chunk
                offset += len(chunk)
        expected = os.path.normcase(os.path.realpath(data_root))
        decoder = json.JSONDecoder()
        text = content.decode("utf-8", errors="replace")
        owner = None
        for match in re.finditer(r"\{", text):
            try:
                record, _ = decoder.raw_decode(text, match.start())
                root = os.path.normcase(os.path.realpath(record["data_root"]))
                pid = int(record["pid"])
                if root == expected and pid > 0:
                    owner = pid
            except (ValueError, TypeError, KeyError):
                continue
        return owner
    except OSError:
        return None


def assert_runtime_lock_available(data_root: str) -> None:
    payload = read_runtime_lock(data_root)
    if not backend_lease_is_held(data_root):
        with contextlib.suppress(OSError):
            _runtime_lock_path(data_root).unlink(missing_ok=True)
        return
    if sys.platform != "win32":
        raise RuntimeError(
            "The default MOTO data root is already in use by another backend process. "
            "Close the existing MOTO backend/frontend terminals, then launch again."
        )

    try:
        recorded_port = int(payload.get("backend_port") or 0)
        recorded_backend_pid = int(payload.get("backend_pid") or 0)
    except (AttributeError, TypeError, ValueError):
        recorded_port = 0
        recorded_backend_pid = 0
    recorded_instance = str(payload.get("instance_id") or "")
    lease_owner = read_backend_lease_owner(data_root)
    owner_pid = lease_owner or recorded_backend_pid
    if owner_pid <= 0:
        owner_pid = 0

    active_record = next(
        (
            item
            for item in cleanup_launcher_state()
            if isinstance(item, dict)
            and str(item.get("instance_id") or "") == (recorded_instance or "default")
            and int(item.get("backend_window_pid") or 0) == owner_pid
            and os.path.normcase(os.path.realpath(str(item.get("data_root") or "")))
            == os.path.normcase(os.path.realpath(data_root))
        ),
        None,
    )
    if active_record is not None:
        raise RuntimeError(
            "The default MOTO instance is already running. Close its backend/frontend "
            "windows before launching again."
        )

    ports = windows_listening_ports_for_pid(owner_pid)
    if recorded_port and recorded_port not in ports:
        ports = []
    if not recorded_port and len(ports) == 1:
        recorded_port = ports[0]
    if not recorded_instance and lease_owner is not None:
        recorded_instance = "default"
    parent_pid = windows_parent_pid(owner_pid)
    legacy_orphan = (
        lease_owner == owner_pid
        and not backend_byte_zero_is_held(data_root)
        and parent_pid is not None
        and not is_pid_running(parent_pid)
        and recorded_backend_pid in (0, owner_pid, parent_pid)
    )
    verified_owner = (
        owner_pid
        if owner_pid > 0
        and recorded_port > 0
        and recorded_instance
        and backend_health_identity(recorded_port) == recorded_instance
        and is_pid_running(owner_pid)
        and is_moto_backend_process(owner_pid)
        and legacy_orphan
        else None
    )
    if verified_owner is None:
        raise RuntimeError(
            "The default MOTO data root is locked, but the launcher could not safely "
            "identify its owner as the recorded MOTO backend. Close any remaining MOTO "
            "backend window or process, then launch again; no data files should be deleted."
        )

    cprint(
        f"Recovering an orphaned MOTO backend process (PID {verified_owner}) from a previous launch...",
        YELLOW,
    )
    terminate_process_tree(verified_owner)
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if not backend_lease_is_held(data_root) and not port_in_use(recorded_port):
            break
        time.sleep(0.1)
    if backend_lease_is_held(data_root) or port_in_use(recorded_port):
        raise RuntimeError(
            f"MOTO stopped the orphaned backend PID {verified_owner}, but its data-root "
            "lease or listening port did not release within 10 seconds. Close any remaining "
            "MOTO backend process and launch again; no reboot or lock-file deletion is required."
        )
    with contextlib.suppress(OSError):
        _runtime_lock_path(data_root).unlink(missing_ok=True)


def write_runtime_lock(data_root: str, backend_pid: int, instance_id: str, backend_port: int | None = None) -> None:
    lock_path = _runtime_lock_path(data_root)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(
            {
                "backend_pid": backend_pid,
                "backend_port": backend_port,
                "instance_id": instance_id,
                "updated_at": datetime.now().isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def sanitize_instance_id(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    normalized = re.sub(r"[^A-Za-z0-9._-]", "_", raw).strip("_")
    return normalized if normalized else None


def new_instance_id() -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = randint(1000, 9999)
    return f"instance_{timestamp}_{suffix}"


def clear_console() -> None:
    if launcher_is_noninteractive():
        return
    os.system("cls" if sys.platform == "win32" else "clear")


def print_banner() -> None:
    cprint("================================================================", CYAN)
    cprint("  MOTO System Launcher", CYAN)
    cprint("================================================================", CYAN)
    print()


def resolve_instance_runtime() -> InstanceRuntime:
    explicit_id = sanitize_instance_id(os.environ.get("MOTO_INSTANCE_ID"))
    explicit_data = resolve_launcher_path(os.environ.get("MOTO_DATA_ROOT"))
    explicit_log = resolve_launcher_path(os.environ.get("MOTO_LOG_ROOT"))
    explicit_secret = sanitize_instance_id(os.environ.get("MOTO_SECRET_NAMESPACE"))
    explicit_storage = sanitize_instance_id(os.environ.get("MOTO_FRONTEND_STORAGE_PREFIX"))

    backend_host = os.environ.get("MOTO_BACKEND_HOST") or os.environ.get("HOST") or "127.0.0.1"

    explicit_backend_port = None
    for variable in ("MOTO_BACKEND_PORT", "PORT"):
        value = os.environ.get(variable)
        if value:
            explicit_backend_port = int(value)
            break

    requested_frontend_port = None
    for variable in ("MOTO_FRONTEND_PORT", "FRONTEND_PORT"):
        value = os.environ.get(variable)
        if value:
            requested_frontend_port = int(value)
            break

    default_data = str((SCRIPT_DIR / "backend" / "data").resolve())
    default_log = str((SCRIPT_DIR / "backend" / "logs").resolve())
    default_backend = 8000
    default_frontend = 5173

    has_explicit_identity = any(
        value is not None
        for value in (
            explicit_id,
            explicit_data,
            explicit_log,
            explicit_secret,
            explicit_storage,
        )
    )
    explicit_frontend_port = requested_frontend_port if has_explicit_identity else None

    # ------------------------------------------------------------------
    # CRITICAL: keyring/data/browser-storage stability across every plain
    # consumer relaunch.
    #
    # A normal launch must always point at the shared default runtime:
    # `backend/data`, `backend/logs`, no keyring namespace, and no frontend
    # storage prefix. Port availability is not user identity. If backend port
    # 8000 is busy, only the backend port may move. The default frontend origin
    # stays on 5173 so browser profiles/prompts remain visible.
    # Isolated `.moto_instances/*` roots are reserved for explicit identity /
    # storage overrides. Port-only overrides are not identity overrides.
    # ------------------------------------------------------------------
    reused_record: dict | None = None
    if not has_explicit_identity:
        last_record = load_last_instance_record()
        if last_record is not None:
            candidate_id = sanitize_instance_id(last_record.get("instance_id")) or "default"
            if candidate_id == "default":
                reused_record = {
                    "instance_id": candidate_id,
                    "data_root": None,
                    "log_root": None,
                    "keyring_namespace": None,
                    "storage_prefix": None,
                }

    # Decide the instance identity.
    if has_explicit_identity:
        instance_id = explicit_id or new_instance_id()
    elif reused_record is not None:
        instance_id = reused_record["instance_id"]
    else:
        # No stored runtime yet. Adopt the shared default identity; later
        # backend port selection may choose a free port. Do not make a plain
        # relaunch look like a brand-new user.
        instance_id = "default"

    is_default_instance = instance_id == "default"

    # Resolve data / log roots.
    if is_default_instance:
        data_root = explicit_data or (reused_record or {}).get("data_root") or default_data
        log_root = explicit_log or (reused_record or {}).get("log_root") or default_log
    else:
        instance_root = (SCRIPT_DIR / ".moto_instances" / instance_id).resolve()
        data_root = (
            explicit_data
            or (reused_record or {}).get("data_root")
            or str(instance_root / "data")
        )
        log_root = (
            explicit_log
            or (reused_record or {}).get("log_root")
            or str(instance_root / "logs")
        )

    # Reconcile the authoritative data-root lease before selecting ports.
    # Otherwise a detached backend on 8000 makes the launcher choose 8001,
    # only for that replacement to fail against the same locked data root.
    if is_default_instance and not has_explicit_identity:
        assert_runtime_lock_available(data_root)

    # Resolve ports. We always pick a free port; ports are not part of the
    # keyring namespace, so changing them between launches is safe.
    if explicit_backend_port is not None:
        if port_in_use(explicit_backend_port):
            raise RuntimeError(f"Requested backend port {explicit_backend_port} is already in use.")
        backend_port = explicit_backend_port
    else:
        backend_port = default_backend if not port_in_use(default_backend) else find_free_port(default_backend)

    if explicit_frontend_port is not None:
        if explicit_frontend_port == backend_port:
            raise RuntimeError(f"Frontend port cannot match backend port ({backend_port}).")
        if port_in_use(explicit_frontend_port):
            raise RuntimeError(f"Requested frontend port {explicit_frontend_port} is already in use.")
        frontend_port = explicit_frontend_port
    elif requested_frontend_port is not None and is_default_instance and not has_explicit_identity:
        raise RuntimeError(
            "Frontend port overrides are disabled for normal default launches because changing "
            "the localhost port hides browser-saved profiles/prompts. Close the process using "
            f"port {default_frontend}, or use explicit instance/data-root overrides for an isolated run."
        )
    elif is_default_instance and not has_explicit_identity and port_in_use(default_frontend):
        raise RuntimeError(
            f"Frontend port {default_frontend} is already in use. Close the existing MOTO "
            "frontend/browser launch and start again so saved browser profiles/prompts stay "
            "on the normal localhost:5173 origin."
        )
    else:
        if not port_in_use(default_frontend) and default_frontend != backend_port:
            frontend_port = default_frontend
        else:
            frontend_port = find_free_port(default_frontend, exclude={backend_port})

    # Resolve secret namespace / storage prefix.
    # Default instance: explicit shared "no namespace" → keyring service
    # name has no suffix (legacy). Non-default instance: namespace is the
    # instance_id unless explicitly overridden or reused from a record that
    # stored an explicit override.
    if is_default_instance:
        secret_namespace = explicit_secret or _stored_keyring_namespace(reused_record)
        storage_prefix = explicit_storage or (reused_record or {}).get("storage_prefix")
    else:
        recorded_secret = _stored_keyring_namespace(reused_record)
        recorded_storage = (reused_record or {}).get("storage_prefix")
        secret_namespace = (
            explicit_secret
            or (sanitize_instance_id(recorded_secret) if recorded_secret else None)
            or instance_id
        )
        storage_prefix = (
            explicit_storage
            or (sanitize_instance_id(recorded_storage) if recorded_storage else None)
            or instance_id
        )

    return InstanceRuntime(
        instance_id=instance_id,
        backend_host=backend_host,
        backend_port=backend_port,
        frontend_port=frontend_port,
        data_root=str(Path(data_root).resolve()),
        log_root=str(Path(log_root).resolve()),
        secret_namespace=secret_namespace,
        storage_prefix=storage_prefix,
        is_default=is_default_instance,
        explicit_override=has_explicit_identity,
    )


def run_visible(args: list[str], cwd: str | None = None, check: bool = True) -> int:
    result = subprocess.run(args, cwd=cwd, check=False)
    if check and result.returncode != 0:
        return result.returncode
    return result.returncode


def run_silent(args: list[str], cwd: str | None = None) -> int:
    return subprocess.run(
        args,
        cwd=cwd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode


def ensure_windows_launcher_truststore() -> bool:
    """Bootstrap native Windows HTTPS trust before the first update request."""
    if sys.platform != "win32":
        return True

    python_cmd = get_python_command()
    import_command = [python_cmd, "-c", "import truststore"]
    if run_silent(import_command, cwd=str(SCRIPT_DIR)) == 0:
        return True

    cprint("Preparing native Windows certificate verification...", YELLOW)
    install_result = run_visible(
        [
            python_cmd,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            TRUSTSTORE_REQUIREMENT,
        ],
        cwd=str(SCRIPT_DIR),
        check=False,
    )
    importlib.invalidate_caches()
    if install_result == 0 and run_silent(import_command, cwd=str(SCRIPT_DIR)) == 0:
        cprint("Native Windows certificate verification ready.", GREEN)
        return True

    cprint(
        "WARNING: Native Windows certificate verification could not be prepared. "
        "The launcher will keep standard certificate verification enabled; update "
        "checking may be unavailable until Python dependencies are installed.",
        YELLOW,
    )
    return False


def has_desktop_session() -> bool:
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def resolve_linux_terminal() -> tuple[str, str] | None:
    if not is_linux() or not has_desktop_session():
        return None
    for candidate in ("x-terminal-emulator", "gnome-terminal", "konsole", "xterm"):
        resolved = resolve_command(candidate)
        if resolved:
            return candidate, resolved
    return None


def build_linux_terminal_command(
    terminal_name: str,
    terminal_path: str,
    title: str,
    args: Sequence[str],
    cwd: str,
) -> list[str]:
    command_text = f"cd {shlex.quote(cwd)} && exec {shell_join(args)}"
    if terminal_name == "gnome-terminal":
        return [terminal_path, f"--title={title}", "--", "bash", "-lc", command_text]
    if terminal_name == "konsole":
        return [terminal_path, "-p", f"tabtitle={title}", "-e", "bash", "-lc", command_text]
    return [terminal_path, "-T", title, "-e", "bash", "-lc", command_text]


def resolve_windows_console_executable(executable: str) -> str:
    """Prefer a PATH-safe executable name when building cmd.exe command text."""
    candidate = str(executable or "").strip()
    if sys.platform != "win32" or not candidate or not ntpath.isabs(candidate):
        return candidate

    command_name = ntpath.basename(candidate)
    resolved = resolve_command(command_name)
    if not resolved:
        return candidate

    if ntpath.normcase(ntpath.normpath(resolved)) == ntpath.normcase(ntpath.normpath(candidate)):
        return command_name

    return candidate


def windows_service_requires_direct_launch(args: Sequence[str]) -> bool:
    """Return True when cmd.exe quoting would be unsafe for this command."""
    if sys.platform != "win32" or not args:
        return False

    executable = str(args[0] or "").strip()
    if not executable or not ntpath.isabs(executable):
        return False

    normalized = resolve_windows_console_executable(executable)
    return normalized == executable and any(character.isspace() for character in executable)


def build_windows_service_command(title: str, args: Sequence[str]) -> str:
    """Build a cmd.exe-safe command string for a titled service window."""
    shell_args = list(args)
    if shell_args:
        shell_args[0] = resolve_windows_console_executable(str(shell_args[0]))
    return f"title {title} && {subprocess.list2cmdline(shell_args)}"


def launch_windows_service(
    title: str,
    args: Sequence[str],
    cwd: str,
    env: dict[str, str],
    *,
    direct: bool = False,
) -> LaunchedService:
    creationflags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)

    # The launcher must retain the PID of the actual backend process. A
    # `cmd /k` wrapper can be closed independently and leave uvicorn running
    # invisibly, causing the authoritative data-root lease to remain held
    # after launcher state has forgotten the backend. Direct launch also lets
    # the backend inherit its new console's standard streams, preserving the
    # visible live backend log for desktop users.
    if direct:
        process = subprocess.Popen(
            list(args),
            cwd=cwd,
            env=env,
            creationflags=creationflags,
        )
        return LaunchedService(
            title=title,
            pid=process.pid,
            mode="window",
        )

    # Some Windows tools (notably npm.cmd under "Program Files") break when a
    # quoted absolute path is embedded inside a `cmd /k` string. Prefer the
    # PATH-safe executable name when possible; otherwise launch directly.
    if windows_service_requires_direct_launch(args):
        process = subprocess.Popen(
            list(args),
            cwd=cwd,
            env=env,
            creationflags=creationflags,
        )
        return LaunchedService(title=title, pid=process.pid, mode="window")

    process = subprocess.Popen(
        ["cmd", "/k", build_windows_service_command(title, args)],
        cwd=cwd,
        env=env,
        creationflags=creationflags,
    )
    return LaunchedService(title=title, pid=process.pid, mode="window")


def launch_linux_terminal_service(
    title: str,
    args: Sequence[str],
    cwd: str,
    env: dict[str, str],
) -> LaunchedService | None:
    terminal = resolve_linux_terminal()
    if terminal is None:
        return None
    terminal_name, terminal_path = terminal
    try:
        process = subprocess.Popen(
            build_linux_terminal_command(terminal_name, terminal_path, title, args, cwd),
            cwd=cwd,
            env=env,
            start_new_session=True,
        )
    except OSError:
        return None
    return LaunchedService(title=title, pid=process.pid, mode="terminal")


def launch_background_service(
    title: str,
    service_slug: str,
    args: Sequence[str],
    cwd: str,
    env: dict[str, str],
    log_root: str,
) -> LaunchedService:
    log_path = Path(log_root) / f"launcher_{service_slug}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stream = log_path.open("a", encoding="utf-8")
    stream.write(f"\n=== {title} ({datetime.now().isoformat(timespec='seconds')}) ===\n")
    stream.write(f"Command: {shell_join(args)}\n\n")
    stream.flush()
    process = subprocess.Popen(
        list(args),
        cwd=cwd,
        env=env,
        stdout=stream,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    stream.close()
    return LaunchedService(title=title, pid=process.pid, mode="background", log_path=str(log_path))


def write_backend_log_config(log_root: str) -> tuple[str, str]:
    log_path = Path(log_root) / "launcher_backend.log"
    config_path = Path(log_root) / ".launcher_backend_logging.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    formatter = {
        "format": "%(asctime)s.%(msecs)03d - %(name)s - %(levelname)s - %(message)s",
        "datefmt": "%Y-%m-%d %H:%M:%S",
    }
    config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"default": formatter},
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "default",
                "stream": "ext://sys.stderr",
            },
            "file": {
                "class": "logging.FileHandler",
                "formatter": "default",
                "filename": str(log_path),
                "encoding": "utf-8",
            },
        },
        "root": {"handlers": ["console", "file"], "level": "INFO"},
        "loggers": {
            "uvicorn": {"handlers": ["console", "file"], "level": "INFO", "propagate": False},
            "uvicorn.error": {"level": "INFO"},
            "uvicorn.access": {"handlers": ["console", "file"], "level": "INFO", "propagate": False},
        },
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return str(config_path), str(log_path)


def launch_service(
    title: str,
    service_slug: str,
    args: Sequence[str],
    cwd: str,
    env: dict[str, str],
    log_root: str,
) -> LaunchedService:
    if sys.platform == "win32":
        launch_args = list(args)
        log_path = None
        launch_env = env
        if service_slug == "backend":
            log_config_path, log_path = write_backend_log_config(log_root)
            launch_args.extend(["--log-config", log_config_path])
            launch_env = dict(env)
            launch_env["MOTO_BACKEND_CONSOLE_TITLE"] = title
        service = launch_windows_service(
            title,
            launch_args,
            cwd,
            launch_env,
            direct=service_slug == "backend",
        )
        return LaunchedService(
            title=service.title,
            pid=service.pid,
            mode=service.mode,
            log_path=log_path,
        )
    if is_linux():
        terminal_service = launch_linux_terminal_service(title, args, cwd, env)
        if terminal_service is not None:
            return terminal_service
    return launch_background_service(title, service_slug, args, cwd, env, log_root)


def terminate_process_tree(pid: int) -> None:
    """Best-effort termination of one launcher-owned process tree."""
    if pid <= 0 or not is_pid_running(pid):
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            os.kill(pid, 15)
    except (OSError, subprocess.SubprocessError):
        pass


def terminate_launched_service(service: LaunchedService | None) -> None:
    """Best-effort rollback for a service started by this launcher attempt."""
    if service is not None:
        terminate_process_tree(service.pid)


def remove_owned_runtime_lock(data_root: str, backend_pid: int) -> None:
    """Remove advisory metadata only when it belongs to this launch attempt."""
    if read_runtime_lock_pid(data_root) != backend_pid:
        return
    with contextlib.suppress(OSError):
        _runtime_lock_path(data_root).unlink(missing_ok=True)


def cleanup_relaunch_artifacts(cleanup_paths: list[Path]) -> None:
    if not cleanup_paths:
        return
    for cleanup_target in cleanup_paths:
        cleanup_path(cleanup_target)


def handle_available_updates(launcher_args: list[str]) -> bool:
    cprint("[Update] Checking for main-branch updates...", YELLOW)
    result = check_for_updates()

    if result.install_state.active_instance_count:
        count = result.install_state.active_instance_count
        suffix = "s" if count != 1 else ""
        cprint(f"[Update] Detected {count} launcher-managed instance{suffix} from this install.", YELLOW)

    if result.error:
        cprint(f"[Update] Skipping update check: {result.error}", YELLOW)
        write_update_notice(result)
        print()
        return True

    if result.warning:
        cprint(f"[Update] {result.warning}", YELLOW)

    if not result.update_available:
        write_update_notice(result)
        cprint(
            f"[Update] Launcher is already on {result.local_manifest.version} ({result.local_manifest.short_commit}).",
            GREEN,
        )
        print()
        return True

    remote_manifest = result.remote_manifest
    assert remote_manifest is not None
    cprint(
        f"[Update] Found {remote_manifest.version} ({remote_manifest.short_commit}) on GitHub main.",
        YELLOW,
    )

    if not result.can_apply_update:
        if not result.warning:
            cprint(f"[Update] {result.install_state.reason}", YELLOW)
        write_update_notice(result)
        cprint("[Update] Update notice saved — the app will show an in-app banner.", YELLOW)
        print()
        return True

    if launcher_is_noninteractive():
        cprint("[Update] Non-interactive launch: leaving the update for the in-app banner.", YELLOW)
        write_update_notice(result)
        print()
        return True

    if not show_yes_no_dialog("MOTO Update Available", build_update_prompt(result)):
        cprint("[Update] Continuing without applying the update.", YELLOW)
        write_update_notice(result)
        print()
        return True

    applied, message = apply_update(result, launcher_args, os.environ)
    cprint(f"[Update] {message}", GREEN if applied else YELLOW)
    print()
    return not applied


def check_python_installation() -> None:
    cprint("[1/8] Checking Python installation...", YELLOW)
    python_cmd = get_python_command()
    if not python_cmd:
        print()
        cprint("============================================================", RED)
        cprint(f"ERROR: Python {format_version_tuple(MIN_PYTHON_VERSION)}+ is required to run the launcher", RED)
        cprint("============================================================", RED)
        print()
        if is_linux():
            cprint("Install Python 3 and python3-venv, then launch via `bash linux-ubuntu-launcher.sh`.", YELLOW)
            cprint("Example: sudo apt install python3 python3-venv", YELLOW)
        else:
            cprint(f"Please install Python {format_version_tuple(MIN_PYTHON_VERSION)}+ from:", YELLOW)
            cprint("https://www.python.org/downloads/", YELLOW)
            print()
            cprint("IMPORTANT: Check 'Add Python to PATH' during installation", YELLOW)
        exit_with_pause(1)

    version = subprocess.check_output([python_cmd, "--version"], text=True).strip()
    if sys.version_info < MIN_PYTHON_VERSION:
        print()
        cprint("============================================================", RED)
        cprint(f"ERROR: Python {format_version_tuple(MIN_PYTHON_VERSION)}+ is required", RED)
        cprint("============================================================", RED)
        print()
        cprint(f"Current interpreter: {version} ({python_cmd})", YELLOW)
        if is_linux():
            cprint("Install a newer Python and relaunch via `bash linux-ubuntu-launcher.sh`.", YELLOW)
        else:
            cprint("The Windows one-click launcher can install Python 3.12 automatically when Python is missing.", YELLOW)
            cprint("If you launched this script directly, install Python 3.12 or double-click `Click To Launch MOTO.bat`.", YELLOW)
        exit_with_pause(1)
    cprint(version, GREEN)
    cprint(f"Interpreter: {python_cmd}", WHITE)
    if is_linux():
        if using_repo_local_venv():
            cprint("Using repo-local .venv for Ubuntu-safe package installs.", GREEN)
        else:
            cprint("Tip: `linux-ubuntu-launcher.sh` is the recommended Ubuntu 24.04 entrypoint because it keeps Python packages inside the repo-local .venv.", YELLOW)
    print()


def install_windows_nodejs() -> bool:
    if sys.platform != "win32":
        return False

    winget_cmd = resolve_command("winget.exe", "winget")
    if not winget_cmd:
        return False

    cprint("Attempting to install Node.js LTS with winget...", YELLOW)
    run_visible(
        [winget_cmd, "source", "update", "--name", "winget"],
        cwd=str(SCRIPT_DIR),
        check=False,
    )

    base_command = [
        winget_cmd,
        "install",
        "--id",
        "",
        "-e",
        "--source",
        "winget",
        "--accept-package-agreements",
        "--accept-source-agreements",
    ]
    package_ids = ("OpenJS.NodeJS.LTS", "OpenJS.NodeJS")
    scope_args = (["--scope", "user"], [])

    for package_id in package_ids:
        for scope_arg in scope_args:
            command = list(base_command)
            command[3] = package_id
            command.extend(scope_arg)
            scope_label = "user scope" if scope_arg else "default scope"
            cprint(f"Trying winget package {package_id} ({scope_label})...", YELLOW)
            if run_visible(command, cwd=str(SCRIPT_DIR), check=False) == 0:
                return True

    return False


def install_windows_git() -> tuple[str | None, str]:
    """Install Git with bounded winget fallbacks and return only a verified executable."""
    if sys.platform != "win32":
        return None, "Automatic Git installation is available only on Windows."

    winget_cmd = resolve_command("winget.exe", "winget")
    if not winget_cmd:
        return None, "Windows Package Manager (winget) was not found."

    cprint("Attempting to install Git for Lean 4 / Mathlib with winget...", YELLOW)
    run_visible(
        [winget_cmd, "source", "update", "--name", "winget"],
        cwd=str(SCRIPT_DIR),
        check=False,
    )

    base_command = [
        winget_cmd,
        "install",
        "--id",
        "Git.Git",
        "-e",
        "--source",
        "winget",
        "--accept-package-agreements",
        "--accept-source-agreements",
    ]
    last_detail = "Git installation did not provide a usable executable."
    for command in (base_command + ["--scope", "user"], base_command):
        scope_label = "user scope" if "--scope" in command else "default scope"
        cprint(f"Trying winget package Git.Git ({scope_label})...", YELLOW)
        run_visible(command, cwd=str(SCRIPT_DIR), check=False)
        refresh_windows_path_from_registry()
        git_cmd, last_detail = _verified_git_candidate()
        if git_cmd:
            return git_cmd, last_detail
    return None, last_detail


def check_node_installation() -> None:
    cprint("[2/8] Checking Node.js installation...", YELLOW)
    node_cmd = get_node_command()
    if not node_cmd:
        if sys.platform == "win32" and install_windows_nodejs():
            refresh_windows_path_from_registry()
            node_cmd = get_node_command()
        if not node_cmd:
            print()
            cprint("============================================================", RED)
            cprint("ERROR: Node.js is not installed or not in PATH", RED)
            cprint("============================================================", RED)
            print()
            if is_linux():
                cprint("Install Node.js 20.19+ or 22.12+ from nodejs.org or your Ubuntu package source, then retry.", YELLOW)
            else:
                cprint("Please install Node.js 20.19+ or 22.12+ from:", YELLOW)
                cprint("https://nodejs.org/", YELLOW)
                cprint("The Windows launcher tried winget packages `OpenJS.NodeJS.LTS` and `OpenJS.NodeJS`, but they were unavailable or failed.", YELLOW)
            exit_with_pause(1)

    npm_cmd = get_npm_command()
    if not npm_cmd:
        if sys.platform == "win32":
            refresh_windows_path_from_registry()
            npm_cmd = get_npm_command()
    if not npm_cmd:
        print()
        cprint("============================================================", RED)
        cprint("ERROR: npm is not available in PATH", RED)
        cprint("============================================================", RED)
        print()
        cprint("Node.js appears to be installed, but npm could not be found.", YELLOW)
        if is_linux():
            cprint("Reinstall Node.js and ensure both `node` and `npm` are available in PATH.", YELLOW)
        else:
            cprint("Reinstall Node.js from https://nodejs.org/ and ensure npm is included in PATH.", YELLOW)
        exit_with_pause(1)

    node_version = subprocess.check_output([node_cmd, "--version"], text=True).strip()
    parsed_node_version = parse_version_tuple(node_version)
    if not parsed_node_version or not node_version_is_supported(parsed_node_version):
        if sys.platform == "win32" and install_windows_nodejs():
            refresh_windows_path_from_registry()
            node_cmd = get_standard_windows_node_file("node.exe") or get_node_command() or node_cmd
            npm_cmd = get_standard_windows_node_file("npm.cmd") or get_npm_command() or npm_cmd
            node_version = subprocess.check_output([node_cmd, "--version"], text=True).strip()
            parsed_node_version = parse_version_tuple(node_version)

    if not parsed_node_version or not node_version_is_supported(parsed_node_version):
        print()
        cprint("============================================================", RED)
        cprint("ERROR: Node.js 20.19+ or 22.12+ is required", RED)
        cprint("============================================================", RED)
        print()
        cprint(f"Current Node.js version: {node_version}", YELLOW)
        if is_linux():
            cprint("Install Node.js 20.19+ or 22.12+ from nodejs.org or your Ubuntu package source, then retry.", YELLOW)
        else:
            cprint("Install Node.js LTS from https://nodejs.org/ or rerun the launcher after winget is available.", YELLOW)
        exit_with_pause(1)

    npm_version = subprocess.check_output([npm_cmd, "--version"], text=True).strip()
    ensure_windows_node_on_path(node_cmd, npm_cmd)
    cprint(f"Node: {node_version}", GREEN)
    cprint(f"npm: {npm_version}", GREEN)
    print()


def prepare_runtime_and_environment() -> tuple[InstanceRuntime, str, str, dict[str, str]]:
    cprint("[3/8] Resolving instance runtime...", YELLOW)
    runtime = resolve_instance_runtime()
    frontend_url = f"http://localhost:{runtime.frontend_port}"
    backend_url = f"http://localhost:{runtime.backend_port}"
    user_uploads = os.path.join(runtime.data_root, "user_uploads")

    for directory in (runtime.data_root, runtime.log_root, user_uploads):
        os.makedirs(directory, exist_ok=True)

    last_record = load_last_instance_record()
    reused_from_record = (
        last_record is not None
        and sanitize_instance_id(last_record.get("instance_id")) == runtime.instance_id
        and not runtime.explicit_override
    )

    if runtime.explicit_override:
        cprint(
            "Explicit instance overrides detected (MOTO_INSTANCE_ID / MOTO_DATA_ROOT / "
            "MOTO_SECRET_NAMESPACE). This launch will NOT update the persisted last-instance "
            "record so a plain relaunch still points back at your default setup.",
            YELLOW,
        )
    elif runtime.is_default:
        if reused_from_record:
            cprint(
                "Reusing the default instance runtime (shared keyring namespace, stable data root).",
                GREEN,
            )
        else:
            cprint("Using default instance storage (shared keyring namespace).", GREEN)
    else:
        if reused_from_record:
            cprint(
                "Reusing previously launched instance runtime (same keyring namespace, same data root).",
                GREEN,
            )
        else:
            cprint("Launching an isolated instance with its own data root and keyring namespace.", GREEN)

    cprint(f"Instance ID: {runtime.instance_id}", CYAN)
    cprint(f"Backend URL: {backend_url}", GREEN)
    cprint(f"Frontend URL: {frontend_url}", GREEN)
    cprint(f"Data root: {runtime.data_root}", WHITE)
    cprint(f"Log root: {runtime.log_root}", WHITE)
    if runtime.secret_namespace:
        cprint("Keyring namespace: configured for this instance", WHITE)
    else:
        cprint("Keyring namespace: shared default store", WHITE)
    print()

    env = os.environ.copy()
    env["MOTO_INSTANCE_ID"] = runtime.instance_id
    env["MOTO_DATA_ROOT"] = runtime.data_root
    env["MOTO_LOG_ROOT"] = runtime.log_root
    env["MOTO_BACKEND_HOST"] = runtime.backend_host
    env["HOST"] = runtime.backend_host
    env["MOTO_BACKEND_PORT"] = str(runtime.backend_port)
    env["PORT"] = str(runtime.backend_port)
    env["MOTO_FRONTEND_PORT"] = str(runtime.frontend_port)
    env["FRONTEND_PORT"] = str(runtime.frontend_port)
    env["VITE_MOTO_FRONTEND_PORT"] = str(runtime.frontend_port)
    env["VITE_MOTO_BACKEND_URL"] = backend_url
    env["VITE_MOTO_INSTANCE_ID"] = runtime.instance_id
    env["VITE_MOTO_DATA_ROOT_DISPLAY"] = runtime.data_root
    desktop_api_token = os.environ.get("MOTO_DESKTOP_API_TOKEN") or secrets.token_urlsafe(32)
    env["MOTO_DESKTOP_API_TOKEN"] = desktop_api_token
    env["VITE_MOTO_DESKTOP_API_TOKEN"] = desktop_api_token

    if runtime.storage_prefix:
        env["MOTO_FRONTEND_STORAGE_PREFIX"] = runtime.storage_prefix
        env["VITE_MOTO_STORAGE_PREFIX"] = runtime.storage_prefix
    else:
        env.pop("MOTO_FRONTEND_STORAGE_PREFIX", None)
        env.pop("VITE_MOTO_STORAGE_PREFIX", None)

    if runtime.secret_namespace:
        env["MOTO_SECRET_NAMESPACE"] = runtime.secret_namespace
    else:
        env.pop("MOTO_SECRET_NAMESPACE", None)

    return runtime, frontend_url, backend_url, env


def install_python_dependencies() -> None:
    cprint("[4/8] Installing Python dependencies...", YELLOW)
    cprint("Upgrading pip and checking packages...", YELLOW)
    print()
    python_cmd = get_python_command()
    run_silent([python_cmd, "-m", "pip", "install", "--upgrade", "pip"], cwd=str(SCRIPT_DIR))
    result = run_visible(
        [python_cmd, "-m", "pip", "install", "--upgrade", "-r", "requirements.txt"],
        cwd=str(SCRIPT_DIR),
        check=False,
    )
    if result != 0:
        print()
        cprint("============================================================", RED)
        cprint("ERROR: Failed to install Python dependencies", RED)
        cprint("============================================================", RED)
        print()
        cprint("Please check:", YELLOW)
        cprint("- Internet connection is working", YELLOW)
        cprint("- You have permission to install packages", YELLOW)
        if is_linux():
            cprint("- On Ubuntu 24.04, prefer launching via `bash linux-ubuntu-launcher.sh` so installs stay inside the repo-local .venv", YELLOW)
            cprint("- If venv creation fails, install `python3-venv` first", YELLOW)
        exit_with_pause(1)
    cprint("Python dependencies up to date", GREEN)
    print()


def _probe_chromadb_native_bindings() -> tuple[bool, str]:
    """Probe ChromaDB's native extension in a clean child interpreter."""
    python_cmd = get_python_command()
    if not python_cmd:
        return False, "Python interpreter could not be resolved."
    result = subprocess.run(
        [python_cmd, "-c", "import chromadb_rust_bindings"],
        cwd=str(SCRIPT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    diagnostic = (result.stderr or result.stdout or "").strip()
    return result.returncode == 0, diagnostic


def _windows_python_architecture() -> str | None:
    """Return the VC runtime architecture required by this Python process."""
    python_platform = sysconfig.get_platform().lower()
    if python_platform in {"win-arm64", "win-aarch64"}:
        return "arm64"
    if python_platform in {"win-amd64", "win-x86_64"}:
        return "x64"
    if python_platform in {"win32", "win-x86"}:
        return "x86"
    # Some embeddable/custom Windows distributions do not expose a standard
    # sysconfig platform. Use the process bitness only for conventional x86 hosts.
    machine = platform.machine().lower()
    if struct.calcsize("P") == 8 and machine in {"amd64", "x86_64"}:
        return "x64"
    if struct.calcsize("P") == 4 and machine in {"x86", "i386", "i686", "amd64", "x86_64"}:
        return "x86"
    return None


def install_windows_vc_runtime() -> bool:
    """Install the native runtime required by ChromaDB's Windows wheel."""
    if sys.platform != "win32":
        return False

    winget_cmd = resolve_command("winget.exe", "winget")
    if not winget_cmd:
        return False

    architecture = _windows_python_architecture()
    package_id = WINDOWS_VC_REDIST_PACKAGE_IDS.get(architecture or "")
    if not package_id:
        return False

    cprint("Installing the Microsoft Visual C++ runtime required by ChromaDB...", YELLOW)
    run_visible(
        [winget_cmd, "source", "update", "--name", "winget"],
        cwd=str(SCRIPT_DIR),
        check=False,
    )
    command = [
        winget_cmd,
        "install",
        "--id",
        package_id,
        "-e",
        "--source",
        "winget",
        "--accept-package-agreements",
        "--accept-source-agreements",
        "--silent",
    ]
    return run_visible(command, cwd=str(SCRIPT_DIR), check=False) == 0


def ensure_python_native_dependencies() -> None:
    """Fail before service startup if required Windows native modules cannot load."""
    if sys.platform != "win32":
        return

    available, initial_diagnostic = _probe_chromadb_native_bindings()
    if available:
        return

    print()
    cprint("ChromaDB's Windows native module could not load.", YELLOW)
    cprint("Attempting a one-time Microsoft Visual C++ runtime installation...", YELLOW)
    install_windows_vc_runtime()
    repaired, repair_diagnostic = _probe_chromadb_native_bindings()
    if repaired:
        cprint("Microsoft Visual C++ runtime ready; ChromaDB native module verified.", GREEN)
        print()
        return

    diagnostic = repair_diagnostic or initial_diagnostic
    diagnostic_suffix = f" Native loader diagnostic: {diagnostic[:500]}" if diagnostic else ""
    architecture = _windows_python_architecture()
    architecture_label = architecture or "unknown architecture"
    runtime_url = WINDOWS_VC_REDIST_URLS.get(
        architecture or "",
        "https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist",
    )
    print()
    raise RuntimeError(
        "ChromaDB's native Windows module could not load. "
        "The launcher could not install or verify the Microsoft Visual C++ "
        f"2015-2022 Redistributable ({architecture_label}). Install or repair it from "
        f"{runtime_url} and launch MOTO again."
        f"{diagnostic_suffix}"
    )


def install_playwright_browser() -> None:
    cprint("[4b/8] Installing Playwright Chromium browser for PDF generation...", YELLOW)
    cprint("This is a one-time download (~150MB) and may take a few minutes...", YELLOW)
    print()
    python_cmd = get_python_command()
    result = run_visible([python_cmd, "-m", "playwright", "install", "chromium"], cwd=str(SCRIPT_DIR), check=False)
    if result != 0:
        print()
        cprint("WARNING: Playwright Chromium install failed.", YELLOW)
        cprint("PDF generation will not be available until resolved.", YELLOW)
        cprint(f"Retry manually: {python_cmd} -m playwright install chromium", YELLOW)
        if is_linux():
            cprint("Ubuntu 24.04 may also require desktop/browser system libraries before Playwright can launch Chromium successfully.", YELLOW)
        cprint("Continuing startup anyway...", YELLOW)
    else:
        cprint("Playwright Chromium ready!", GREEN)
    print()


def _prepend_path_entry(path_entry: str, env: dict[str, str]) -> None:
    """Prepend a directory to PATH for the current process and child services."""
    if not path_entry:
        return
    prepend_process_path_entry(path_entry)
    env["PATH"] = os.environ.get("PATH", "")


def _write_lean_workspace_files(workspace_dir: Path) -> None:
    """Create the reusable Lean 4 Mathlib workspace files."""
    workspace_dir.mkdir(parents=True, exist_ok=True)

    lean_toolchain_path = workspace_dir / "lean-toolchain"
    if not lean_toolchain_path.exists():
        lean_toolchain_path.write_text("leanprover/lean4:stable\n", encoding="utf-8")

    lakefile_path = workspace_dir / "lakefile.lean"
    if not lakefile_path.exists():
        lakefile_path.write_text(
            "\n".join(
                [
                    "import Lake",
                    "open Lake DSL",
                    "",
                    "package «moto_proof_workspace» where",
                    "",
                    "require mathlib from git",
                    '  "https://github.com/leanprover-community/mathlib4.git"',
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    root_file_path = workspace_dir / "MOTOProofWorkspace.lean"
    if not root_file_path.exists():
        root_file_path.write_text("import Mathlib\n", encoding="utf-8")


def _remove_unusable_lean_workspace(workspace_dir: Path) -> None:
    """Delete a MOTO Lean workspace that sits too deep for Lean's tools on Windows."""
    if not workspace_dir.is_dir() or not is_moto_lean_workspace(workspace_dir):
        return
    target = str(workspace_dir.resolve())
    if os.name == "nt" and not target.startswith("\\\\?\\"):
        # Extended-length form: Python only gets long paths natively when the
        # system long-path setting is on, and Mathlib's files are past MAX_PATH.
        if target.startswith("\\\\"):
            target = "\\\\?\\UNC\\" + target[2:]
        else:
            target = "\\\\?\\" + target
    freed_bytes = 0
    for dirpath, _dirnames, filenames in os.walk(target):
        for filename in filenames:
            with contextlib.suppress(OSError):
                freed_bytes += os.path.getsize(os.path.join(dirpath, filename))

    def clear_read_only(func, path, _error) -> None:
        os.chmod(path, stat.S_IWRITE)
        func(path)

    handler = {"onexc": clear_read_only} if sys.version_info >= (3, 12) else {"onerror": clear_read_only}
    try:
        rmtree(target, **handler)
    except OSError as exc:
        cprint(f"WARNING: Could not remove the old Lean workspace at {workspace_dir}: {exc}", YELLOW)
        return
    freed = (
        f"{freed_bytes / 1024 ** 3:.1f} GB"
        if freed_bytes >= 1024 ** 3
        else f"{freed_bytes / 1024 ** 2:.0f} MB"
    )
    cprint(
        f"Removed the old Lean workspace inside the MOTO folder ({freed} freed); "
        "Lean can't read files that deep.",
        GREEN,
    )


def _probe_git_command(git_cmd: str | None) -> tuple[bool, str]:
    if not git_cmd:
        return False, "Git executable was not found."
    try:
        result = subprocess.run(
            [git_cmd, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        return False, str(exc)
    output = (result.stdout or result.stderr or "").strip()
    return result.returncode == 0, output or f"Git exited with status {result.returncode}."


def _verified_git_candidate() -> tuple[str | None, str]:
    candidates = [get_git_command()]
    if sys.platform == "win32":
        candidates.append(get_standard_windows_git_file())
    seen: set[str] = set()
    last_detail = "Git executable was not found."
    for candidate in candidates:
        if not candidate:
            continue
        normalized = str(Path(candidate).resolve())
        if normalized in seen:
            continue
        seen.add(normalized)
        ready, detail = _probe_git_command(normalized)
        last_detail = detail
        if ready:
            return normalized, detail
    return None, last_detail


def ensure_git_for_lean(env: dict[str, str]) -> str | None:
    """Return a verified Git executable and expose it to Lake child processes."""
    git_cmd, git_detail = _verified_git_candidate()

    if not git_cmd and sys.platform == "win32":
        cprint("Git is required for the Lean 4 Mathlib workspace but was not detected.", YELLOW)
        git_cmd, git_detail = install_windows_git()

    if not git_cmd:
        cprint("WARNING: Git is unavailable -- Lean 4 proof verification will be skipped.", YELLOW)
        cprint(f"Git check: {git_detail}", YELLOW)
        if sys.platform == "win32":
            cprint("Install Git for Windows from https://git-scm.com/download/win and relaunch MOTO.", YELLOW)
        elif is_linux():
            cprint("Install Git with `sudo apt install git` and relaunch MOTO.", YELLOW)
        else:
            cprint("Install Git and ensure `git` is available in PATH, then relaunch MOTO.", YELLOW)
        return None

    _prepend_path_entry(str(Path(git_cmd).parent), env)
    cprint(f"Git ready: {git_detail}", GREEN)
    return git_cmd


def _download_file(url: str, destination: Path) -> None:
    """Download a remote file to disk using the standard library.

    Writes to a sibling temp file first, then atomically renames on success so
    a partial download caused by a timeout or interruption never leaves a
    corrupt file at the destination path.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    try:
        request = Request(url, headers={"User-Agent": "MOTO Launcher"})
        with verified_urlopen(request) as response, tmp.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
        tmp.replace(destination)
    except Exception:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _extract_archive(archive_path: Path, destination: Path) -> None:
    """Extract a zip or tarball into the destination directory."""
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()

    def ensure_member_target(member_name: str) -> None:
        target = (destination_root / member_name).resolve()
        try:
            target.relative_to(destination_root)
        except ValueError as exc:
            raise RuntimeError(f"Archive member escapes destination: {member_name}") from exc

    archive_name = archive_path.name.lower()
    if archive_name.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                ensure_member_target(member.filename)
            archive.extractall(destination)
        return
    if archive_name.endswith(".tar.gz") or archive_name.endswith(".tgz"):
        with tarfile.open(archive_path, "r:gz") as archive:
            for member in archive.getmembers():
                ensure_member_target(member.name)
                target = (destination_root / member.name).resolve()
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile():
                    raise RuntimeError(f"Unsupported archive member type: {member.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"Could not read archive member: {member.name}")
                with source, target.open("wb") as output:
                    copyfileobj(source, output)
        return
    raise RuntimeError(f"Unsupported archive format: {archive_path.name}")


def _is_valid_archive(archive_path: Path) -> bool:
    """Return True when the file at archive_path is a readable zip or tarball."""
    try:
        name = archive_path.name.lower()
        if name.endswith(".zip"):
            return zipfile.is_zipfile(archive_path)
        if name.endswith(".tar.gz") or name.endswith(".tgz"):
            return tarfile.is_tarfile(archive_path)
        return False
    except OSError:
        return False


def _detect_z3_asset_name() -> tuple[str, tuple[str, ...]]:
    """Return the preferred platform marker and fallback markers for Z3 assets."""
    machine = platform.machine().lower()
    if machine in {"x86_64", "amd64"}:
        arch_markers = ("x64",)
    elif machine in {"aarch64", "arm64"}:
        arch_markers = ("arm64", "aarch64")
    else:
        raise RuntimeError(f"Unsupported architecture for automatic Z3 install: {machine}")

    if sys.platform == "win32":
        return "win", arch_markers
    if is_linux():
        return "glibc", arch_markers
    raise RuntimeError(f"Automatic Z3 install is unsupported on platform: {sys.platform}")


def _select_z3_asset(assets: list[dict[str, str]]) -> dict[str, str]:
    """Pick the best-matching release asset for the current platform."""
    platform_marker, arch_markers = _detect_z3_asset_name()
    candidates = [
        asset
        for asset in assets
        if isinstance(asset, dict)
        and asset.get("name")
        and asset.get("browser_download_url")
        and ".sig" not in asset["name"].lower()
        and any(marker in asset["name"].lower() for marker in arch_markers)
    ]

    for asset in candidates:
        name = asset["name"].lower()
        if platform_marker in name and (name.endswith(".zip") or name.endswith(".tar.gz") or name.endswith(".tgz")):
            return asset

    readable_assets = ", ".join(asset.get("name", "<unknown>") for asset in assets if isinstance(asset, dict))
    raise RuntimeError(f"Could not find a matching Z3 release asset. Available assets: {readable_assets}")


def _find_z3_binary(search_root: Path) -> Path | None:
    """Locate the extracted Z3 executable."""
    candidate_names = ("z3.exe", "z3") if sys.platform == "win32" else ("z3",)
    for candidate_name in candidate_names:
        for candidate in search_root.rglob(candidate_name):
            if candidate.is_file():
                return candidate
    return None


def _select_elan_windows_asset(assets: list[dict[str, str]]) -> dict[str, str]:
    """Pick the best-matching Windows elan release asset for the current architecture.

    Upstream elan no longer publishes a bare ``elan-init.exe``; instead it ships
    per-platform zip archives (for example ``elan-x86_64-pc-windows-msvc.zip``)
    that contain ``elan-init.exe`` inside. We prefer the native architecture and
    fall back to x86_64 so ARM64 Windows hosts can still bootstrap via emulation.
    """
    machine = platform.machine().lower()
    if machine in {"aarch64", "arm64"}:
        preferred_markers = ("aarch64-pc-windows", "arm64-pc-windows")
        fallback_markers = ("x86_64-pc-windows", "amd64-pc-windows")
    else:
        preferred_markers = ("x86_64-pc-windows", "amd64-pc-windows")
        fallback_markers: tuple[str, ...] = ()

    candidates = [
        asset
        for asset in assets
        if isinstance(asset, dict)
        and asset.get("name")
        and asset.get("browser_download_url")
        and asset["name"].lower().endswith(".zip")
        and ".sig" not in asset["name"].lower()
    ]

    for markers in (preferred_markers, fallback_markers):
        for asset in candidates:
            name = asset["name"].lower()
            if any(marker in name for marker in markers):
                return asset

    readable_assets = ", ".join(asset.get("name", "<unknown>") for asset in assets if isinstance(asset, dict))
    raise RuntimeError(
        f"Could not find a matching elan release asset for Windows. Available assets: {readable_assets}"
    )


def _find_elan_installer(search_root: Path) -> Path | None:
    """Locate the extracted elan-init installer executable."""
    if not search_root.exists():
        return None
    candidate_names = ("elan-init.exe",) if sys.platform == "win32" else ("elan-init",)
    for candidate_name in candidate_names:
        for candidate in search_root.rglob(candidate_name):
            if candidate.is_file():
                return candidate
    return None


def _set_lean_env_flags(
    env: dict[str, str],
    *,
    enabled: bool,
    lean_path: str = "",
    workspace_dir: str = "",
    unavailable_reason: str = "",
) -> None:
    env["MOTO_LEAN4_RUNTIME_AVAILABLE"] = "1" if enabled else "0"
    env["MOTO_LEAN4_UNAVAILABLE_REASON"] = "" if enabled else unavailable_reason
    env["MOTO_LEAN4_ENABLED"] = "1" if enabled else "0"
    env["MOTO_LEAN4_PATH"] = lean_path
    env["MOTO_LEAN4_WORKSPACE_DIR"] = workspace_dir
    env["MOTO_LEAN4_PROOF_TIMEOUT"] = env.get("MOTO_LEAN4_PROOF_TIMEOUT", "").strip() or "2000"
    env["MOTO_LEAN4_LSP_ENABLED"] = (
        env.get("MOTO_LEAN4_LSP_ENABLED", "").strip()
        if enabled and env.get("MOTO_LEAN4_LSP_ENABLED", "").strip()
        else ("1" if enabled else "0")
    )
    env["MOTO_LEAN4_LSP_IDLE_TIMEOUT"] = env.get("MOTO_LEAN4_LSP_IDLE_TIMEOUT", "").strip() or "600"


def _set_smt_env_flags(
    env: dict[str, str],
    *,
    enabled: bool,
    z3_path: str = "",
) -> None:
    env["MOTO_SMT_ENABLED"] = "1" if enabled else "0"
    env["MOTO_Z3_PATH"] = z3_path
    env["MOTO_SMT_TIMEOUT"] = env.get("MOTO_SMT_TIMEOUT", "").strip() or "300"


def install_lean4(
    runtime: InstanceRuntime,
    env: dict[str, str],
    *,
    _is_repair: bool = False,
) -> None:
    """
    Ensure Lean 4 / elan is available for proof verification.

    This step is intentionally non-fatal: if installation fails, MOTO still
    launches and simply skips automated proof verification.
    """
    if not _is_repair:
        cprint("[4c/8] Checking Lean 4 / elan for proof verification...", YELLOW)
        print()

    git_cmd = ensure_git_for_lean(env)
    if not git_cmd:
        _set_lean_env_flags(env, enabled=False, unavailable_reason="git_unavailable")
        print()
        return

    elan_bin_dir = Path.home() / ".elan" / "bin"
    lean_cmd = get_lean_command()

    if lean_cmd and elan_bin_dir.exists():
        _prepend_path_entry(str(elan_bin_dir), env)

    if not lean_cmd:
        cprint("Lean 4 not detected. Attempting one-time elan installation...", YELLOW)
        try:
            if sys.platform == "win32":
                managed_root = Path(runtime.data_root) / "elan"
                release_request = Request(
                    "https://api.github.com/repos/leanprover/elan/releases/latest",
                    headers={
                        "User-Agent": "MOTO Launcher",
                        "Accept": "application/vnd.github+json",
                    },
                )
                with verified_urlopen(release_request, timeout=60) as response:
                    release_payload = json.loads(response.read().decode("utf-8"))

                asset = _select_elan_windows_asset(list(release_payload.get("assets") or []))
                archive_path = managed_root / "downloads" / asset["name"]
                install_root = managed_root / "current"

                if archive_path.exists() and not _is_valid_archive(archive_path):
                    cprint("Cached elan archive appears corrupt — re-downloading...", YELLOW)
                    archive_path.unlink(missing_ok=True)

                if not archive_path.exists():
                    _download_file(asset["browser_download_url"], archive_path)

                installer_path = _find_elan_installer(install_root)
                if installer_path is None:
                    _extract_archive(archive_path, install_root)
                    installer_path = _find_elan_installer(install_root)

                if installer_path is None:
                    raise RuntimeError(
                        "elan archive extracted successfully, but elan-init.exe could not be located."
                    )

                install_result = run_visible(
                    [
                        str(installer_path),
                        "-y",
                        "--default-toolchain",
                        "leanprover/lean4:stable",
                    ],
                    cwd=str(SCRIPT_DIR),
                    check=False,
                )
                if install_result != 0:
                    raise RuntimeError("elan installer exited with a non-zero status.")
            else:
                install_result = subprocess.run(
                    [
                        "sh",
                        "-c",
                        "curl -fsSL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain leanprover/lean4:stable",
                    ],
                    cwd=str(SCRIPT_DIR),
                    check=False,
                ).returncode
                if install_result != 0:
                    raise RuntimeError("elan install script exited with a non-zero status.")
        except Exception as exc:
            print()
            cprint("WARNING: Lean 4 not available -- proof verification will be skipped.", YELLOW)
            cprint(str(exc), YELLOW)
            _set_lean_env_flags(env, enabled=False, unavailable_reason="lean_install_failed")
            print()
            return

    if elan_bin_dir.exists():
        _prepend_path_entry(str(elan_bin_dir), env)

    lean_cmd = get_lean_command()
    lake_cmd = get_lake_command()
    if not lean_cmd or not lake_cmd:
        # Tooling is incomplete (e.g. lake missing after a partial elan update).
        # Attempt the same wipe-and-retry repair before giving up.
        cprint("Lean 4 tooling is incomplete (lean or lake not found after install).", YELLOW)
        if env.get("_MOTO_LEAN4_REPAIR_ATTEMPTED") != "1":
            cprint("Attempting to repair by wiping elan and reinstalling...", YELLOW)
            print()
            try:
                if elan_bin_dir.parent.exists():
                    rmtree(str(elan_bin_dir.parent), ignore_errors=True)
                managed_elan_root = Path(runtime.data_root) / "elan"
                if managed_elan_root.exists():
                    rmtree(str(managed_elan_root), ignore_errors=True)
                env["_MOTO_LEAN4_REPAIR_ATTEMPTED"] = "1"
                install_lean4(runtime, env, _is_repair=True)
                return
            except Exception as repair_exc:
                cprint("WARNING: Lean 4 repair failed -- proof verification will be skipped.", YELLOW)
                cprint(str(repair_exc), YELLOW)
        else:
            cprint("WARNING: Lean 4 tooling still incomplete after repair -- proof verification will be skipped.", YELLOW)
        _set_lean_env_flags(env, enabled=False, unavailable_reason="lean_or_lake_unavailable")
        print()
        return

    try:
        lean_version = subprocess.check_output([lean_cmd, "--version"], text=True).strip()
        cprint(f"Lean 4 ready: {lean_version}", GREEN)
    except Exception as exc:
        # The lean binary exists but is broken (corrupted toolchain, bad elan state,
        # incomplete update, etc.).  Wipe the elan directory and retry installation
        # once rather than giving up — this is the same non-fatal install path used
        # when Lean is missing entirely.
        cprint("Lean 4 version check failed — installation may be corrupt.", YELLOW)
        cprint(str(exc), YELLOW)
        if env.get("_MOTO_LEAN4_REPAIR_ATTEMPTED") != "1":
            cprint("Attempting to repair by wiping elan and reinstalling...", YELLOW)
            print()
            try:
                if elan_bin_dir.parent.exists():
                    rmtree(str(elan_bin_dir.parent), ignore_errors=True)
                managed_elan_root = Path(runtime.data_root) / "elan"
                if managed_elan_root.exists():
                    rmtree(str(managed_elan_root), ignore_errors=True)
                # Verify the wipe actually removed the binary — on Windows, file
                # locks from the just-invoked lean process can cause rmtree to
                # silently skip files when ignore_errors=True.
                if get_lean_command() is not None:
                    raise RuntimeError(
                        "Could not remove corrupt Lean binary (file may be locked). "
                        "Try closing any running Lean processes and relaunching MOTO."
                    )
                env["_MOTO_LEAN4_REPAIR_ATTEMPTED"] = "1"
                install_lean4(runtime, env, _is_repair=True)
                return
            except Exception as repair_exc:
                cprint("WARNING: Lean 4 repair failed -- proof verification will be skipped.", YELLOW)
                cprint(str(repair_exc), YELLOW)
        else:
            cprint("WARNING: Lean 4 still broken after repair -- proof verification will be skipped.", YELLOW)
        _set_lean_env_flags(env, enabled=False, unavailable_reason="lean_version_check_failed")
        print()
        return

    if sys.platform == "win32":
        try:
            subprocess.run(
                [git_cmd, "config", "--global", "core.longpaths", "true"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            cprint(f"WARNING: Could not enable Git long paths automatically: {exc}", YELLOW)

    in_root_workspace = Path(runtime.data_root) / "lean4_workspace"
    workspace_dir = lean_workspace_dir_for(runtime.data_root, is_windows=sys.platform == "win32")
    if workspace_dir != in_root_workspace:
        cprint(
            "MOTO's folder path is too long for Mathlib on Windows, so Lean's workspace "
            f"lives in {workspace_dir}.",
            GREEN,
        )
        _remove_unusable_lean_workspace(in_root_workspace)
    path_problem = windows_workspace_path_problem(
        str(workspace_dir),
        is_windows=sys.platform == "win32",
    )
    if path_problem is not None:
        cprint(
            "WARNING: MOTO's folder path is too long for Lean on Windows; "
            "proof verification will be skipped.",
            YELLOW,
        )
        cprint(describe_workspace_path_problem(path_problem), YELLOW)
        cprint(WORKSPACE_PATH_GUIDANCE, YELLOW)
        _set_lean_env_flags(env, enabled=False, unavailable_reason="lean_workspace_path_too_long")
        print()
        return
    try:
        _write_lean_workspace_files(workspace_dir)
    except Exception as exc:
        cprint("WARNING: Lean 4 workspace files could not be prepared; proof verification will be skipped.", YELLOW)
        cprint(str(exc), YELLOW)
        _set_lean_env_flags(env, enabled=False, unavailable_reason="lean_workspace_unavailable")
        print()
        return

    _set_lean_env_flags(
        env,
        enabled=True,
        lean_path=str(Path(lean_cmd).resolve()),
        workspace_dir=str(workspace_dir.resolve()),
    )
    cprint(f"Lean 4 workspace: {workspace_dir}", GREEN)
    print()


def install_z3(runtime: InstanceRuntime, env: dict[str, str]) -> None:
    """
    Ensure Z3 is available for optional SMT workflows.

    This step is intentionally non-fatal: if installation fails, MOTO still
    launches and simply disables SMT-related runtime wiring.
    """
    cprint("[4d/8] Checking optional Z3 / SMT solver...", YELLOW)
    print()

    managed_root = Path(runtime.data_root) / "z3"
    z3_cmd = get_z3_command()

    if not z3_cmd and managed_root.exists():
        managed_binary = _find_z3_binary(managed_root)
        if managed_binary is not None:
            _prepend_path_entry(str(managed_binary.parent), env)
            z3_cmd = str(managed_binary.resolve())

    if not z3_cmd:
        cprint("Z3 not detected. Attempting one-time download...", YELLOW)
        try:
            release_request = Request(
                "https://api.github.com/repos/Z3Prover/z3/releases/latest",
                headers={
                    "User-Agent": "MOTO Launcher",
                    "Accept": "application/vnd.github+json",
                },
            )
            with verified_urlopen(release_request, timeout=60) as response:
                release_payload = json.loads(response.read().decode("utf-8"))

            asset = _select_z3_asset(list(release_payload.get("assets") or []))
            archive_path = managed_root / "downloads" / asset["name"]
            install_root = managed_root / "current"

            if archive_path.exists() and not _is_valid_archive(archive_path):
                cprint("Cached Z3 archive appears corrupt — re-downloading...", YELLOW)
                archive_path.unlink(missing_ok=True)

            if not archive_path.exists():
                _download_file(asset["browser_download_url"], archive_path)

            if not install_root.exists() or _find_z3_binary(install_root) is None:
                _extract_archive(archive_path, install_root)

            managed_binary = _find_z3_binary(install_root)
            if managed_binary is None:
                raise RuntimeError("Z3 archive extracted successfully, but the z3 binary could not be located.")

            if sys.platform != "win32":
                managed_binary.chmod(managed_binary.stat().st_mode | 0o111)

            _prepend_path_entry(str(managed_binary.parent), env)
            z3_cmd = str(managed_binary.resolve())
        except Exception as exc:
            print()
            cprint("WARNING: Z3 is not available -- SMT integration will remain disabled.", YELLOW)
            cprint(str(exc), YELLOW)
            _set_smt_env_flags(env, enabled=False)
            print()
            return

    try:
        z3_version = subprocess.check_output(
            [z3_cmd, "-version"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
        cprint(f"Z3 ready: {z3_version}", GREEN)
    except Exception as exc:
        cprint("WARNING: Z3 failed during version check -- SMT integration will remain disabled.", YELLOW)
        cprint(str(exc), YELLOW)
        _set_smt_env_flags(env, enabled=False)
        print()
        return

    _set_smt_env_flags(
        env,
        enabled=True,
        z3_path=str(Path(z3_cmd).resolve()),
    )
    cprint(f"Z3 binary: {z3_cmd}", GREEN)
    print()


def run_frontend_npm_audit(npm_cmd: str, frontend_path: str) -> bool:
    """Run read-only high/critical npm audit and return whether the user should be warned."""
    audit_result = subprocess.run(
        [npm_cmd, "audit", "--audit-level=high"],
        cwd=frontend_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    audit_output = (audit_result.stdout or "").strip()
    if audit_output:
        print(audit_output)

    if audit_result.returncode == 0:
        return False

    cprint(
        "WARNING: npm reported high/critical frontend dependency advisories. "
        "The launcher will not rewrite dependencies locally; the auto-updater will apply the tested fix "
        "with the next MOTO update after maintainers update the lockfile.",
        YELLOW,
    )
    return True


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frontend_lockfile_install_current(frontend_dir: Path, package_lock_path: Path) -> bool:
    marker_path = frontend_dir / "node_modules" / ".moto_package_lock.sha256"
    if not marker_path.exists():
        return False
    try:
        return marker_path.read_text(encoding="utf-8").strip() == file_sha256(package_lock_path)
    except OSError:
        return False


def write_frontend_lockfile_install_marker(frontend_dir: Path, package_lock_path: Path) -> None:
    marker_path = frontend_dir / "node_modules" / ".moto_package_lock.sha256"
    try:
        marker_path.parent.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(file_sha256(package_lock_path), encoding="utf-8")
    except OSError as exc:
        cprint(f"WARNING: Could not write frontend dependency marker: {exc}", YELLOW)


def npm_output_is_windows_file_lock_error(output: str) -> bool:
    normalized = (output or "").lower()
    return "eperm" in normalized and ("unlink" in normalized or "operation not permitted" in normalized)


def frontend_install_command(npm_cmd: str, frontend_dir: Path, package_lock_path: Path) -> list[str]:
    if not package_lock_path.exists():
        return [npm_cmd, "install"]

    node_modules_path = frontend_dir / "node_modules"
    if node_modules_path.exists():
        return [npm_cmd, "install", "--no-save"]
    return [npm_cmd, "ci"]


def install_frontend_dependencies() -> tuple[str, bool]:
    cprint("[5/8] Checking Node.js dependencies...", YELLOW)
    frontend_dir = SCRIPT_DIR / "frontend"
    frontend_path = str(frontend_dir)
    if not os.path.isdir(frontend_path):
        print()
        cprint("============================================================", RED)
        cprint("ERROR: frontend directory not found!", RED)
        cprint("============================================================", RED)
        print()
        cprint("Make sure you're running this from the project root directory.", YELLOW)
        exit_with_pause(1)

    npm_cmd = get_npm_command()
    if not npm_cmd:
        print()
        cprint("============================================================", RED)
        cprint("ERROR: npm is not available in PATH", RED)
        cprint("============================================================", RED)
        print()
        cprint("Reinstall Node.js from https://nodejs.org/ and ensure npm is included in PATH.", YELLOW)
        exit_with_pause(1)

    package_lock_path = frontend_dir / "package-lock.json"
    node_modules_path = frontend_dir / "node_modules"
    install_args = frontend_install_command(npm_cmd, frontend_dir, package_lock_path)
    if package_lock_path.exists():
        if node_modules_path.exists() and frontend_lockfile_install_current(frontend_dir, package_lock_path):
            cprint("Frontend dependencies match package-lock.json; skipping reinstall.", GREEN)
            vulnerability_warning = run_frontend_npm_audit(npm_cmd, frontend_path)
            cprint("Node.js dependencies up to date", GREEN)
            print()
            return npm_cmd, vulnerability_warning
        if install_args[1] == "ci":
            cprint("Installing frontend dependencies from package-lock.json with `npm ci`...", YELLOW)
        else:
            cprint(
                "Reconciling existing frontend dependencies without modifying package files...",
                YELLOW,
            )
    else:
        cprint(
            "WARNING: frontend/package-lock.json is missing; falling back to `npm install` for this launch.",
            YELLOW,
        )

    npm_result = subprocess.run(
        install_args,
        cwd=frontend_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    npm_output = npm_result.stdout or ""
    print(npm_output, end="")

    if npm_result.returncode != 0:
        print()
        cprint("============================================================", RED)
        cprint("ERROR: Failed to install Node.js dependencies", RED)
        cprint("============================================================", RED)
        print()
        if package_lock_path.exists() and node_modules_path.exists() and npm_output_is_windows_file_lock_error(npm_output):
            cprint("A frontend native module appears to be locked by another process.", YELLOW)
            cprint("Close running MOTO/Vite/Node processes and launch again.", YELLOW)
        cprint("Please check:", YELLOW)
        cprint("- Internet connection is working", YELLOW)
        cprint("- package.json exists in frontend directory", YELLOW)
        exit_with_pause(1)
    elif package_lock_path.exists():
        write_frontend_lockfile_install_marker(frontend_dir, package_lock_path)

    vulnerability_warning = run_frontend_npm_audit(npm_cmd, frontend_path)

    cprint("Node.js dependencies up to date", GREEN)
    print()
    return npm_cmd, vulnerability_warning


def check_lm_studio() -> None:
    cprint("[6/8] Checking LM Studio...", YELLOW)
    print()
    lm_available = False
    try:
        urlopen("http://127.0.0.1:1234/v1/models", timeout=3)
        lm_available = True
    except (URLError, OSError):
        lm_available = False

    if lm_available:
        cprint("LM Studio is running and responding!", GREEN)
    else:
        cprint("================================================================", CYAN)
        cprint("NOTE: LM Studio is not detected on http://127.0.0.1:1234", CYAN)
        cprint("================================================================", CYAN)
        print()
        cprint("This is OK! You have other options for AI models:", YELLOW)
        print()
        cprint("  Option 1: LM Studio (Local)", YELLOW)
        cprint("    - Download from: https://lmstudio.ai/", WHITE)
        cprint("    - Load a model and start the Local Server", WHITE)
        print()
        cprint("  Option 2: OpenRouter (Cloud API)", YELLOW)
        cprint("    - Get an API key from: https://openrouter.ai/", WHITE)
        cprint("    - Configure in Settings tab after launch", WHITE)
        print()
        cprint("  Option 3: vLLM (Local server)", YELLOW)
        cprint("    - Start vLLM on a port other than 8000 (see https://docs.vllm.ai/)", WHITE)
        cprint("    - Add the server address under Inference Connectivity after launch", WHITE)
        print()
        cprint("The system will still start with isolated instance settings.", GREEN)
    print()


def check_secure_keyring() -> None:
    cprint("[6b/8] Checking secure credential storage...", YELLOW)
    try:
        keyring = importlib.import_module("keyring")
        backend = keyring.get_keyring()
        backend_name = f"{backend.__class__.__module__}.{backend.__class__.__name__}"
        if backend.__class__.__module__.startswith("keyring.backends.fail"):
            cprint("WARNING: No OS keyring backend is available right now.", YELLOW)
            if is_linux():
                cprint("Saved OpenRouter and Wolfram keys will not persist until a Secret Service compatible keyring is available in your desktop session.", YELLOW)
                cprint("Ubuntu users typically resolve this by enabling a desktop keyring such as `gnome-keyring`.", YELLOW)
            else:
                cprint("Saved provider keys will not persist until the OS keyring becomes available.", YELLOW)
        else:
            cprint(f"Keyring backend: {backend_name}", GREEN)
    except Exception as exc:
        cprint(f"WARNING: Could not inspect OS keyring availability: {exc}", YELLOW)
    print()


def verify_instance_ports(runtime: InstanceRuntime) -> None:
    cprint("[7/8] Final launch checks...", YELLOW)
    if port_in_use(runtime.backend_port):
        raise RuntimeError(f"Backend port {runtime.backend_port} became occupied before launch.")
    if port_in_use(runtime.frontend_port):
        raise RuntimeError(f"Frontend port {runtime.frontend_port} became occupied before launch.")
    cprint("Instance resources are ready.", GREEN)
    print()


def is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            process = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
            if not process:
                # Access denied means the PID exists but cannot be queried;
                # invalid-parameter means there is no such process.
                return ctypes.windll.kernel32.GetLastError() == 5
            try:
                exit_code = wintypes.DWORD()
                if not ctypes.windll.kernel32.GetExitCodeProcess(
                    process,
                    ctypes.byref(exit_code),
                ):
                    return False
                return exit_code.value == 259  # STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(process)
        except (AttributeError, OSError, ValueError):
            return False
    try:
        os.kill(pid, 0)
    except (OSError, SystemError):
        return False
    return True


def is_moto_backend_process(pid: int) -> bool:
    """Verify a Windows PID is the MOTO uvicorn backend before terminating it."""
    if sys.platform != "win32" or pid <= 0:
        return False
    try:
        command = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').CommandLine",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    normalized = " ".join(command.lower().split())
    return (
        "uvicorn" in normalized
        and "backend.api.main:app" in normalized
    )


def read_log_tail(log_path: str | None, *, max_lines: int = 30) -> str:
    if not log_path:
        return ""
    try:
        lines = Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    tail = "\n".join(lines[-max_lines:]).strip()
    return f"\n\nRecent backend log:\n{tail}" if tail else ""


def _windows_process_io_operations(handle) -> int | None:
    """Return the read plus write operations one Windows process has made."""
    import ctypes

    class IoCounters(ctypes.Structure):
        _fields_ = [
            ("read_operations", ctypes.c_ulonglong),
            ("write_operations", ctypes.c_ulonglong),
            ("other_operations", ctypes.c_ulonglong),
            ("read_bytes", ctypes.c_ulonglong),
            ("write_bytes", ctypes.c_ulonglong),
            ("other_bytes", ctypes.c_ulonglong),
        ]

    counters = IoCounters()
    if not windows_kernel32().GetProcessIoCounters(handle, ctypes.byref(counters)):
        return None
    return int(counters.read_operations) + int(counters.write_operations)


def _windows_process_usage(pid: int) -> tuple[int, int, int] | None:
    """Return (creation time, CPU time, I/O operations) for one Windows process."""
    try:
        with windows_process_handle(pid) as handle:
            if handle is None:
                return None
            times = windows_process_times(handle)
            io_operations = _windows_process_io_operations(handle)
    except (AttributeError, OSError, ValueError):
        return None
    if times is None:
        return None
    return times[0], times[1], io_operations or 0


def _windows_descendant_pids(pid: int) -> list[int]:
    """Return the PIDs whose recorded parent chain leads to `pid`."""
    table = windows_process_table() or {}
    children: dict[int, list[int]] = {}
    for child_pid, (parent_pid, _name) in table.items():
        if child_pid != parent_pid:
            children.setdefault(parent_pid, []).append(child_pid)
    found: list[int] = []
    pending = list(children.get(pid, []))
    while pending:
        child_pid = pending.pop()
        if child_pid in found or child_pid == pid:
            continue
        found.append(child_pid)
        pending.extend(children.get(child_pid, []))
    return found


def process_activity_sample(pid: int) -> tuple[float, int] | None:
    """Return (CPU seconds, file I/O operations) a process has used so far.

    On Windows this includes the process's children, because a virtual
    environment's python.exe only starts the real interpreter as a child.
    Returns None when the platform or process cannot be measured.
    """
    if pid <= 0:
        return None
    if sys.platform == "win32":
        root = _windows_process_usage(pid)
        if root is None:
            return None
        root_created, cpu_time, io_operations = root
        for child_pid in _windows_descendant_pids(pid):
            child = _windows_process_usage(child_pid)
            # A process whose parent PID merely matches an older process that
            # held this PID was created before it and is not a real child.
            if child is not None and child[0] >= root_created:
                cpu_time += child[1]
                io_operations += child[2]
        return cpu_time / 10_000_000, io_operations
    if sys.platform.startswith("linux"):
        try:
            stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        # Fields after the parenthesised command name start at field 3 (state);
        # fields 14 and 15 are user and system CPU time in clock ticks.
        fields = stat_text.rpartition(")")[2].split()
        try:
            ticks = int(fields[11]) + int(fields[12])
            ticks_per_second = os.sysconf("SC_CLK_TCK") or 100
        except (IndexError, ValueError, OSError):
            return None
        io_operations = 0
        with contextlib.suppress(OSError, ValueError):
            for line in Path(f"/proc/{pid}/io").read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition(":")
                if key.strip() in {"syscr", "syscw"}:
                    io_operations += int(value)
        return ticks / ticks_per_second, io_operations
    return None


# The backend counts as still starting while it keeps using at least this much
# CPU time per activity sample, or does any file I/O.
_BACKEND_STARTUP_MIN_CPU_SECONDS = 0.05


def wait_for_backend_health(
    backend_url: str,
    backend_service: LaunchedService,
    *,
    timeout_seconds: float = 45.0,
    max_wait_seconds: float = 300.0,
    poll_interval_seconds: float = 0.25,
    activity_interval_seconds: float = 1.0,
    progress_notice_seconds: float = 15.0,
) -> dict:
    """Wait for the launched backend's readiness endpoint or fail with diagnostics.

    A slow or busy computer (for example one syncing or virus-scanning freshly
    updated files) can need longer than `timeout_seconds` to load the backend.
    The wait therefore continues while the backend process keeps using CPU or
    reading and writing files, and fails once it has been idle for
    `timeout_seconds` or the whole wait reaches `max_wait_seconds`. When the
    process cannot be measured (including a Linux terminal launch, whose PID is
    the terminal program rather than the backend), the wait ends after
    `timeout_seconds`.
    """
    health_url = f"{backend_url.rstrip('/')}/api/health"
    started = time.monotonic()
    hard_deadline = started + max(timeout_seconds, max_wait_seconds)
    measured_pid = backend_service.pid if backend_service.mode != "terminal" else 0
    last_activity = started
    saw_activity = False
    last_sample = process_activity_sample(measured_pid)
    next_sample_at = started + activity_interval_seconds
    next_notice_at = started + timeout_seconds
    last_error = "no response"
    while True:
        now = time.monotonic()
        if now >= next_sample_at:
            sample = process_activity_sample(measured_pid)
            if sample is not None and last_sample is not None and (
                sample[0] - last_sample[0] >= _BACKEND_STARTUP_MIN_CPU_SECONDS
                or sample[1] > last_sample[1]
            ):
                last_activity = now
                saw_activity = True
            if sample is not None:
                last_sample = sample
            next_sample_at = now + activity_interval_seconds
        deadline = min(hard_deadline, last_activity + timeout_seconds)
        if now >= deadline:
            break
        if now >= next_notice_at:
            cprint(
                f"Backend is still starting after {now - started:.0f} seconds. It is still working, "
                f"so the launcher keeps waiting (up to {max_wait_seconds:g} seconds).",
                YELLOW,
            )
            next_notice_at = now + progress_notice_seconds
        if not is_pid_running(backend_service.pid):
            log_hint = f" Check backend log: {backend_service.log_path}" if backend_service.log_path else ""
            raise RuntimeError(
                f"{backend_service.title} exited before becoming healthy.{log_hint}"
                f"{read_log_tail(backend_service.log_path)}"
            )
        try:
            request = Request(health_url, headers={"Accept": "application/json"})
            with urlopen(request, timeout=min(2.0, max(0.1, deadline - time.monotonic()))) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if response.status == 200 and payload.get("status") == "healthy":
                return payload
            last_error = f"unexpected health response: {payload!r}"
        except (OSError, URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            last_error = str(exc)
        time.sleep(poll_interval_seconds)
    elapsed = time.monotonic() - started
    if not saw_activity:
        reason = f"within {timeout_seconds:g} seconds"
    elif last_activity + timeout_seconds <= hard_deadline:
        reason = (
            f"within {elapsed:.0f} seconds; it stopped making progress for "
            f"{timeout_seconds:g} seconds"
        )
    else:
        reason = f"within the {max(timeout_seconds, max_wait_seconds):g} second limit"
    log_hint = f" Backend log: {backend_service.log_path}" if backend_service.log_path else ""
    raise RuntimeError(
        f"{backend_service.title} did not become healthy {reason} "
        f"({last_error}).{log_hint}{read_log_tail(backend_service.log_path)}"
    )


def wait_for_frontend_ready(
    frontend_url: str,
    frontend_service: LaunchedService,
    *,
    timeout_seconds: float = 30.0,
    poll_interval_seconds: float = 0.25,
) -> None:
    """Wait for Vite to serve the UI, detecting an early launcher child exit."""
    deadline = time.monotonic() + timeout_seconds
    last_error = "no response"
    while time.monotonic() < deadline:
        if not is_pid_running(frontend_service.pid):
            log_hint = f" Check frontend log: {frontend_service.log_path}" if frontend_service.log_path else ""
            raise RuntimeError(f"{frontend_service.title} exited before becoming ready.{log_hint}")
        try:
            request = Request(frontend_url, headers={"Accept": "text/html"})
            with urlopen(request, timeout=min(2.0, max(0.1, deadline - time.monotonic()))) as response:
                if response.status == 200:
                    return
                last_error = f"HTTP {response.status}"
        except (OSError, URLError, TimeoutError) as exc:
            last_error = str(exc)
        time.sleep(poll_interval_seconds)
    log_hint = f" Frontend log: {frontend_service.log_path}" if frontend_service.log_path else ""
    raise RuntimeError(
        f"{frontend_service.title} did not become ready within {timeout_seconds:g} seconds "
        f"({last_error}).{log_hint}"
    )


def start_services(
    runtime: InstanceRuntime,
    env: dict[str, str],
    frontend_url: str,
    backend_url: str,
    npm_cmd: str,
) -> tuple[LaunchedService, LaunchedService]:
    cprint("[8/8] Starting services...", YELLOW)
    print()
    cprint("================================================================", CYAN)
    cprint(f"  Starting MOTO instance '{runtime.instance_id}'", CYAN)
    cprint("================================================================", CYAN)
    print()
    cprint(f"Backend API will run on: {backend_url}", GREEN)
    cprint(f"Frontend UI will run on: {frontend_url}", GREEN)
    print()
    if is_linux():
        terminal = resolve_linux_terminal()
        if terminal is not None:
            cprint(f"Launcher will open separate Linux service terminals via {terminal[0]}.", GREEN)
        else:
            cprint("No desktop terminal emulator was detected. Services will run in the background and write logs under the active log root.", YELLOW)
            if not has_desktop_session():
                cprint("No DISPLAY/WAYLAND desktop session is active, so you may need to open the frontend URL manually.", YELLOW)
        print()
    backend_args = [
        get_python_command(),
        "-m",
        "uvicorn",
        "backend.api.main:app",
        "--host",
        runtime.backend_host,
        "--port",
        str(runtime.backend_port),
        "--no-access-log",
    ]
    backend_service: LaunchedService | None = None
    frontend_service: LaunchedService | None = None
    try:
        backend_service = launch_service(
            title=f"MOTO Backend [{runtime.instance_id}]",
            service_slug="backend",
            args=backend_args,
            cwd=str(SCRIPT_DIR),
            env=env,
            log_root=runtime.log_root,
        )

        cprint("Waiting for backend health check...", YELLOW)
        wait_for_backend_health(backend_url, backend_service)
        cprint("Backend is healthy.", GREEN)

        if runtime.is_default and not runtime.explicit_override:
            write_runtime_lock(runtime.data_root, backend_service.pid, runtime.instance_id, runtime.backend_port)

        frontend_service = launch_service(
            title=f"MOTO Frontend [{runtime.instance_id}]",
            service_slug="frontend",
            args=[npm_cmd, "run", "dev"],
            cwd=str(SCRIPT_DIR / "frontend"),
            env=env,
            log_root=runtime.log_root,
        )

        cprint("Waiting for frontend readiness...", YELLOW)
        wait_for_frontend_ready(frontend_url, frontend_service)
        cprint("Frontend is ready.", GREEN)

        register_active_instance(
            instance_id=runtime.instance_id,
            backend_window_pid=backend_service.pid,
            frontend_window_pid=frontend_service.pid,
            backend_port=runtime.backend_port,
            frontend_port=runtime.frontend_port,
            data_root=runtime.data_root,
            log_root=runtime.log_root,
            storage_prefix=runtime.storage_prefix,
        )
    except BaseException:
        terminate_launched_service(frontend_service)
        terminate_launched_service(backend_service)
        if backend_service is not None and runtime.is_default and not runtime.explicit_override:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if (
                    not is_pid_running(backend_service.pid)
                    and not backend_lease_is_held(runtime.data_root)
                ):
                    remove_owned_runtime_lock(runtime.data_root, backend_service.pid)
                    break
                time.sleep(0.1)
        raise

    assert backend_service is not None
    assert frontend_service is not None

    # Persist the active instance runtime so subsequent relaunches can reuse
    # the same keyring namespace / data root / storage prefix. This includes
    # "default" launches — previously those were skipped, which caused the
    # keyring namespace to flip between None and a freshly minted timestamp
    # whenever the default ports happened to be busy between runs, and
    # therefore made saved OpenRouter / Wolfram Alpha keys look like they
    # "disappeared" on roughly every other launch.
    #
    # We intentionally SKIP this save for explicit overrides (MOTO_INSTANCE_ID
    # / MOTO_DATA_ROOT / MOTO_SECRET_NAMESPACE etc.). Those are one-off
    # overrides by design; persisting them would silently redirect the next
    # plain launch at the override's data root and keyring namespace, which
    # would look like the user's default instance had disappeared.
    if not runtime.explicit_override:
        try:
            save_last_instance_record(
                instance_id=runtime.instance_id,
                data_root=runtime.data_root,
                log_root=runtime.log_root,
                storage_prefix=runtime.storage_prefix,
            )
        except OSError as exc:
            cprint(f"Warning: could not persist last-instance record: {exc}", YELLOW)

    if os.environ.get("MOTO_LAUNCHER_NO_BROWSER", "").strip().lower() in {"1", "true", "yes", "on"}:
        cprint(f"Browser not opened (requested). The app is at {frontend_url}", GREEN)
    else:
        cprint("Opening browser...", GREEN)
        webbrowser.open(frontend_url)
    return backend_service, frontend_service


def ensure_cli_command() -> None:
    """Make the `moto` terminal command available (best effort, never fatal).

    Shims go in a MOTO-owned folder appended to the user PATH, so existing
    commands keep priority; `moto` is skipped when another program already uses
    that name, leaving the `moto-asi` alias. Opt out with MOTO_SKIP_CLI_INSTALL=1.
    """
    if os.environ.get("MOTO_SKIP_CLI_INSTALL", "").strip().lower() in {"1", "true", "yes", "on"}:
        return
    try:
        from moto_cli import install_cli

        result = install_cli()
    except Exception as exc:  # The app works without the terminal command.
        cprint(f"Note: could not set up the `moto` terminal command ({type(exc).__name__}).", YELLOW)
        return
    for command, reason in result.get("skipped", {}).items():
        cprint(f"Terminal command '{command}' was not installed: {reason}. Use 'moto-asi' instead.", YELLOW)
    if result.get("path_updated"):
        cprint("Terminal commands installed: open a new terminal and type `moto --help`.", GREEN)
    elif result.get("installed") and not result.get("on_path"):
        cprint(f"Terminal commands are in {result['bin_dir']}; add that folder to PATH to use `moto`.", YELLOW)


def print_success_footer(
    runtime: InstanceRuntime,
    frontend_url: str,
    vulnerability_warning: bool,
    backend_service: LaunchedService,
    frontend_service: LaunchedService,
) -> None:
    print()
    cprint("================================================================", CYAN)
    cprint("  INSTANCE STARTED", CYAN)
    cprint("================================================================", CYAN)
    print()
    if backend_service.mode == "window" and frontend_service.mode == "window":
        cprint("Two service windows have opened:", GREEN)
    elif backend_service.mode == "terminal" and frontend_service.mode == "terminal":
        cprint("Two service terminals have opened:", GREEN)
    else:
        cprint("MOTO started the following launcher-managed services:", GREEN)
    cprint(f"  - MOTO Backend [{runtime.instance_id}] on port {runtime.backend_port}", GREEN)
    cprint(f"  - MOTO Frontend [{runtime.instance_id}] on port {runtime.frontend_port}", GREEN)
    if backend_service.log_path:
        cprint(f"    Backend log: {backend_service.log_path}", WHITE)
    if frontend_service.log_path:
        cprint(f"    Frontend log: {frontend_service.log_path}", WHITE)
    print()
    cprint("Browser opened automatically to:", GREEN)
    cprint(f"  {frontend_url}", CYAN)
    print()
    if vulnerability_warning:
        cprint(
            "npm audit reported high/critical frontend advisories. "
            "The launcher did not mutate dependencies; the auto-updater will apply the tested fix "
            "with the next MOTO update after maintainers update the lockfile.",
            YELLOW,
        )
        cprint("For details, run `npm audit --audit-level=high` in `frontend/`.", YELLOW)
        print()
    if backend_service.mode == "background" or frontend_service.mode == "background":
        cprint(f"To stop this instance: stop the launcher-managed backend/frontend processes for {runtime.instance_id}.", YELLOW)
    else:
        cprint(f"To stop this instance: close both service terminals/windows for {runtime.instance_id}.", YELLOW)
    print()
    cprint("This launcher window will close automatically.", GREEN)
    print()


RESTART_HELPER_FLAG = "--moto-restart-backend"
RESTART_REQUEST_SCHEMA = "moto-save-restart-request-v1"
RESTART_PENDING_FILE_NAME = "pending.json"
RESTART_RESULT_FILE_NAME = "last_restart.json"
RESTART_RELEASE_WAIT_SECONDS = 60.0


class RestartRequestError(ValueError):
    """The Save & Restart request file is missing, unreadable, or malformed."""


@dataclass(frozen=True)
class RestartRequest:
    restart_id: str
    backend_pid: int
    python_executable: str
    instance_id: str
    backend_host: str
    backend_port: int
    data_root: str
    log_root: str
    write_runtime_lock: bool
    deadline_seconds: float


def terminate_single_process(pid: int) -> None:
    """Force-stop one process only, never its children.

    The Save & Restart helper is a child of the backend it replaces, so ending
    that backend's whole process tree would end the helper too.
    """
    if pid <= 0 or not is_pid_running(pid):
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        else:
            os.kill(pid, 9)
    except (OSError, subprocess.SubprocessError):
        pass


@dataclass
class RestartHelperHooks:
    """What the Save & Restart helper does to the outside world; tests replace these."""

    pid_running: Callable[[int], bool] = is_pid_running
    terminate_old_backend: Callable[[int], None] = terminate_single_process
    terminate: Callable[[int], None] = terminate_process_tree
    lease_held: Callable[[str], bool] = backend_lease_is_held
    port_busy: Callable[[int], bool] = port_in_use
    launch: Callable[..., LaunchedService] = launch_service
    wait_healthy: Callable[[str, LaunchedService], object] = wait_for_backend_health
    write_lock: Callable[[str, int, str, int], None] = write_runtime_lock
    replace_record: Callable[[str, int, int], bool] = replace_active_instance_backend
    environ: Callable[[], dict[str, str]] = field(default=lambda: os.environ.copy())
    sleep: Callable[[float], None] = time.sleep
    monotonic: Callable[[], float] = time.monotonic


def _restart_log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def load_restart_request(request_path: Path) -> RestartRequest:
    """Read and validate the request the backend wrote for this helper."""
    try:
        payload = json.loads(request_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RestartRequestError(f"Could not read the restart request: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != RESTART_REQUEST_SCHEMA:
        raise RestartRequestError("The restart request has an unknown format.")

    def text(name: str) -> str:
        value = payload.get(name)
        if not isinstance(value, str) or not value.strip():
            raise RestartRequestError(f"The restart request has no valid '{name}'.")
        return value.strip()

    def positive_int(name: str, upper: int | None = None) -> int:
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise RestartRequestError(f"The restart request has no valid '{name}'.")
        if upper is not None and value > upper:
            raise RestartRequestError(f"The restart request has no valid '{name}'.")
        return value

    write_lock = payload.get("write_runtime_lock")
    if not isinstance(write_lock, bool):
        raise RestartRequestError("The restart request has no valid 'write_runtime_lock'.")
    deadline = payload.get("deadline_seconds")
    if isinstance(deadline, bool) or not isinstance(deadline, (int, float)) or deadline <= 0:
        raise RestartRequestError("The restart request has no valid 'deadline_seconds'.")
    python_executable = text("python_executable")
    if not Path(python_executable).is_file():
        raise RestartRequestError(f"The backend's Python was not found: {python_executable}")
    return RestartRequest(
        restart_id=text("restart_id"),
        backend_pid=positive_int("backend_pid"),
        python_executable=python_executable,
        instance_id=text("instance_id"),
        backend_host=text("backend_host"),
        backend_port=positive_int("backend_port", 65535),
        data_root=text("data_root"),
        log_root=text("log_root"),
        write_runtime_lock=write_lock,
        deadline_seconds=float(deadline),
    )


def _wait_until(condition: Callable[[], bool], seconds: float, hooks: RestartHelperHooks) -> bool:
    deadline = hooks.monotonic() + seconds
    while not condition():
        if hooks.monotonic() >= deadline:
            return False
        hooks.sleep(0.5)
    return True


def _write_restart_result(restart_dir: Path, result: dict) -> None:
    restart_dir.mkdir(parents=True, exist_ok=True)
    target = restart_dir / RESTART_RESULT_FILE_NAME
    temporary = restart_dir / f".{RESTART_RESULT_FILE_NAME}.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    os.replace(temporary, target)


def _restart_backend(request: RestartRequest, hooks: RestartHelperHooks) -> int:
    old_pid = request.backend_pid
    _restart_log(f"Waiting for the old backend (PID {old_pid}) to save and close...")
    if not _wait_until(lambda: not hooks.pid_running(old_pid), request.deadline_seconds, hooks):
        _restart_log(f"The old backend did not close in time; ending PID {old_pid}.")
        hooks.terminate_old_backend(old_pid)
        if not _wait_until(lambda: not hooks.pid_running(old_pid), RESTART_RELEASE_WAIT_SECONDS, hooks):
            raise RuntimeError(f"The old backend (PID {old_pid}) could not be closed.")
    if not _wait_until(lambda: not hooks.lease_held(request.data_root), RESTART_RELEASE_WAIT_SECONDS, hooks):
        raise RuntimeError("The data folder is still in use by another MOTO backend.")
    if not _wait_until(lambda: not hooks.port_busy(request.backend_port), RESTART_RELEASE_WAIT_SECONDS, hooks):
        raise RuntimeError(f"Port {request.backend_port} is still in use.")

    _restart_log("Starting the backend again...")
    service = hooks.launch(
        title=f"MOTO Backend [{request.instance_id}]",
        service_slug="backend",
        args=[
            request.python_executable,
            "-m",
            "uvicorn",
            "backend.api.main:app",
            "--host",
            request.backend_host,
            "--port",
            str(request.backend_port),
            "--no-access-log",
        ],
        cwd=str(SCRIPT_DIR),
        env=hooks.environ(),
        log_root=request.log_root,
    )
    try:
        hooks.wait_healthy(f"http://localhost:{request.backend_port}", service)
    except BaseException:
        hooks.terminate(service.pid)
        raise
    _restart_log(f"Backend is healthy (PID {service.pid}).")
    if request.write_runtime_lock:
        hooks.write_lock(request.data_root, service.pid, request.instance_id, request.backend_port)
    if not hooks.replace_record(request.instance_id, old_pid, service.pid):
        _restart_log("Warning: no launcher record matched the old backend; it was not updated.")
    return service.pid


def run_restart_helper(request_path: Path, hooks: RestartHelperHooks | None = None) -> int:
    """Restart only the backend for Save & Restart; 0 on success, 1 on failure."""
    hooks = hooks or RestartHelperHooks()
    restart_dir = request_path.parent
    restart_id: str | None = None
    new_pid: int | None = None
    error: str | None = None
    try:
        request = load_restart_request(request_path)
        restart_id = request.restart_id
        _restart_log(f"Save & Restart {restart_id} for instance '{request.instance_id}'.")
        new_pid = _restart_backend(request, hooks)
    except Exception as exc:  # reported in the result file and the helper log
        error = str(exc) or type(exc).__name__
        _restart_log(f"Save & Restart failed: {error}")
    finally:
        try:
            _write_restart_result(restart_dir, {
                "ok": error is None,
                "restart_id": restart_id,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "error": error,
                "new_backend_pid": new_pid,
            })
        except OSError as exc:
            _restart_log(f"Could not write the restart result: {exc}")
        with contextlib.suppress(OSError):
            (restart_dir / RESTART_PENDING_FILE_NAME).unlink(missing_ok=True)
    return 0 if error is None else 1


def main() -> int:
    if sys.argv[1:2] == [RESTART_HELPER_FLAG]:
        if len(sys.argv) != 3:
            print(f"Usage: moto_launcher.py {RESTART_HELPER_FLAG} <request.json>", flush=True)
            return 1
        return run_restart_helper(Path(sys.argv[2]))
    launcher_args, cleanup_targets = consume_internal_launcher_args(sys.argv[1:])
    _enable_ansi_on_windows()

    try:
        cleanup_relaunch_artifacts(cleanup_targets)
        clear_console()
        print_banner()

        ensure_windows_launcher_truststore()
        if not handle_available_updates(launcher_args):
            return 0

        check_python_installation()
        check_node_installation()
        runtime, frontend_url, backend_url, env = prepare_runtime_and_environment()
        install_python_dependencies()
        ensure_python_native_dependencies()
        install_playwright_browser()
        install_lean4(runtime, env)
        install_z3(runtime, env)
        npm_cmd, vulnerability_warning = install_frontend_dependencies()
        check_lm_studio()
        check_secure_keyring()
        verify_instance_ports(runtime)
        backend_service, frontend_service = start_services(runtime, env, frontend_url, backend_url, npm_cmd)
        ensure_cli_command()
        print_success_footer(runtime, frontend_url, vulnerability_warning, backend_service, frontend_service)
        return 0
    except Exception as exc:
        print()
        cprint("============================================================", RED)
        cprint(f"FATAL ERROR: {exc}", RED)
        cprint("============================================================", RED)
        print()
        import traceback

        cprint("Stack Trace:", YELLOW)
        traceback.print_exc()
        exit_with_pause(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
