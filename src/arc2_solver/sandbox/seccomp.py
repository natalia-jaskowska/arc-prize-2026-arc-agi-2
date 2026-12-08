"""Optional Linux seccomp-bpf syscall restriction policy for untrusted LLM code execution.

Blocks network socket creation, ptrace, process memory inspection, signal spraying, and
io_uring inside worker subprocesses while capping RLIMIT_NPROC.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import errno
import resource

BLOCKED_SYSCALLS: tuple[str, ...] = (
    "socket",
    "socketpair",
    "ptrace",
    "process_vm_readv",
    "process_vm_writev",
    "kill",
    "tkill",
    "tgkill",
    "pidfd_getfd",
    "pidfd_send_signal",
    "io_uring_setup",
)


def install_seccomp_policy(max_nproc: int = 4096) -> bool:
    """Install seccomp syscall filter if libseccomp is available; returns True if enforced."""
    lib_path = ctypes.util.find_library("seccomp")
    if not lib_path:
        return False

    libc = ctypes.CDLL(None, use_errno=True)
    sec = ctypes.CDLL(lib_path, use_errno=True)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]

    scmp_act_allow = 0x7FFF0000
    scmp_act_errno = 0x00050000
    context = sec.seccomp_init(scmp_act_allow)
    if not context:
        raise RuntimeError("seccomp_init failed")
    try:
        for name in BLOCKED_SYSCALLS:
            number = sec.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0 or sec.seccomp_rule_add(context, scmp_act_errno | errno.EPERM, number, 0):
                raise RuntimeError(f"Unable to add seccomp rule for syscall: {name}")
        pr_set_no_new_privs = 38
        if libc.prctl(pr_set_no_new_privs, 1, 0, 0, 0) != 0 or sec.seccomp_load(context) != 0:
            raise RuntimeError("Unable to enforce PR_SET_NO_NEW_PRIVS / seccomp filter")
    finally:
        sec.seccomp_release(context)

    _, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    limit = max_nproc if hard == resource.RLIM_INFINITY else min(max_nproc, hard)
    resource.setrlimit(resource.RLIMIT_NPROC, (limit, limit))
    return True
