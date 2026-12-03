"""Identity-bound cleanup of a desktop process launched by this worker."""

from __future__ import annotations


def process_create_time(pid):
    import psutil

    try:
        return psutil.Process(pid).create_time()
    except AttributeError:
        return None
    except (OSError, psutil.Error):
        return None


def finish_owned_process(pid, create_time):
    import psutil

    result = {"pid": pid, "create_time": create_time, "process_exited": None,
              "terminated_after_timeout": False, "reconcile_required": False}
    if pid is None:
        return {**result, "reconcile_required": True, "error": "owned PID unknown"}
    try:
        if not psutil.pid_exists(pid):
            return {**result, "process_exited": True}
        for action, timeout in ((None, 45), ("terminate", 15), ("kill", 10)):
            proc = psutil.Process(pid)
            if create_time is None or proc.create_time() != create_time:
                return {**result, "reconcile_required": True, "error": "owned PID identity unavailable or changed"}
            if action:
                getattr(proc, action)()
                result["terminated_after_timeout"] = True
            try:
                proc.wait(timeout=timeout)
                return {**result, "process_exited": True}
            except psutil.TimeoutExpired:
                continue
        return {**result, "process_exited": False, "reconcile_required": True, "error": "owned PID still running"}
    except psutil.NoSuchProcess:
        return {**result, "process_exited": True}
    except (AttributeError, OSError, psutil.Error) as exc:
        return {**result, "reconcile_required": True, "error": str(exc)}
