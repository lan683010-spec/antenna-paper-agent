"""验证项目环境；--connect连接AEDT，--graphical/--headless选择前台/后台。"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "environment_manifest.json"


def save(report):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def aedt_processes(psutil):
    result = []
    for process in psutil.process_iter(["pid", "name"]):
        try:
            if (process.info["name"] or "").lower() == "ansysedt.exe":
                result.append(process.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return sorted(result)


def run(connect, non_graphical=None, pause=False):
    config = json.loads((ROOT / "config" / "hfss.json").read_text(encoding="utf-8"))
    if non_graphical is not None:
        config["non_graphical"] = non_graphical
    if not isinstance(config["non_graphical"], bool):
        print("配置中的non_graphical必须是JSON布尔值true或false", file=sys.stderr)
        return 2
    if pause and (not connect or config["non_graphical"]):
        print("--pause需要--connect，并使用前台模式（--graphical或配置non_graphical=false）", file=sys.stderr)
        return 2
    source = Path(config["source_project"])
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": {"executable": sys.executable, "version": platform.python_version(),
                   "is_virtual_environment": sys.prefix != sys.base_prefix},
        "packages": {},
        "dependency_check": "not_attempted",
        "pyaedt_import_status": "not_attempted",
        "aedt_connection": {
            "status": "not_attempted", "requested_version": config["aedt_version"],
            "non_graphical": config["non_graphical"],
            "display_mode": "background" if config["non_graphical"] else "foreground",
            "mode_source": "config" if non_graphical is None else "command_line",
        },
        "release": {"status": "not_attempted"},
        "source_project": {"path": str(source), "sha256_before": digest(source)},
        "hfss_solved": False,
        "ok": False,
    }
    desktop = None
    owned = False
    psutil = None
    baseline = []
    try:
        for name in ["pyaedt", "pyedb", "numpy", "matplotlib", "pytest", "python-dotenv"]:
            report["packages"][name] = metadata.version(name)
        completed = subprocess.run([sys.executable, "-m", "pip", "check"],
                                   capture_output=True, text=True, encoding="utf-8")
        report["dependency_check"] = "succeeded" if completed.returncode == 0 else "failed"
        report["dependency_check_output"] = (completed.stdout + completed.stderr).strip()
        if completed.returncode:
            raise RuntimeError("依赖一致性检查失败")
        import psutil
        from ansys.aedt.core import Desktop, settings
        report["pyaedt_import_status"] = "succeeded"
        if Path(sys.executable).resolve() != (ROOT / ".venv" / "Scripts" / "python.exe").resolve():
            raise RuntimeError("请使用项目/.venv/Scripts/python.exe执行检查")
        if connect:
            if not Path(config["expected_executable"]).is_file():
                raise FileNotFoundError(config["expected_executable"])
            settings.enable_file_logs = False
            settings.enable_desktop_logs = False
            settings.enable_error_handler = False
            baseline = aedt_processes(psutil)
            report["aedt_processes_before"] = baseline
            report["aedt_connection"]["status"] = "connecting"
            save(report)
            # 不使用with：先核实会话所有权，再决定关闭方式。
            desktop = Desktop(version=config["aedt_version"],
                              non_graphical=config["non_graphical"],
                              new_desktop=config["new_desktop"],
                              close_on_exit=False,
                              student_version=config["student_version"])
            pid = int(desktop.aedt_process_id)
            owned = bool(desktop.launched_by_pyaedt) and pid not in baseline
            actual = str(desktop.odesktop.GetVersion())
            executable = psutil.Process(pid).exe()
            report["aedt_connection"].update({
                "status": "connected", "actual_version": actual, "pid": pid,
                "executable": executable, "owned_by_this_check": owned,
                "non_graphical": config["non_graphical"],
                "actual_non_graphical": desktop.non_graphical,
            })
            if not owned:
                raise RuntimeError("没有确认独占的新会话，保留AEDT进程并停止检查")
            if not actual.startswith(config["aedt_version"]):
                raise RuntimeError("实际AEDT版本与配置不一致")
            if desktop.non_graphical != config["non_graphical"]:
                raise RuntimeError("实际窗口模式与请求不一致")
            if os.path.normcase(os.path.normpath(executable)) != os.path.normcase(os.path.normpath(config["expected_executable"])):
                raise RuntimeError("实际AEDT可执行路径与配置不一致")
            report["aedt_connection"]["open_projects"] = list(desktop.project_list)
            report["aedt_connection"]["status"] = "succeeded"
            if pause:
                save(report)
                input("前台测试会话已连接，可观察AEDT窗口。按回车释放并关闭本次测试会话：")
                report["aedt_connection"]["pause_completed"] = True
        report["ok"] = True
    except Exception as exc:
        report["ok"] = False
        report["error"] = {"type": type(exc).__name__, "message": str(exc),
                           "traceback": traceback.format_exc()}
        if report["aedt_connection"]["status"] == "connecting":
            report["aedt_connection"]["status"] = "failed_or_unknown"
    finally:
        if desktop is not None:
            try:
                released = desktop.release_desktop(close_projects=owned, close_on_exit=owned)
                report["release"] = {"status": "succeeded" if released else "failed",
                                     "closed_owned_session": owned}
                if not released:
                    report["ok"] = False
                if owned:
                    pid = report["aedt_connection"].get("pid")
                    if pid:
                        try:
                            psutil.Process(pid).wait(timeout=30)
                            report["release"]["process_exited"] = True
                        except psutil.NoSuchProcess:
                            report["release"]["process_exited"] = True
                        except psutil.TimeoutExpired:
                            report["release"]["process_exited"] = False
                            report["ok"] = False
            except Exception as exc:
                report["release"] = {"status": "failed", "error": str(exc)}
                report["ok"] = False
        if connect and psutil is not None:
            report["aedt_processes_after"] = aedt_processes(psutil)
        report["source_project"]["sha256_after"] = digest(source)
        report["source_project"]["unchanged"] = (
            report["source_project"]["sha256_before"] is not None
            and report["source_project"]["sha256_before"] == report["source_project"]["sha256_after"])
        if report["source_project"]["sha256_before"] is not None and not report["source_project"]["unchanged"]:
            report["ok"] = False
        save(report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


def create_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connect", action="store_true", help="同时验证真实AEDT连接并释放测试实例")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--graphical", dest="non_graphical", action="store_false", help="前台显示AEDT窗口")
    mode.add_argument("--headless", dest="non_graphical", action="store_true", help="后台运行，不显示AEDT窗口")
    parser.set_defaults(non_graphical=None)
    parser.add_argument("--pause", action="store_true", help="前台模式下等待回车，再释放测试会话")
    return parser


if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    if not args.connect and (args.non_graphical is not None or args.pause):
        parser.error("窗口模式和--pause需要与--connect一起使用")
    sys.exit(run(args.connect, args.non_graphical, args.pause))
