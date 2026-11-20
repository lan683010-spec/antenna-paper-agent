"""Read-only HFSS adapter (no solve / no parameter updates)."""

from antenna_agent.hfss.copy_guard import prepare_work_copy, verify_paths_distinct
from antenna_agent.hfss.readonly import ReadOnlyHfssAdapter, read_project_readonly
from antenna_agent.hfss.scripted import ScriptedHfssBackend

__all__ = [
    "prepare_work_copy",
    "verify_paths_distinct",
    "ReadOnlyHfssAdapter",
    "read_project_readonly",
    "ScriptedHfssBackend",
]
