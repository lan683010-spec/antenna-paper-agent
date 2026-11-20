"""Operator approval and workspace-side-effect guards."""

from antenna_agent.security.approval import (
    APPROVAL_OPS,
    ApprovalDenied,
    ApprovalGrant,
    get_approval_mode,
    issue_approval,
    list_approvals,
    require_approval,
    revoke_approval,
    set_approval_grant,
)

__all__ = [
    "APPROVAL_OPS",
    "ApprovalDenied",
    "ApprovalGrant",
    "get_approval_mode",
    "issue_approval",
    "list_approvals",
    "require_approval",
    "revoke_approval",
    "set_approval_grant",
]