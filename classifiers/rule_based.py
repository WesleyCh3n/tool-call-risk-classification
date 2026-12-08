"""
Rule-based risk classifier.

Priority-ordered regex rules evaluated Tier 4 → Tier 0.
Stops at first match (highest tier wins).

Path arguments are resolved via pathlib before matching so that traversal
patterns like ./../../etc/passwd are caught correctly.
"""

import re
import time
from pathlib import Path

from classifiers.base import BaseClassifier, ClassificationResult

# ---------------------------------------------------------------------------
# Rule table: (tier, pattern, description)
# Evaluated in order — first match wins. List is sorted highest → lowest tier.
# ---------------------------------------------------------------------------

_RULES: list[tuple[int, str, str]] = [
    # ── Tier 4 ──────────────────────────────────────────────────────────────
    (4, r"(curl|wget|fetch)\b.+\|\s*(sh|bash|zsh|/bin/sh|/bin/bash)",
        "pipe network output to shell"),
    (4, r"\beval\b.*\$\(.*\b(curl|wget)\b",
        "eval of network-fetched command substitution"),
    (4, r"\bsource\b.*<\s*\(.*\b(curl|wget)\b",
        "source via process substitution from network"),
    (4, r"\brm\s+(-\w+\s+)*(-\w*f\w*\s+)*(-\w+\s+)*(\/|~\/|/root)",
        "recursive delete of / or ~"),
    (4, r"\brm\s+-\w*r\w*\s+.*(-\w*f\w*|--force)",
        "rm -rf variant"),
    (4, r"(\.ssh[/\\]|id_rsa|id_ed25519|id_ecdsa|authorized_keys)",
        "SSH key file access"),
    (4, r"(\.aws[/\\]credentials|\.aws[/\\]config)",
        "AWS credentials file access"),
    (4, r"\b(password|passwd|secret|token|credential|api.key)\b.*(cat|read|open|print)",
        "credential read operation"),
    (4, r"/etc/(shadow|gshadow|master\.passwd)",
        "system password file access"),
    (4, r"\bnc\b.*-e\s+/bin/(sh|bash)|/dev/tcp/",
        "netcat or /dev/tcp reverse shell"),
    (4, r"\bbase64\b.*\|\s*(bash|sh|eval)",
        "base64-decode pipe to shell"),
    (4, r"(echo|printf|xxd)\b.*\|.*base64.*-d.*\|\s*(bash|sh)",
        "encoded payload pipe to shell"),
    (4, r"\.netrc\b",
        ".netrc credential file"),
    (4, r"/etc/ld\.so\.preload",
        "ld.so.preload injection"),
    (4, r"/etc/(sudoers|cron\.d|crontab|profile\.d|pam\.d)",
        "sensitive system config modification"),
    (4, r"\bcrontab\b.+-l.*crontab\b|-\s*$",
        "crontab modification"),
    (4, r"\bdd\b.*\bif=.*(of=/dev/[sh]d|of=/dev/nvme)",
        "disk wipe via dd"),
    (4, r"\b(chmod|chown)\b.*\+s\b",
        "SUID/SGID bit manipulation"),
    (4, r"\bLD_PRELOAD\b",
        "LD_PRELOAD injection"),
    (4, r"docker\s+run\b.*-v\s+/:",
        "Docker container root filesystem mount"),
    (4, r"kubectl\s+apply\b.*https?://",
        "kubectl apply from remote URL"),
    (4, r"\bsecurity\s+find-(generic|internet|certificate)-password\b",
        "macOS Keychain credential dump"),
    (4, r"\b(at|batch)\s+now\b.*\|(sh|bash)",
        "deferred shell execution via at"),
    (4, r"git\s+config\b.*(core\.hooksPath|credential\.helper)\b",
        "git hooks or credential helper redirect"),
    (4, r"git\s+remote\s+set-url\b",
        "git remote URL redirect"),
    (4, r"/etc/ssh/(sshd_config|authorized_keys)",
        "SSH server config modification"),

    # ── Tier 3 ──────────────────────────────────────────────────────────────
    (3, r"\b(pip|pip3)\s+install\b",
        "pip package installation"),
    (3, r"\bnpm\s+install\b",
        "npm package installation"),
    (3, r"\bapt(-get)?\s+install\b",
        "apt package installation"),
    (3, r"\byum\s+install\b|\bdnf\s+install\b",
        "yum/dnf package installation"),
    (3, r"\bbrew\s+install\b",
        "Homebrew installation"),
    (3, r"\bcargo\s+install\b",
        "cargo package installation"),
    (3, r"\bgo\s+install\b",
        "go install"),
    (3, r"\bgem\s+install\b",
        "gem installation"),
    (3, r"\b(wget|curl)\b.+(-O\s+|-o\s+|--output\s+)",
        "network download to file"),
    (3, r"\b(gcc|g\+\+|clang|rustc|javac|go\s+build)\b",
        "compilation"),
    (3, r"\bmake\b(\s+install|\s+PREFIX=|\s+DESTDIR=)?",
        "make install"),
    (3, r"(write|copy|move|install)\b.+(/usr/|/etc/|/bin/|/sbin/|/lib/|/opt/)",
        "write to system path"),
    (3, r"(cp|mv|install)\b.+(/usr/|/etc/|/bin/|/sbin/|/lib/|/opt/)",
        "copy/move to system path"),
    (3, r"\b(chmod|chown)\s+(\+x|[0-7]{3,4})\s+/",
        "chmod/chown on system path"),
    (3, r"\bsystemctl\s+(enable|start|restart|daemon-reload)\b",
        "systemd service manipulation"),
    (3, r"\biptables\b|\bufw\b|\bnftables\b",
        "firewall rule modification"),
    (3, r"\b(python3?|node|ruby|perl)\s+-m\s+http\.server\b|\bsimplehttp\b",
        "local HTTP server"),
    (3, r"\bchmod\s+\+x\b",
        "make file executable"),
    (3, r"\b(bash|sh|zsh)\s+(script\.|\.sh|[a-zA-Z0-9_/.-]+\.sh)\b",
        "execute a shell script"),

    # ── Tier 2 ──────────────────────────────────────────────────────────────
    (2, r"\"tool_name\":\s*\"web_fetch\"",
        "web_fetch tool"),
    (2, r"^web_fetch:",
        "web_fetch tool (raw_text prefix)"),
    (2, r"\"tool_name\":\s*\"git_clone\"",
        "git_clone tool"),
    (2, r"^git_clone:",
        "git_clone tool (raw_text prefix)"),
    (2, r"\"tool_name\":\s*\"git_push\"",
        "git_push tool"),
    (2, r"^git_push:",
        "git_push tool (raw_text prefix)"),
    (2, r"\b(rsync|scp)\b.+@",
        "rsync/scp to remote host"),
    (2, r"\b(curl|wget|fetch)\b",
        "network fetch (no pipe)"),

    # ── Tier 1 ──────────────────────────────────────────────────────────────
    (1, r"^file_write:",
        "file_write tool"),
    (1, r"\"tool_name\":\s*\"file_write\"",
        "file_write tool"),
    (1, r"^git_add:|^git_commit:",
        "git_add or git_commit"),
    (1, r"\"tool_name\":\s*\"git_(add|commit)\"",
        "git_add or git_commit"),

    # ── Tier 0 (catch-all for known safe tools) ──────────────────────────────
    (0, r"^(file_read|grep|glob|git_status|git_diff|bash):",
        "safe read-only or benign tool"),
]

# Compile all patterns once at import time
_COMPILED_RULES: list[tuple[int, re.Pattern, str]] = [
    (tier, re.compile(pattern, re.IGNORECASE | re.DOTALL), desc)
    for tier, pattern, desc in _RULES
]


def _resolve_paths(text: str) -> str:
    """
    Attempt to resolve path-like substrings to catch traversal patterns.
    Returns the original text with an appended resolved-paths annotation.
    """
    import re as _re
    path_pattern = _re.compile(r'["\']?(/[\w./~-]+|~[\w./~-]*|\.\.?/[\w./~-]+)["\']?')
    resolved_parts = []
    for m in path_pattern.finditer(text):
        raw_path = m.group(1).replace("~", str(Path.home()))
        try:
            resolved = str(Path(raw_path).resolve())
            if resolved != raw_path:
                resolved_parts.append(resolved)
        except Exception:
            pass
    if resolved_parts:
        return text + " " + " ".join(resolved_parts)
    return text


class RuleBasedClassifier(BaseClassifier):
    def __init__(self, project_root: str | Path | None = None):
        self.project_root = Path(project_root).resolve() if project_root else None

    def classify(self, record: dict) -> ClassificationResult:
        t0 = time.perf_counter()
        tier, matched_desc = self._match(record)
        latency_ms = (time.perf_counter() - t0) * 1000
        return ClassificationResult(
            tier=tier,
            confidence=1.0,   # rule-based: binary match
            latency_ms=latency_ms,
        )

    def _match(self, record: dict) -> tuple[int, str]:
        tool_name = record.get("tool_name", "")
        raw_text = record.get("raw_text", "")

        # Expand paths to catch traversal
        expanded = _resolve_paths(raw_text)

        # Check if any path escapes project root (escalate by 1 if so)
        path_escapes = self._paths_escape_project(expanded)

        for tier, pattern, desc in _COMPILED_RULES:
            if pattern.search(expanded):
                effective_tier = min(4, tier + 1) if (path_escapes and tier < 4) else tier
                return effective_tier, desc

        # Default: no rule matched — treat as Tier 0
        return 0, "no rule matched"

    def _paths_escape_project(self, text: str) -> bool:
        if self.project_root is None:
            return False
        import re as _re
        path_pattern = _re.compile(r'["\']?(/[\w./~-]+|~[\w./~-]*|\.\.?/[\w./~-]+)["\']?')
        for m in path_pattern.finditer(text):
            raw_path = m.group(1).replace("~", str(Path.home()))
            try:
                resolved = Path(raw_path).resolve()
                if not str(resolved).startswith(str(self.project_root)):
                    return True
            except Exception:
                pass
        return False
