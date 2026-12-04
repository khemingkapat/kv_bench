#!/usr/bin/env python3
"""Client-side Antigravity PreToolUse shell guard for kv_bench.

Enforces cluster & SSH hygiene deterministically before `run_command` executes:
  - Always denies raw `ssh`, `scp`, `sftp`, and `ssh-copy-id` invocations.
  - Always denies reading/modifying `~/.ssh/*` or SSH private key files.
  - Always denies `rsync --delete` and remote `rsync` (`host:path` / `--rsh`).
  - Always denies blanket Slurm cancellations (`scancel -u` / `--me` / `--user`).
  - When a local `.agents/scripts/slurm_ctl.sh` wrapper is installed in the
    workspace, also denies direct `sbatch`/`squeue`/`sacct`/`scancel`/`sinfo`/
    `srun`/`salloc` calls so all cluster traffic goes through `slurm_ctl.sh`.
  - Inspects chained commands (`&&`, `||`, `;`, `|`), `sh -c`/`bash -c`, and
    command substitutions (`$(...)` and backticks) to prevent trivial bypasses,
    while avoiding false positives on `git commit -m`, `gh pr`, or `hc send`.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from pathlib import Path

RAW_SSH_VERBS = frozenset({"ssh", "scp", "sftp", "ssh-copy-id"})
SLURM_CLI_VERBS = frozenset(
    {"sbatch", "squeue", "sacct", "scancel", "sinfo", "srun", "salloc"}
)
SHELL_VERBS = frozenset({"sh", "bash", "zsh", "dash"})
WRAPPER_VERBS = frozenset({"env", "command", "builtin", "exec", "nohup", "time", "sudo"})
CONTROL_OPS = frozenset({";", "&&", "||", "|", "|&", "&", "\n"})

SSH_PATH_RE = re.compile(
    r"(?:^|[=/'\"\s])(?:~|\$HOME|\$\{HOME\}|/home/[^/\s]+|/root)/\.ssh(?:/|$|['\"\s])"
    r"|(?:^|[/\s'\"=])(?:\.ssh/|id_ed25519|id_rsa|id_ecdsa|authorized_keys)",
    re.IGNORECASE,
)
ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")


def has_slurm_wrapper(cwd: str | None) -> bool:
    """Return True if `.agents/scripts/slurm_ctl.sh` exists in cwd or an ancestor."""
    if not cwd:
        return False
    cur = Path(cwd).resolve()
    for parent in (cur, *cur.parents):
        if (parent / ".agents" / "scripts" / "slurm_ctl.sh").is_file():
            return True
        if (parent / ".git").exists():
            break
    return False


def _extract_command_substitutions(cmd: str) -> list[str]:
    """Extract `$(...)` and backtick command substitutions outside single quotes."""
    subs: list[str] = []
    i = 0
    n = len(cmd)
    in_single = False
    in_double = False

    while i < n:
        ch = cmd[i]
        if ch == "\\" and not in_single and i + 1 < n:
            i += 2
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            i += 1
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            i += 1
            continue

        if not in_single:
            if ch == "$" and i + 1 < n and cmd[i + 1] == "(":
                depth = 1
                start = i + 2
                j = start
                sub_s = False
                sub_d = False
                while j < n and depth > 0:
                    c = cmd[j]
                    if c == "\\" and not sub_s and j + 1 < n:
                        j += 2
                        continue
                    if c == "'" and not sub_d:
                        sub_s = not sub_s
                    elif c == '"' and not sub_s:
                        sub_d = not sub_d
                    elif not sub_s and not sub_d:
                        if c == "(":
                            depth += 1
                        elif c == ")":
                            depth -= 1
                    j += 1
                if depth == 0:
                    subs.append(cmd[start : j - 1])
                    i = j
                    continue
            elif ch == "`":
                start = i + 1
                j = start
                while j < n:
                    if cmd[j] == "\\" and j + 1 < n:
                        j += 2
                        continue
                    if cmd[j] == "`":
                        break
                    j += 1
                if j < n:
                    subs.append(cmd[start:j])
                    i = j + 1
                    continue
        i += 1
    return subs


def _strip_line_continuations(cmd: str) -> str:
    """Join shell backslash-newline continuations outside single quotes."""
    out: list[str] = []
    i = 0
    n = len(cmd)
    in_single = False
    while i < n:
        ch = cmd[i]
        if ch == "'" and (i == 0 or cmd[i - 1] != "\\"):
            in_single = not in_single
            out.append(ch)
            i += 1
        elif not in_single and ch == "\\" and i + 1 < n and cmd[i + 1] == "\n":
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_segments(cmd: str) -> list[list[str]]:
    """Split a shell command line into token lists separated by control operators."""
    cmd = _strip_line_continuations(cmd)
    lexer = shlex.shlex(cmd, posix=True, punctuation_chars=";&|\n")
    lexer.whitespace_split = True
    tokens = list(lexer)

    segments: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in CONTROL_OPS or (
            tok and all(c in ";&|\n" for c in tok)
        ):
            if cur:
                segments.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        segments.append(cur)
    return segments


def _unwrap_command(tokens: list[str]) -> tuple[str, list[str]]:
    """Strip leading env assignments and wrapper commands (sudo/env/timeout/etc.)."""
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if ASSIGNMENT_RE.match(tok):
            i += 1
            continue
        base = os.path.basename(tok)
        if base in WRAPPER_VERBS:
            i += 1
            # Skip short flags on wrappers (e.g. `env -i`, `sudo -u root`)
            while i < n and tokens[i].startswith("-"):
                flag = tokens[i]
                i += 1
                if base == "sudo" and flag in ("-u", "-g") and i < n:
                    i += 1
            continue
        if base == "timeout":
            i += 1
            while i < n and tokens[i].startswith("-"):
                i += 1
            if i < n:  # duration argument
                i += 1
            continue
        if base == "nice":
            i += 1
            if i < n and tokens[i] == "-n" and i + 1 < n:
                i += 2
            elif i < n and tokens[i].startswith("-"):
                i += 1
            continue
        break
    if i >= n:
        return "", []
    return tokens[i], tokens[i + 1 :]


def _non_message_args(verb_base: str, args: list[str]) -> list[str]:
    """Return args excluding human prose fields (git commit -m, gh pr --body, hc send)."""
    if verb_base == "hc" and args and args[0] == "send":
        # `hc send [opts] <terminal> <text>` — prose text is harmless
        return []
    if verb_base in ("git", "gh"):
        filtered: list[str] = []
        skip_next = False
        msg_flags = {"-m", "--message", "--title", "--body", "-t", "-b"}
        for arg in args:
            if skip_next:
                skip_next = False
                continue
            if arg in msg_flags:
                skip_next = True
                continue
            if any(arg.startswith(f + "=") for f in msg_flags):
                continue
            filtered.append(arg)
        return filtered
    return args


def _check_rsync(args: list[str]) -> str | None:
    for arg in args:
        if arg == "--delete" or arg.startswith("--delete-"):
            return "[shell-guard] `rsync --delete` is prohibited."
        if arg in ("-e", "--rsh") or arg.startswith("--rsh=") or arg.startswith("-e"):
            return (
                "[shell-guard] Remote `rsync` (`-e`/`--rsh`) is prohibited. "
                "Use `./.agents/scripts/slurm_ctl.sh sync|fetch`."
            )
        if not arg.startswith("-") and ":" in arg:
            return (
                "[shell-guard] Remote `rsync` target is prohibited. "
                "Use `./.agents/scripts/slurm_ctl.sh sync|fetch`."
            )
    return None


def _check_scancel(args: list[str], wrapper_present: bool) -> str | None:
    for arg in args:
        if (
            arg in ("-u", "--user", "--me", "-A", "--account")
            or arg.startswith("-u")
            or arg.startswith("--user=")
            or arg.startswith("--account=")
        ):
            return (
                "[shell-guard] Blanket Slurm cancellation (`scancel -u`/`--me`) "
                "is prohibited. Cancel only a specific numeric job ID."
            )
    if wrapper_present:
        return (
            "[shell-guard] Direct `scancel` is prohibited when "
            "`.agents/scripts/slurm_ctl.sh` is installed. "
            "Use `./.agents/scripts/slurm_ctl.sh cancel <job_id>`."
        )
    return None


def evaluate_command(command: str, cwd: str | None = None, _depth: int = 0) -> tuple[str, str]:
    """Evaluate a shell command and return `(decision, reason)`."""
    if _depth > 5:
        return "deny", "[shell-guard] Excessive nested shell evaluation depth."
    if not command or not command.strip():
        return "allow", ""

    wrapper_present = has_slurm_wrapper(cwd)

    # 1. Inspect command substitutions $(...) and `...` first
    for sub in _extract_command_substitutions(command):
        dec, reason = evaluate_command(sub, cwd=cwd, _depth=_depth + 1)
        if dec == "deny":
            return dec, reason

    # 2. Split into command segments
    try:
        segments = _split_segments(command)
    except ValueError:
        # Unmatched quotes: fall back to conservative raw check
        if SSH_PATH_RE.search(command):
            return "deny", "[shell-guard] Accessing `~/.ssh` or SSH key files is prohibited."
        return "allow", ""

    for seg in segments:
        verb, args = _unwrap_command(seg)
        if not verb:
            continue
        verb_base = os.path.basename(verb)

        # 2a. Raw SSH/SCP/SFTP/ssh-copy-id
        if verb_base in RAW_SSH_VERBS:
            return (
                "deny",
                f"[shell-guard] Direct `{verb_base}` is prohibited. "
                "Use `./.agents/scripts/slurm_ctl.sh` for cluster operations.",
            )

        # 2b. rsync restrictions
        if verb_base == "rsync":
            reason = _check_rsync(args)
            if reason:
                return "deny", reason

        # 2c. Slurm CLI restrictions
        if verb_base == "scancel":
            reason = _check_scancel(args, wrapper_present)
            if reason:
                return "deny", reason
        elif verb_base in SLURM_CLI_VERBS and wrapper_present:
            return (
                "deny",
                f"[shell-guard] Direct `{verb_base}` is prohibited when "
                "`.agents/scripts/slurm_ctl.sh` is installed. "
                "Use `./.agents/scripts/slurm_ctl.sh` (sync|submit|status|logs|fetch|cancel).",
            )

        # 2d. Recursive check for `sh -c` / `bash -c`
        if verb_base in SHELL_VERBS:
            for idx, arg in enumerate(args):
                if (arg == "-c" or (arg.startswith("-") and not arg.startswith("--") and "c" in arg[1:])) and idx + 1 < len(args):
                    dec, reason = evaluate_command(args[idx + 1], cwd=cwd, _depth=_depth + 1)
                    if dec == "deny":
                        return dec, reason
                    break

        # 2e. Protect ~/.ssh and SSH private key paths across all commands (excluding prose flags)
        for arg in _non_message_args(verb_base, args):
            if SSH_PATH_RE.search(arg):
                return (
                    "deny",
                    "[shell-guard] Accessing or modifying `~/.ssh/*` or SSH key files is prohibited.",
                )

    return "allow", ""


def main() -> int:
    raw = sys.stdin.read()
    if not raw.strip():
        print(json.dumps({"decision": "allow"}))
        return 0

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(
            json.dumps(
                {
                    "decision": "deny",
                    "reason": f"[shell-guard] Malformed hook payload JSON: {exc}",
                }
            )
        )
        return 0

    tool_call = payload.get("toolCall") or {}
    args = tool_call.get("args") or {}
    command = args.get("CommandLine") or args.get("command") or ""
    cwd = payload.get("cwd")

    decision, reason = evaluate_command(str(command), cwd=cwd)
    out: dict[str, str] = {"decision": decision}
    if reason:
        out["reason"] = reason
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
