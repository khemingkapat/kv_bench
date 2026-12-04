import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOK_SCRIPT = REPO_ROOT / ".agents" / "hooks" / "shell_guard.py"
HOOKS_JSON = REPO_ROOT / ".agents" / "hooks.json"


def run_hook(command: str, cwd: str) -> dict:
    payload = {
        "hookEventName": "PreToolUse",
        "cwd": cwd,
        "toolCall": {
            "id": "call_test",
            "name": "run_command",
            "args": {"CommandLine": command},
        },
    }
    proc = subprocess.run(
        [sys.executable, str(HOOK_SCRIPT)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


class TestShellGuardHook(unittest.TestCase):
    def setUp(self):
        self._tmp_with = tempfile.TemporaryDirectory()
        self.ws_with_ctl = Path(self._tmp_with.name)
        (self.ws_with_ctl / ".git").mkdir()
        ctl = self.ws_with_ctl / ".agents" / "scripts" / "slurm_ctl.sh"
        ctl.parent.mkdir(parents=True)
        ctl.write_text("#!/bin/bash\n", encoding="utf-8")

        self._tmp_without = tempfile.TemporaryDirectory()
        self.ws_without_ctl = Path(self._tmp_without.name)
        (self.ws_without_ctl / ".git").mkdir()

    def tearDown(self):
        self._tmp_with.cleanup()
        self._tmp_without.cleanup()

    def test_hooks_json_schema_is_valid(self):
        data = json.loads(HOOKS_JSON.read_text(encoding="utf-8"))
        self.assertIn("shell-guard", data)
        pre = data["shell-guard"]["PreToolUse"]
        self.assertEqual(pre[0]["matcher"], "run_command")
        self.assertIn("shell_guard.py", pre[0]["hooks"][0]["command"])

    def test_denies_raw_ssh_scp_sftp_and_ssh_copy_id(self):
        blocked = [
            "ssh portal.slurm.cpe.kmutt.ac.th",
            "/usr/bin/ssh kmutt-slurm-agent 'squeue --me'",
            "scp results.json user@ctl01:~/kv_bench/",
            "sftp user@ctl01",
            "ssh-copy-id user@ctl01",
            "env FOO=1 ssh ctl01",
            "sudo ssh ctl01",
            "echo ok && ssh ctl01",
            "bash -c 'ssh ctl01'",
            "sh -lc \"scp foo bar:baz\"",
            "echo $(ssh ctl01 hostname)",
            "echo `sftp ctl01`",
        ]
        for cmd in blocked:
            with self.subTest(cmd=cmd):
                res = run_hook(cmd, str(self.ws_with_ctl))
                self.assertEqual(res["decision"], "deny", msg=f"Should deny: {cmd}")
                self.assertIn("[shell-guard]", res.get("reason", ""))

    def test_denies_ssh_dir_and_key_access(self):
        blocked = [
            "ls -la ~/.ssh",
            "cat ~/.ssh/id_ed25519",
            "cat ~/.ssh/id_ed25519.pub",
            "cp /home/user/.ssh/config /tmp/x",
            "grep Host $HOME/.ssh/config",
            "chmod 600 ~/.ssh/authorized_keys",
            "head -n 1 id_rsa",
        ]
        for cmd in blocked:
            with self.subTest(cmd=cmd):
                res = run_hook(cmd, str(self.ws_with_ctl))
                self.assertEqual(res["decision"], "deny", msg=f"Should deny: {cmd}")

    def test_denies_rsync_delete_and_remote_rsync(self):
        blocked = [
            "rsync -av --delete src/ dst/",
            "rsync -av --delete-after src/ dst/",
            "rsync -avz src/ ctl01:~/kv_bench/",
            "rsync -avz -e 'ssh -i key' src/ dst/",
            "rsync --rsh=ssh src/ dst/",
        ]
        for cmd in blocked:
            with self.subTest(cmd=cmd):
                res = run_hook(cmd, str(self.ws_with_ctl))
                self.assertEqual(res["decision"], "deny", msg=f"Should deny: {cmd}")

    def test_allows_local_non_destructive_rsync(self):
        res = run_hook("rsync -av src/ /tmp/backup_src/", str(self.ws_with_ctl))
        self.assertEqual(res["decision"], "allow")

    def test_denies_direct_slurm_commands_when_wrapper_installed(self):
        blocked = [
            "sbatch benchmark.sbatch qwen3-4b",
            "squeue --me",
            "sacct -j 12345",
            "scancel 12345",
            "sinfo -p gpu4090",
            "srun --pty bash",
            "bash -c 'sbatch benchmark.sbatch'",
            "echo $(squeue --me)",
        ]
        for cmd in blocked:
            with self.subTest(cmd=cmd):
                res = run_hook(cmd, str(self.ws_with_ctl))
                self.assertEqual(res["decision"], "deny", msg=f"Should deny: {cmd}")

    def test_cluster_mode_without_wrapper_allows_single_slurm_but_blocks_blanket_scancel(self):
        # Teammates running directly on cluster without .agents/scripts/slurm_ctl.sh
        self.assertEqual(
            run_hook("sbatch benchmark.sbatch qwen3-4b", str(self.ws_without_ctl))["decision"],
            "allow",
        )
        self.assertEqual(
            run_hook("scancel 12345", str(self.ws_without_ctl))["decision"],
            "allow",
        )
        for blanket in ("scancel -u alice", "scancel --user=alice", "scancel --me", "scancel -u$USER"):
            with self.subTest(cmd=blanket):
                res = run_hook(blanket, str(self.ws_without_ctl))
                self.assertEqual(res["decision"], "deny")

    def test_allows_sanctioned_wrappers_and_normal_dev_commands(self):
        allowed = [
            "./.agents/scripts/slurm_ctl.sh sync",
            "./.agents/scripts/slurm_ctl.sh submit qwen3-4b wp3_fixed",
            "./.agents/scripts/slurm_ctl.sh status 30984",
            "./.agents/scripts/slurm_ctl.sh logs 30984 50",
            "./.agents/scripts/slurm_ctl.sh fetch 30984",
            "./.agents/scripts/slurm_ctl.sh cancel 30984",
            "~/.gemini/config/skills/poll-wait/scripts/poll-wait.sh --preset slurm 30984",
            "uv run main.py --technique baseline --model qwen3-4b --dry-run",
            "uv run python -m unittest discover tests",
            "uv run python -m unittest .agents/scripts/test_slurm_guardrails.py",
            "git commit -m 'feat(agent): add shell-guard blocking raw ssh, scp, sbatch, and ~/.ssh'",
            "gh pr create --title 'feat: shell-guard for ssh/sbatch' --body 'Blocks ~/.ssh and scancel --me'",
            "gh pr create \\\n  --title 'feat: shell-guard' \\\n  --body 'Blocks ~/.ssh/* and raw ssh/sbatch' \\\n  --base main",
            "hc send t14 'Summary: blocked ssh/sbatch/scancel --me via shell-guard'",
        ]
        for cmd in allowed:
            with self.subTest(cmd=cmd):
                res = run_hook(cmd, str(self.ws_with_ctl))
                self.assertEqual(res["decision"], "allow", msg=f"Should allow: {cmd} (got {res})")

    def test_malformed_json_fails_closed(self):
        proc = subprocess.run(
            [sys.executable, str(HOOK_SCRIPT)],
            input="{not-valid-json",
            text=True,
            capture_output=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        self.assertEqual(res["decision"], "deny")


if __name__ == "__main__":
    unittest.main()
