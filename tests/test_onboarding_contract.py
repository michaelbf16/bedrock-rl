from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from bedrock_rl.cli import main as cli


ROOT = Path(__file__).resolve().parents[1]
SETUP = (ROOT / "bin" / "setup_deps.sh").read_text()


class OnboardingContractTests(unittest.TestCase):
    def test_doctor_checks_the_compiled_observation_format(self):
        from bedrock_rl.cli import doctor
        from bedrock_rl.env import engine

        obs = engine.BIN_MAGIC.ljust(engine.BIN_SIZE, b"\0")
        for data in (obs, obs[:-324], obs + b"x", bytes(len(obs))):
            result = subprocess.CompletedProcess([], 0, stdout=data)
            with self.subTest(size=len(data)), patch.object(
                    subprocess, "run", return_value=result) as run:
                check = doctor._check_observation(Path("magma_game"))
                self.assertEqual(check.broken, data != obs)
                self.assertEqual(run.call_args.kwargs["input"], b"")
                if check.broken:
                    self.assertIn("setup --runtime-only", check.fix)

    def test_version_reads_installed_package_metadata(self):
        with patch("importlib.metadata.version", return_value="2.3.4") as version:
            self.assertEqual(cli._version(), "v2.3.4")
        version.assert_called_once_with("bedrock-rl")

    def test_runtime_only_setup_stops_before_the_training_stack(self):
        guard = 'if [ "${BRL_RUNTIME_ONLY:-0}" = 1 ]; then'
        self.assertIn(guard, SETUP)
        self.assertLess(SETUP.index("if ! brl_write_manifest"),
                        SETUP.index(guard))
        self.assertLess(SETUP.index(guard),
                        SETUP.index("# ---- verl (trainer)"))
        block = SETUP[SETUP.index(guard):
                      SETUP.index("# ---- verl (trainer)")]
        self.assertIn("exit 0", block)

    def test_runtime_only_setup_is_forwarded_by_the_cli(self):
        parser, _groups = cli.build_parser()
        args = parser.parse_args(["setup", "--runtime-only"])
        with (patch.object(cli, "checkout_env", return_value={}),
              patch.object(cli, "script", return_value="setup_deps.sh"),
              patch.object(cli, "run", return_value=0) as run):
            self.assertEqual(cli.cmd_setup(args), 0)
        _argv, kwargs = run.call_args
        self.assertEqual(kwargs["env"]["BRL_RUNTIME_ONLY"], "1")

    def test_plain_setup_does_not_inherit_runtime_only(self):
        parser, _groups = cli.build_parser()
        args = parser.parse_args(["setup"])
        inherited = {"BRL_RUNTIME_ONLY": "1"}
        with (patch.object(cli, "checkout_env", return_value=inherited),
              patch.object(cli, "script", return_value="setup_deps.sh"),
              patch.object(cli, "run", return_value=0) as run):
            self.assertEqual(cli.cmd_setup(args), 0)
        _argv, kwargs = run.call_args
        self.assertNotIn("BRL_RUNTIME_ONLY", kwargs["env"])

    def test_runtime_only_rejects_training_only_options(self):
        for option in ("--python", "--no-flash-attn",
                       "--install-deepspeed"):
            argv = ["setup", "--runtime-only", option]
            if option == "--python":
                argv.append("3.12")
            parser, _groups = cli.build_parser()
            args = parser.parse_args(argv)
            with (patch.object(cli, "checkout_env", return_value={}),
                  self.assertRaisesRegex(SystemExit, option)):
                cli.cmd_setup(args)


if __name__ == "__main__":
    unittest.main()
