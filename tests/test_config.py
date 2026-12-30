"""Tests for MiniAgent config directory resolution and TOML loading."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from miniagent.config import (
    ensure_config_dir,
    is_invoked_via_python,
    load_config,
    resolve_config_dir,
    resolve_config_path,
)


class ConfigResolutionTests(unittest.TestCase):
    def test_python_invocations_use_cwd_miniagent(self) -> None:
        cwd = Path("/tmp/workspace")
        home = Path("/home/tester")

        for argv0 in (
            "src/miniagent/cli.py",
            "/home/tester/code/miniagent/src/miniagent/__main__.py",
            "main.py",
            "-m",
            "-c",
            "",
        ):
            self.assertTrue(is_invoked_via_python(argv0), msg=f"argv0={argv0!r}")
            self.assertEqual(
                resolve_config_dir(argv0=argv0, cwd=cwd, home=home),
                cwd / ".miniagent",
            )

        self.assertEqual(
            resolve_config_dir(invoked_via_python=True, cwd=cwd, home=home),
            cwd / ".miniagent",
        )

    def test_miniagent_bin_uses_home_miniagent(self) -> None:
        cwd = Path("/tmp/workspace")
        home = Path("/home/tester")

        for argv0 in ("/home/tester/.local/bin/miniagent", "miniagent"):
            self.assertFalse(is_invoked_via_python(argv0), msg=f"argv0={argv0!r}")
            self.assertEqual(
                resolve_config_dir(argv0=argv0, cwd=cwd, home=home),
                home / ".miniagent",
            )

        self.assertEqual(
            resolve_config_dir(invoked_via_python=False, cwd=cwd, home=home),
            home / ".miniagent",
        )

    def test_explicit_config_dir_override_and_load_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_dir = Path(tmp) / "custom_cfg"
            custom_dir.mkdir()
            cfg_file = resolve_config_path(config_dir=custom_dir)
            self.assertEqual(cfg_file, custom_dir / "config.toml")

            cfg_file.write_text(
                'model = "deepseek-flash"\n'
                'model_reasoning_effort = "high"\n'
                'base_url = "https://api.deepseek.com/"\n'
                'api_key = "sk-test"\n',
                encoding="utf-8",
            )
            cfg = load_config(cfg_file)
            self.assertEqual(cfg.model, "deepseek-flash")
            self.assertEqual(cfg.model_reasoning_effort, "high")
            self.assertEqual(cfg.base_url, "https://api.deepseek.com/")
            self.assertEqual(cfg.api_key, "sk-test")

    def test_ensure_config_dir_initializes_missing_and_empty_dirs_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Non-existent directory gets initialized from bundled defaults.
            missing_dir = Path(tmp) / "fresh_cfg"
            self.assertTrue(ensure_config_dir(missing_dir))
            self.assertTrue((missing_dir / "config.toml").is_file())
            self.assertTrue((missing_dir / "skills").is_dir())
            self.assertFalse((missing_dir / "skills" / ".gitkeep").exists())
            cfg = load_config(missing_dir / "config.toml")
            self.assertEqual(cfg.api_key, "")

            # 2. Existing non-empty directory must NOT be overwritten.
            custom_content = 'model = "custom"\nbase_url = "https://example.com"\napi_key = "secret"\n'
            (missing_dir / "config.toml").write_text(custom_content, encoding="utf-8")
            self.assertFalse(ensure_config_dir(missing_dir))
            self.assertEqual(
                (missing_dir / "config.toml").read_text(encoding="utf-8"),
                custom_content,
            )

            # 3. Existing empty directory gets initialized from bundled defaults.
            empty_dir = Path(tmp) / "empty_cfg"
            empty_dir.mkdir()
            self.assertTrue(ensure_config_dir(empty_dir))
            self.assertTrue((empty_dir / "config.toml").is_file())
            self.assertTrue((empty_dir / "skills").is_dir())


if __name__ == "__main__":
    unittest.main()
