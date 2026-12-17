"""Tests voor de automatische CUDA-torch-detectie (zonder GPU of netwerk)."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from duplo import cuda_torch_setup as cuda
from duplo import gpu as gpu_module


class SelectIndexUrlTest(unittest.TestCase):
    def test_maps_driver_cuda_to_index(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("DUPLO_TORCH_INDEX_URL", None)
            expected = {
                (13, 0): "https://download.pytorch.org/whl/cu130",
                (12, 8): "https://download.pytorch.org/whl/cu128",
                (12, 6): "https://download.pytorch.org/whl/cu126",
                (12, 4): "https://download.pytorch.org/whl/cu124",
                (12, 1): "https://download.pytorch.org/whl/cu121",
            }
            for version, url in expected.items():
                self.assertEqual(cuda.select_index_url(version), url)
            # Oudere drivers vallen buiten de ondersteunde PyTorch-wheels.
            self.assertEqual(cuda.select_index_url((11, 8)), "")
            # Zonder meetbare driverversie blijft de geteste standaard gelden.
            self.assertEqual(
                cuda.select_index_url(None), cuda.DEFAULT_CUDA_INDEX)

    def test_environment_override(self):
        override = "https://example.test/whl/cu999/"
        with mock.patch.dict(
                os.environ, {"DUPLO_TORCH_INDEX_URL": override}):
            self.assertEqual(
                cuda.select_index_url((12, 6)),
                "https://example.test/whl/cu999")


class NvidiaSmiTest(unittest.TestCase):
    def test_no_nvidia_smi(self):
        with mock.patch.object(cuda.shutil, "which", return_value=None):
            self.assertFalse(cuda.nvidia_gpu_present())
            self.assertIsNone(cuda.driver_cuda_version())

    def test_gpu_present_from_list_output(self):
        completed = subprocess.CompletedProcess(
            [], 0, stdout="GPU 0: NVIDIA GeForce RTX 5080\n", stderr="")
        with mock.patch.object(
                cuda.shutil, "which", return_value="nvidia-smi"), \
                mock.patch.object(cuda, "_run", return_value=completed):
            self.assertTrue(cuda.nvidia_gpu_present())

    def test_parses_driver_cuda_version(self):
        output = (
            "| NVIDIA-SMI 580.65  Driver Version: 580.65  "
            "CUDA Version: 13.0 |")
        completed = subprocess.CompletedProcess(
            [], 0, stdout=output, stderr="")
        with mock.patch.object(
                cuda.shutil, "which", return_value="nvidia-smi"), \
                mock.patch.object(cuda, "_run", return_value=completed):
            self.assertEqual(cuda.driver_cuda_version(), (13, 0))

    def test_parses_newer_umd_header(self):
        output = (
            "| NVIDIA-SMI 621.01  KMD Version: 621.01  "
            "CUDA UMD Version: 13.5 |")
        completed = subprocess.CompletedProcess(
            [], 0, stdout=output, stderr="")
        with mock.patch.object(
                cuda.shutil, "which", return_value="nvidia-smi"), \
                mock.patch.object(cuda, "_run", return_value=completed):
            self.assertEqual(cuda.driver_cuda_version(), (13, 5))

    def test_unparseable_version_returns_none(self):
        completed = subprocess.CompletedProcess(
            [], 0, stdout="nvidia-smi zonder versie", stderr="")
        with mock.patch.object(
                cuda.shutil, "which", return_value="nvidia-smi"), \
                mock.patch.object(cuda, "_run", return_value=completed):
            self.assertIsNone(cuda.driver_cuda_version())


class ProbeTorchTest(unittest.TestCase):
    def test_parses_probe_output(self):
        completed = subprocess.CompletedProcess(
            [], 0, stdout="2.14.1+cu130\n13.0\n1\n", stderr="")
        with mock.patch.object(cuda, "_run", return_value=completed):
            self.assertEqual(
                cuda.probe_torch(), ("2.14.1+cu130", "13.0", True))

    def test_missing_torch(self):
        with mock.patch.object(cuda, "_run", return_value=None):
            self.assertIsNone(cuda.probe_torch())


class MainTest(unittest.TestCase):
    def test_skip_environment(self):
        with mock.patch.dict(
                os.environ, {"DUPLO_SKIP_CUDA_TORCH": "1"}, clear=False), \
                mock.patch.object(cuda, "nvidia_gpu_present") as present:
            self.assertEqual(cuda.main(), 0)
            present.assert_not_called()

    def test_installs_matching_index_when_needed(self):
        ready = ("2.14.1+cu128", "12.8", True)
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(
                    cuda, "nvidia_gpu_present", return_value=True), \
                mock.patch.object(
                    cuda, "probe_torch", side_effect=[None, ready]), \
                mock.patch.object(
                    cuda, "driver_cuda_version", return_value=(12, 8)), \
                mock.patch.object(
                    cuda, "install_cuda_torch", return_value=True) as install:
            os.environ.pop("DUPLO_TORCH_INDEX_URL", None)
            self.assertEqual(cuda.main(), 0)
            install.assert_called_once_with(
                "https://download.pytorch.org/whl/cu128", replace=False)

    def test_does_not_install_when_cuda_already_works(self):
        ready = ("2.14.1+cu130", "13.0", True)
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(
                    cuda, "nvidia_gpu_present", return_value=True), \
                mock.patch.object(
                    cuda, "probe_torch", return_value=ready), \
                mock.patch.object(cuda, "install_cuda_torch") as install:
            self.assertEqual(cuda.main(), 0)
            install.assert_not_called()

    def test_matching_build_but_not_available_warns_without_reinstall(self):
        info = ("2.14.1+cu130", "13.0", False)
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(
                    cuda, "nvidia_gpu_present", return_value=True), \
                mock.patch.object(cuda, "probe_torch", return_value=info), \
                mock.patch.object(
                    cuda, "driver_cuda_version", return_value=(13, 0)), \
                mock.patch.object(cuda, "install_cuda_torch") as install:
            self.assertEqual(cuda.main(), 0)
            install.assert_not_called()

    def test_reinstalls_when_torch_build_is_newer_than_driver(self):
        too_new = ("2.14.1+cu130", "13.0", False)
        matching = ("2.14.1+cu128", "12.8", True)
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(
                    cuda, "nvidia_gpu_present", return_value=True), \
                mock.patch.object(
                    cuda, "probe_torch", side_effect=[too_new, matching]), \
                mock.patch.object(
                    cuda, "driver_cuda_version", return_value=(12, 8)), \
                mock.patch.object(
                    cuda, "install_cuda_torch", return_value=True) as install:
            self.assertEqual(cuda.main(), 0)
            install.assert_called_once_with(
                "https://download.pytorch.org/whl/cu128", replace=True)

    def test_too_old_driver_skips_install(self):
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(
                    cuda, "nvidia_gpu_present", return_value=True), \
                mock.patch.object(cuda, "probe_torch", return_value=None), \
                mock.patch.object(
                    cuda, "driver_cuda_version", return_value=(11, 8)), \
                mock.patch.object(cuda, "install_cuda_torch") as install:
            self.assertEqual(cuda.main(), 0)
            install.assert_not_called()


class InstallCudaTorchTest(unittest.TestCase):
    def test_replace_uninstalls_torch_first(self):
        with mock.patch.object(
                cuda.subprocess, "call", side_effect=[0, 0]) as call:
            self.assertTrue(cuda.install_cuda_torch(
                "https://example.test/whl/cu130", replace=True))
        self.assertEqual(call.call_count, 2)
        uninstall = call.call_args_list[0].args[0]
        install = call.call_args_list[1].args[0]
        self.assertIn("uninstall", uninstall)
        self.assertIn("torch", uninstall)
        self.assertIn("torchvision", uninstall)
        self.assertIn("--index-url", install)
        self.assertEqual(install[-1], "https://example.test/whl/cu130")

    def test_failed_uninstall_aborts(self):
        with mock.patch.object(
                cuda.subprocess, "call", return_value=1) as call:
            self.assertFalse(cuda.install_cuda_torch(
                "https://example.test/whl/cu130", replace=True))
        self.assertEqual(call.call_count, 1)

    def test_fresh_install_has_no_uninstall_step(self):
        with mock.patch.object(
                cuda.subprocess, "call", return_value=0) as call:
            self.assertTrue(cuda.install_cuda_torch(
                "https://example.test/whl/cu130", replace=False))
        self.assertEqual(call.call_count, 1)
        command = call.call_args.args[0]
        self.assertNotIn("uninstall", command)


class EnsureCudaTorchTest(unittest.TestCase):
    def test_without_opt_in_mentions_install_command(self):
        with mock.patch.object(
                gpu_module, "cuda_available", return_value=False):
            with self.assertRaises(SystemExit) as caught:
                gpu_module.ensure_cuda_torch(auto_install=False)
        self.assertIn(
            "https://download.pytorch.org/whl/cu130", str(caught.exception))

    def test_auto_install_without_nvidia_gpu_fails_fast(self):
        with mock.patch.object(
                gpu_module, "cuda_available", return_value=False), \
                mock.patch.object(
                    gpu_module, "nvidia_gpu_present", return_value=False), \
                mock.patch.object(gpu_module.subprocess, "run") as run:
            with self.assertRaises(SystemExit):
                gpu_module.ensure_cuda_torch(auto_install=True)
            run.assert_not_called()

    def test_auto_install_uses_driver_compatible_index(self):
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(
                    gpu_module, "cuda_available", side_effect=[False, True]), \
                mock.patch.object(
                    gpu_module, "nvidia_gpu_present", return_value=True), \
                mock.patch.object(
                    gpu_module, "driver_cuda_version", return_value=(12, 8)), \
                mock.patch.object(
                    gpu_module, "install_cuda_torch",
                    return_value=True) as install:
            os.environ.pop("DUPLO_TORCH_INDEX_URL", None)
            gpu_module.ensure_cuda_torch(auto_install=True)
        install.assert_called_once_with(
            "https://download.pytorch.org/whl/cu128", replace=True)


class LauncherOrderTest(unittest.TestCase):
    def test_cuda_setup_runs_before_requirements_install(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts"
        for name in ("run_common.sh", "run_common.bat"):
            text = (scripts / name).read_text(encoding="utf-8")
            cuda_pos = text.index("cuda_torch_setup.py")
            pip_pos = text.index("-r requirements.txt")
            self.assertLess(
                cuda_pos, pip_pos,
                f"{name}: CUDA-setup moet voor de requirements-installatie")


if __name__ == "__main__":
    unittest.main()
