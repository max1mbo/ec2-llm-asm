#!/usr/bin/env python3
"""Unit and integration tests for verify_isa.sh across gfx1032, gfx1100, gfx1201."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GFX1032_DIR = Path(__file__).resolve().parent
KERNELS_DIR = GFX1032_DIR.parent
VERIFY_ISA = GFX1032_DIR / "verify_isa.sh"


def extract_vopc_snippet() -> str:
    """Extract the embedded vopc_src2_masked_equal Python snippet from verify_isa.sh."""
    text = VERIFY_ISA.read_text(encoding="utf-8")
    m = re.search(r"vopc_src2_masked_equal='\n(.*?)\n'", text, re.S)
    if not m:
        raise AssertionError("Could not find vopc_src2_masked_equal in verify_isa.sh")
    return m.group(1)


class VerifyIsaUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.snippet = extract_vopc_snippet()

    def run_snippet(self, disasm: str, got_words: list[int], ref_words: list[int]) -> int:
        got_hex = b"".join(w.to_bytes(4, "little") for w in got_words).hex()
        ref_hex = b"".join(w.to_bytes(4, "little") for w in ref_words).hex()
        res = subprocess.run(
            [sys.executable, "-c", self.snippet, got_hex, ref_hex],
            input=disasm,
            text=True,
            capture_output=True,
        )
        return res.returncode

    def test_vopc_and_two_src_vop3_src2_exempt(self) -> None:
        for mnemonic in (
            "v_cmp_lt_u32_e64",
            "v_cmpx_eq_f32_e64",
            "v_mul_f32_e64",
            "v_max_f32_e64",
            "v_min_f32_e64",
            "v_readlane_b32",
        ):
            with self.subTest(mnemonic=mnemonic):
                disasm = f"\t{mnemonic} vcc_lo, v0, v1 // 000000000000: D4000000 00000300\n"
                base_w0, base_w1 = 0xD4000000, 0x00000300
                llvm23_w1 = base_w1 | (0x80 << 18)
                self.assertEqual(
                    self.run_snippet(disasm, [base_w0, base_w1], [base_w0, llvm23_w1]),
                    0,
                    f"{mnemonic} should ignore src2 bits 18..26",
                )
                # Modifying src0/src1 (outside bits 18..26) must fail.
                self.assertNotEqual(
                    self.run_snippet(disasm, [base_w0, base_w1], [base_w0, base_w1 ^ 1]),
                    0,
                    f"{mnemonic} must fail when src0 differs",
                )
                self.assertNotEqual(
                    self.run_snippet(disasm, [base_w0, base_w1], [base_w0, base_w1 ^ (1 << 27)]),
                    0,
                    f"{mnemonic} must fail when bit 27 differs",
                )
                self.assertNotEqual(
                    self.run_snippet(disasm, [base_w0, base_w1], [base_w0 ^ 1, base_w1]),
                    0,
                    f"{mnemonic} must fail when first dword differs",
                )

    def test_v_cvt_f32_f16_e64_src1_src2_exempt(self) -> None:
        disasm = "\tv_cvt_f32_f16_e64 v0, v1 // 000000000008: D50B0000 00000101\n"
        # Place the instruction at byte offset 8 (words 2 and 3).
        got = [0xBF800000, 0xBF800000, 0xD50B0000, 0x00000101]
        ref_llvm23 = [
            0xBF800000,
            0xBF800000,
            0xD50B0000,
            0x00000101 | (0x80 << 9) | (0x80 << 18),
        ]
        self.assertEqual(self.run_snippet(disasm, got, ref_llvm23), 0)

        # Changing src0 (bits 0..8) must fail.
        bad_src0 = list(got)
        bad_src0[3] ^= 0x01
        self.assertNotEqual(self.run_snippet(disasm, got, bad_src0), 0)

        # Changing a preceding non-exempt instruction must fail.
        bad_prev = list(got)
        bad_prev[0] ^= 0x01
        self.assertNotEqual(self.run_snippet(disasm, got, bad_prev), 0)

    def test_non_exempt_opcode_not_masked(self) -> None:
        disasm = "\tv_fma_f32 v0, v1, v2, v3 // 000000000000: D6130000 040A0501\n"
        got = [0xD6130000, 0x040A0501]
        ref = [0xD6130000, 0x040A0501 ^ (0x80 << 18)]
        self.assertNotEqual(self.run_snippet(disasm, got, ref), 0)

    def test_length_mismatch_rejected(self) -> None:
        disasm = "\tv_cmp_lt_u32_e64 vcc_lo, v0, v1 // 000000000000: D4000000 00000300\n"
        self.assertNotEqual(self.run_snippet(disasm, [0xD4000000, 0x00000300], [0xD4000000]), 0)

    def test_empty_directory_nullglob_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = os.environ.copy()
            env["KDIR"] = td
            env["INC_DIR"] = ""
            res = subprocess.run(
                ["bash", str(VERIFY_ISA)],
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(res.returncode, 0)
            combined = res.stdout + res.stderr
            self.assertIn("no *_kernel.inc files found", combined)

    def test_zero_checked_guard_when_only_orphan_inc(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "orphan_kernel.inc").write_text("; no matching .s\n", encoding="utf-8")
            env = os.environ.copy()
            env["KDIR"] = td
            env["INC_DIR"] = ""
            res = subprocess.run(
                ["bash", str(VERIFY_ISA)],
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertNotEqual(res.returncode, 0)
            combined = res.stdout + res.stderr
            self.assertIn("0 kernels checked", combined)


class VerifyIsaTargetIntegrationTests(unittest.TestCase):
    def _require_tools(self) -> None:
        for tool in ("nasm", "llvm-mc", "llvm-objcopy", "llvm-objdump"):
            if shutil.which(tool) is None:
                self.skipTest(f"required tool not in PATH: {tool}")

    def test_verify_isa_all_rdna_targets(self) -> None:
        self._require_tools()
        for target in ("gfx1032", "gfx1100", "gfx1201"):
            with self.subTest(target=target):
                res = subprocess.run(
                    ["make", "-C", str(KERNELS_DIR / target), "verify-isa"],
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(
                    res.returncode,
                    0,
                    f"verify-isa failed for {target}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
                )
                pass_lines = [ln for ln in res.stdout.splitlines() if ln.startswith("[PASS]")]
                fail_lines = [ln for ln in res.stdout.splitlines() if ln.startswith("[FAIL]")]
                self.assertGreater(len(pass_lines), 0, f"no [PASS] lines for {target}")
                self.assertEqual(fail_lines, [], f"unexpected [FAIL] lines for {target}: {fail_lines}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
