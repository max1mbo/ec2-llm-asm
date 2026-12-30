"""CPU tests. Set NVDISASM to a CUDA 12+ executable for independent decode.
For the Kepler forms, set NVDISASM_SM37 and PTXAS_SM37 to CUDA 11.4's nvdisasm
and ptxas, and for the Maxwell forms NVDISASM_SM50 and PTXAS_SM50."""
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile
import unittest

from codec import Control, assemble, instructions
from hazards import audit
from images import Image, read_image
from isa import FORMS, SPECIAL
import kepler
import maxwell
import maxwell_hazards
from sass import differential, verify


def findings(source, arch="SM86"):
    return {f.code for f in audit(list(instructions(assemble(source, arch=arch), arch=arch)))}


class CodecTests(unittest.TestCase):
    def test_independent_machine_words(self):
        # Low and high words from NVIDIA's printed hex, including controls.
        for op, lo, hi in [
            ("S2R R0, SR_TID.X | wr=0 stall=4", 0x7919, 0x000e280000002100),
            ("IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x160] | stall=1",
             0x00005800ff027624, 0x000fe200078e00ff),
            ("@P0 BRA 0x60 | stall=5", 0x0000005000000947, 0x000fea0003800000),
            ("BRA 0x0 | stall=0 yield=1", 0xfffffff000007947, 0x000fc0000383ffff),
            ("IDP.4A.S8.S8 R7, R0, R5, R4 | stall=1", 0x0000000500077226, 0x000fe20000000604),
            ("FMUL.RZ R29, R29, 0x3e22f983 | stall=6",
             0x3e22f9831d1d7820, 0x000fec000040c000),
            ("HMMA.16816.F16 R160, R56, R64, R160 | stall=4 wait=0x1",
             0x0000004038a0723c, 0x001fe800000008a0),
            ("IMMA.16816.S8.S8 R16, R0.ROW, R8.COL, RZ | stall=4",
             0x0000000800107237, 0x000fe800004054ff),
            ("HMMA.1684.F32.TF32 R64, R0, R4, R64 | stall=2 wait=0x8",
             0x000000040040723c, 0x008fe40000085040),
            ("IMMA.16816.S8.S8 R20, R2.ROW, R9.COL, RZ | stall=4",
             0x0000000902147237, 0x000fe800004054ff),
        ]:
            with self.subTest(op=op):
                binary = lo.to_bytes(8,"little") + hi.to_bytes(8,"little")
                self.assertEqual(assemble(op), binary)
                self.assertEqual(assemble(next(instructions(binary)).text()), binary)

    def test_labels_forward_and_backward(self):
        code = assemble("head: @!P2 BRA tail\nBRA head\ntail: EXIT")
        forward, back, _ = instructions(code)
        self.assertEqual((forward.guard, forward.branch_target(), back.branch_target()), (10,32,0))
        self.assertEqual(code, assemble("\n".join(i.text() for i in instructions(code))))

    def test_float_bit_patterns(self):
        for bits in ("0x80000000", "0x7fc00123", "0xff800000"):
            s = f"FMUL R2, R3, {bits}"
            code = assemble(s)
            self.assertIn(bits, next(instructions(code)).text())
        self.assertEqual(assemble("FMUL R2, R3, -0.0"), assemble("FMUL R2, R3, 0x80000000"))

    def test_memory_offsets_and_bundles(self):
        for source in ["LDG.E.128 R8, [R2.64-0x100]", "STS.64 [R0], R10",
                       "LDS R15, [0x4]", "IMMA.16832.S8.S8 R12, R8.ROW, R2.COL, RZ"]:
            code = assemble(source)
            self.assertEqual(assemble(next(instructions(code)).text()), code)
        self.assertIn("register-bundle", findings("LDG.E.128 R1, [R2.64] | wr=1"))

    def test_ada_fp8_architecture_gate(self):
        # ptxas 12.8 sm_89 m16n8k32 FP32 accumulator.
        word = 0x004fde000000ec0c << 64 | 0x000000080404727a
        raw = word.to_bytes(16, "little")
        op, = instructions(raw, arch="SM89")
        self.assertEqual(op.form.name, "QMMA.16832.F32.E5M2.E5M2")
        self.assertEqual(assemble(op.text(), arch="SM89"), raw)
        with self.assertRaises(ValueError):
            assemble(op.text(), arch="SM86")
        with self.assertRaises(ValueError):
            list(instructions(raw, arch="SM86"))

    def test_control_roundtrip(self):
        for value in [Control(), Control(15,1,0,5,63,15), Control(0,0,7,7,0,0)]:
            self.assertEqual(Control.decode(value.word()), value)
            self.assertEqual(Control.parse(str(value)), value)

    def test_reject_bad_inputs(self):
        for source in ["NOP | stall=16", "NOP | wait=64", "NOP | wr=-1", "NOP | nope=1",
                       "NOP | yield=0 yield=1", "X: NOP\nX: EXIT", "BRA nowhere",
                       "BRA 3", "IMAD.MOV.U32 R2, RZ, RZ, c[0x0][0x11]",
                       "MOV R256, R0", "LDG.E R2, [R2.64+0x800000]",
                       "FMUL R2, R7, 0x100000000", "@P2 NOP", "MAGIC R1"]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                assemble(source)
        for bad in [b"\0", bytes(16), bytes([255])*16]:
            with self.assertRaises(ValueError):
                list(instructions(bad))

    def test_cli_roundtrip(self):
        cli = Path(__file__).with_name("sass.py")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "demo.sass"
            out = Path(tmp) / "demo.bin"
            src.write_text("MOV R2, R3\nEXIT")
            subprocess.run([sys.executable, "-B", cli, "asm", src, "-o", out], check=True)
            dis = subprocess.check_output([sys.executable, "-B", cli, "dis", out], text=True)
            self.assertEqual(assemble(dis), out.read_bytes())

    def test_register_shift_and_shuffle(self):
        # nvdisasm -b SM86 -raw: both selectors are GPRs, not immediates.
        cases = [
            ("SHFL.IDX PT, R16, R24, R32, 0x1f | wr=2 stall=2",
             0x000ea400000e000000001f2018107589, ("SM70", "SM86", "SM89")),
            ("SHF.R.U32.HI R27, RZ, R6, R27 | stall=6",
             0x000fec000001161b00000006ff1b7219, ("SM86", "SM89")),
        ]
        for op, value, targets in cases:
            raw = value.to_bytes(16, "little")
            for arch in targets:
                with self.subTest(arch=arch, op=op):
                    self.assertEqual(assemble(op, arch=arch), raw)
                    text = next(instructions(raw, arch=arch)).text(arch)
                    self.assertEqual(assemble(text, arch=arch), raw)
        with self.assertRaises(ValueError):
            assemble(cases[1][0], arch="SM70")

    def test_volta_sm70_extended_forms(self):
        # Round-trip the extended SM70-only forms and verify SM86/SM89 gating.
        ops = [
            "BAR.SYNC.DEFER_BLOCKING 0x0 | stall=6",
            "LDG.E.128.CONSTANT.GPU R16, [R24+0x40] | wr=0 stall=4",
            "LDG.E.STRONG.GPU R16, [R24+0x40] | wr=0 stall=4",
            "LDG.E.128.STRONG.GPU R16, [R24+0x40] | wr=0 stall=4",
            "STG.E.STRONG.GPU [R24+0x40], R32 | stall=6",
            "STG.E.128.STRONG.SYS [R24+0x40], R32 | stall=6",
            "STG.E.EF.64.SYS [R24+0x40], R32 | stall=6",
            "STG.E.EF.128.SYS [R24+0x40], R32 | stall=6",
            "ATOMG.E.ADD.STRONG.GPU PT, R16, [R24], R32 | wr=1 stall=4",
            "MEMBAR.ALL.GPU | stall=6",
            *(f"HMMA.884.F32.F32.STEP{s} R16, R24.COL, R32.ROW, R40 | stall=1" for s in range(4)),
            *(f"HMMA.884.F16.F16.STEP{s} R16, R24.{a}, R32.{b}, R40 | stall=1"
              for s in range(2) for a, b in (("ROW", "COL"), ("ROW", "ROW"), ("COL", "ROW"))),
            "CS2R R16, SRZ | stall=1",
            "CS2R R16, SR_GLOBALTIMERLO | stall=1",
            "P2R R16, PR, R24, 0x35 | stall=1",
            "P2R.B1 R16, PR, R24, 0x35 | stall=1",
            "R2P PR, R24, 0x35 | stall=1",
            "R2P PR, R24.B1, 0x35 | stall=1",
            "IADD3 R16, P1, R24, R32, R40 | stall=1",
            "IADD3 R16, P1, R24, 0x35, R40 | stall=1",
            "IADD3 R16, R24, 0x35, -R40 | stall=1",
            "IADD3.X R16, R24, R32, R40, P2, !PT | stall=1",
            "IADD3.X R16, R24, 0x35, R40, P2, !PT | stall=1",
            "ISETP.LT.U32.AND P1, PT, R24, R32, P2 | stall=1",
            "PRMT R16, R24, R32, R40 | stall=1",
            "I2F.F64.U32 R16, R32 | wr=0 stall=1",
            "DMUL R16, R24, R32 | wr=0 stall=1",
            "FRND.F64 R16, R32 | wr=0 stall=1",
            "DADD R16, R24, -R40 | wr=0 stall=1",
            "DFMA R16, R24, R32, R40 | wr=0 stall=1",
            "F2F.F32.F64 R16, R32 | wr=0 stall=1",
        ]
        self.assertEqual(len(ops), 39)
        code = assemble("\n".join(ops), arch="SM70")
        text = "\n".join(i.text("SM70") for i in instructions(code, arch="SM70"))
        self.assertEqual(assemble(text, arch="SM70"), code)
        for op in ops:
            for other in ("SM86", "SM89"):
                with self.subTest(op=op, arch=other), self.assertRaises(ValueError):
                    assemble(op, arch=other)
        with self.assertRaises(ValueError):
            assemble("@P0 BAR.SYNC.DEFER_BLOCKING 0x0", arch="SM70")

    @unittest.skipUnless(os.environ.get("NVDISASM"), "set NVDISASM for CUDA differential")
    def test_nvidia_every_form(self):
        # Encode all forms with distinct legal operands. NVIDIA must decode each
        # and its operand text must independently reproduce every instruction bit.
        values = dict(D="R16", A="R24", B="R32", C="R40", P="P1", Q="P2", S="SR_TID.Z",
                      I="0x35", F="-3.5", H="0x2104", L="0xea", N="0x4", O="0x40",
                      K="0x160", J="0x8", T="start")
        for arch in ("SM70","SM86","SM89"):
            with self.subTest(arch=arch):
                ops = [f.name + " " + f.template.format(**values)
                       for forms in FORMS.values() for f in forms if arch in f.arches]
                code = assemble("start: " + "\n".join(ops), arch=arch)
                image = Image(Path("forms.bin"), code, [(0,"forms")], True)
                differential(image, arch, os.environ["NVDISASM"])

    def test_volta_sm70_architecture_gate(self):
        # ptxas 12.9 sm_70 Volta Tensor Core HMMA.884 + NVLink strong system ops.
        src = "\n".join([
            "HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64 | stall=1",
            "LDG.E.STRONG.SYS R9, [R4] | wr=0 stall=4",
            "STG.E.STRONG.SYS [R2], R8 | stall=6",
            "MEMBAR.ALL.SYS | stall=6",
            "ERRBAR | stall=6",
            "CCTL.IVALL | stall=6",
            "F2F.F16.F32 R28, R28 | wr=0 stall=1",
            "F2I.TRUNC.NTZ R19, R30 | wr=0 stall=1",
        ])
        code = assemble(src, arch="SM70")
        text = "\n".join(i.text("SM70") for i in instructions(code, arch="SM70"))
        self.assertEqual(assemble(text, arch="SM70"), code)
        with self.assertRaises(ValueError):
            assemble("HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64", arch="SM86")
        with self.assertRaises(ValueError):
            assemble("F2I.TRUNC.NTZ R19, R30", arch="SM86")
        with self.assertRaises(ValueError):
            assemble("IMMA.16832.S8.S8 R16, R8.ROW, R4.COL, RZ", arch="SM70")

    def test_arch_mismatch_error_message(self):
        # Mnemonics defined only on another architecture report a targeted arch error.
        with self.assertRaisesRegex(ValueError, r"LDSM\.16\.M88\.2 is not available on SM70"):
            assemble("LDSM.16.M88.2 R0, [R2]", arch="SM70")
        with self.assertRaisesRegex(ValueError, r"IMMA\.16832\.S8\.S8 is not available on SM70"):
            assemble("IMMA.16832.S8.S8 R16, R8.ROW, R4.COL, RZ", arch="SM70")
        with self.assertRaisesRegex(ValueError, r"HMMA\.884\.F32\.F32\.STEP0 is not available on SM86"):
            assemble("HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64", arch="SM86")
        # Completely unknown mnemonics and bad operand syntax keep the generic message.
        with self.assertRaisesRegex(ValueError, r"unknown instruction or operand form"):
            assemble("MAGIC R1", arch="SM70")
        with self.assertRaisesRegex(ValueError, r"unknown instruction or operand form"):
            assemble("IADD3 R0, R1", arch="SM70")

    def test_read_image_deduplicates_aliased_k_symbols(self):
        import shutil
        if not (shutil.which("nasm") and shutil.which("nm") and shutil.which("objcopy")):
            self.skipTest("requires nasm, nm, and objcopy")
        exit_word = assemble("EXIT", arch="SM70")
        lo = int.from_bytes(exit_word[:8], "little")
        hi = int.from_bytes(exit_word[8:], "little")
        asm = (
            "bits 64\n"
            "section .rodata\n"
            "align 16\n"
            "global sass_kernels_start, sass_kernels_end\n"
            "global k_alpha, k_alpha_alias, k_beta\n"
            "sass_kernels_start:\n"
            "k_alpha:\n"
            "k_alpha_alias:\n"
            f"    dq 0x{lo:016x}, 0x{hi:016x}\n"
            "k_beta:\n"
            f"    dq 0x{lo:016x}, 0x{hi:016x}\n"
            "sass_kernels_end:\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "alias.asm"
            obj = Path(tmp) / "alias.o"
            src.write_text(asm, encoding="utf-8")
            subprocess.run(["nasm", "-Werror", "-f", "elf64", "-o", str(obj), str(src)], check=True)
            img = read_image(obj)
            self.assertEqual([off for off, _ in img.entries], [0, 16])
            self.assertEqual(len(img.entries), 2)
            self.assertEqual(img.entries[1][1], "k_beta")


# Kernels in sm37_reference.ptx, compiled by CUDA 11.4.152 ptxas -arch=sm_37.
# Each 64-byte group is a control word followed by seven instructions.
# smoke: two groups; hello_sm37.sass assembles to these words.
PTXAS_SMOKE = [
    0x0880a010a08c10c0, 0x64c03c00089c0006, 0x86400000129c0002, 0x74000000019fc012,
    0x86400000109c000e, 0x51080c00051c0002, 0x74000000021fc00e, 0x60c40800281c000a,
    0x08000000b810a0ac, 0x91081000291c0012, 0x92100c00289c000e, 0xe4800000001c0810,
    0x18000000001c003c, 0x12007ffffc1c003c, 0x85800000001c3c02, 0x85800000001c3c02,
]

# decode_set: five groups.
PTXAS_DECODE_SET = [
    0x0880b8b0a0a08cc0, 0x64c03c00089c0006, 0x86400000109c001a, 0x86400000129c0002,
    0x51081800051c0002, 0x5b681c002a1c001e, 0x180000000000003c, 0x60c40800291c000a,
    0x08830880b8c480ac, 0x74000000021fc02e, 0x93182c00299c000e, 0x600210867f9c0811,
    0xc4800000081c0808, 0x74000000039fc00e, 0x77000000001c003e, 0x4c0008002a9c1016,
    0x088c8c809c8010a0, 0x51080c002a1c000a, 0x8c001440001c1016, 0xb3601c00321c081d,
    0x60c40800281c000a, 0xe4800400029c0012, 0xc2400000011c1815, 0x93182c00289c000e,
    0x08dcb8b8a0a0a0a0, 0x84000000011c1012, 0x84000000029c1012, 0x84000000021c1012,
    0x84000000019c1012, 0x7ae00000001c1412, 0x8540dc00001c0002, 0x7a600000021c141a,
    0x0800bc10a0dcdcdc, 0x78b803e7809c181e, 0x78b803e5811c1c1e, 0x78b803e1801c1c26,
    0xe2c8000004a01826, 0xe4800000001c0824, 0x18000000001c003c, 0x12007ffffc1c003c,
]


def code_bytes(words):
    return b"".join(w.to_bytes(8, "little") for w in words)


def cubin_text_sections(data):
    """The code of each kernel in an ELF64 cubin: {name: .text.name bytes}."""
    shoff, = struct.unpack_from("<Q", data, 0x28)
    entsize, count, names = struct.unpack_from("<HHH", data, 0x3a)
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * entsize)
                for i in range(count)]
    strtab = sections[names][4]
    out = {}
    for name_off, _, _, _, offset, size, *_ in sections:
        name = data[strtab + name_off:data.index(b"\0", strtab + name_off)].decode()
        if name.startswith(".text."):
            out[name[6:]] = data[offset:offset + size]
    return out


def without_uncontrolled_tail(code):
    """ptxas can end a kernel with a 64-byte group of BRA-to-self and NOPs that
    has no control word. It follows EXIT and never runs. kepler.py rejects it."""
    while code and int.from_bytes(code[-64:-56], "little") >> 58 != 0b10:
        code = code[:-64]
    return code


def kepler_samples(seed, per_form):
    """Random encodings of every SM37 form: guards, fields and flag bits."""
    rng = random.Random(seed)
    words = []
    for f in kepler.FORMS:
        for _ in range(per_form):
            pc = kepler.slot_pc(len(words))
            w = f.base
            if f.guarded:
                w |= kepler.GUARD.insert(rng.randrange(16))
            for key in f.keys:
                field = kepler.FIELDS[key]
                if field.kind == "special":
                    v = rng.choice(list(SPECIAL))
                elif field.kind == "target":
                    v = rng.randrange(-(1 << 20), 1 << 20) * 8
                    if (pc + 8 + v) % 64 == 8:
                        v -= 8
                    v %= 1 << 24
                else:
                    v = rng.randrange(1 << field.bits)
                w |= field.insert(v)
            for bit in f.flags:
                w |= rng.randrange(2) << bit
            words.append((f, w))
    return words


def kepler_image(words, sched=0x20):
    code = bytearray()
    for g in range(0, len(words), kepler.GROUP):
        chunk = words[g:g+kepler.GROUP]
        chunk += [kepler.NOP] * (kepler.GROUP - len(chunk))
        code += kepler.control_word([sched] * kepler.GROUP).to_bytes(8, "little")
        for w in chunk:
            code += w.to_bytes(8, "little")
    return bytes(code)


class KeplerTests(unittest.TestCase):
    def test_ptxas_words(self):
        # Instructions from CUDA 11.4 ptxas for sm_37, as nvdisasm prints them.
        for text, word in [
            ("MOV R1, c[0x0][0x44]", 0x64c03c00089c0006),
            ("S2R R6, SR_TID.X", 0x86400000109c001a),
            ("IMAD R0, R0, c[0x0][0x28], R6", 0x51081800051c0002),
            ("ISETP.GE.AND P0, PT, R0, c[0x0][0x150], PT", 0x5b681c002a1c001e),
            ("@P0 EXIT", 0x180000000000003c),
            ("ISCADD R2.CC, R0, c[0x0][0x148], 0x2", 0x60c40800291c000a),
            ("IMAD.HI.X R3, R0, R11, c[0x0][0x14c]", 0x93182c00299c000e),
            ("LDG.E.P R4, [R2]", 0x600210867f9c0811),
            ("LDG.E.128.P R4, [R4]", 0x600310be7f9c1011),
            ("LD.E R2, [R2+0x10]", 0xc4800000081c0808),
            ("ST.E.CS.U16 [R8+0x8], R21", 0xf2800000041c2054),
            ("FFMA R5, R4, c[0x0][0x154], R2", 0x4c0008002a9c1016),
            ("FFMA R5, R4, R5, c[0x2][0x0]", 0x8c001440001c1016),
            ("FFMA R4, R0, 3, -R4", 0x94101202001c0011),
            ("FMUL R6, R5, R4", 0xe3400000021c141a),
            ("@!P0 FMUL R8, R8, 0.000244140625", 0xc34001cc00202021),
            ("FMUL32I R4, R3, 1.4426950216293334961", 0x201fdc551d9c0c12),
            ("@!P0 FADD R9, -R6, R9", 0xe2c8000004a01826),
            ("FADD R7, |R10|, -RZ", 0xe2c300007f9c281e),
            ("MUFU.RSQ R4, R4", 0x84000000029c1012),
            ("STS [R5], R4", 0x7ae00000001c1412),
            ("LDS.64 R4, [0x10]", 0x7a680000081ffc12),
            ("BAR.SYNC 0x0", 0x8540dc00001c0002),
            ("SHFL.DOWN PT, R3, R8, 0x10, 0x1f", 0x78b803e5881c200e),
            ("SHFL.IDX PT, R6, R5, R6, 0x1f", 0x78b803e1031c141a),
            ("ISETP.EQ.OR P0, PT, R4, 0x7, !P0", 0xb3292000039c101d),
            ("FSETP.GEU.AND P0, PT, |R4|, 1.175494350822287508e-38, PT", 0xb5f01c04001c121d),
            ("@!P0 BRA 0x40", 0x12007fff9820003c),  # at 0x108: a group's address
            ("SSY 0x118", 0x148000007c000000),       # at 0x18
            ("I2F.F32.S8 R10, R2.B1", 0xe5c01000011c882a),
            ("IADD32I R3, R2, -0x1", 0x407fffffff9c080d),
        ]:
            with self.subTest(text=text):
                pc = {"@!P0 BRA 0x40": 0x108, "SSY 0x118": 0x18}.get(text, 0x8)
                self.assertEqual(kepler.encode(text, pc, {}), word)
                op = kepler.decode(word, pc)
                self.assertEqual(kepler.encode(op.text().rsplit(" | ", 1)[0], pc, {}), word)

    def test_hello_sm37_matches_ptxas(self):
        source = Path(__file__).with_name("hello_sm37.sass").read_text()
        self.assertEqual(kepler.assemble(source), code_bytes(PTXAS_SMOKE))

    def test_ptxas_kernel_roundtrip(self):
        code = code_bytes(PTXAS_DECODE_SET)
        ops = list(kepler.instructions(code))
        self.assertEqual(len(ops), 35)
        self.assertEqual(ops[0].sched, 0x30)
        self.assertEqual([op.form.root for op in ops[-2:]], ["EXIT", "BRA"])
        self.assertEqual(kepler.assemble("\n".join(op.text() for op in ops)), code)

    def test_control_word(self):
        scheds = kepler.schedules(0x0880b8b0a0a08cc0)
        self.assertEqual(scheds, [0x30, 0x23, 0x28, 0x28, 0x2c, 0x2e, 0x20])
        self.assertEqual(kepler.control_word(scheds), 0x0880b8b0a0a08cc0)
        for bad in (0x64c03c00089c0006, 0x0880b8b0a0a08cc1):
            with self.assertRaises(ValueError):
                kepler.schedules(bad)

    def test_every_form_roundtrip(self):
        for f, w in kepler_samples(seed=37, per_form=8):
            with self.subTest(form=f.name_template, word=hex(w)):
                op = kepler.decode(w, 0x8)
                self.assertIs(op.form, f)
                self.assertEqual(kepler.encode(op.text().rsplit(" | ", 1)[0], 0x8, {}), w)

    def test_forms_never_overlap(self):
        forms = kepler.FORMS
        for i, a in enumerate(forms):
            for b in forms[i+1:]:
                if (a.base ^ b.base) & a.fixed & b.fixed == 0:
                    self.fail(f"{a.name_template} {a.template!r} and {b.name_template} {b.template!r}")

    def test_labels_groups_and_padding(self):
        source = "\n".join(["top: S2R R0, SR_TID.X | sched=0x20"] +
                            ["IADD32I R0, R0, 0x1 | sched=0x20"] * 6 +
                            ["second: @P0 BRA top | sched=0x20", "BRA second | sched=0x20",
                             "BRA third | sched=0x20", "third: EXIT | sched=0x20"])
        code = kepler.assemble(source)
        self.assertEqual(len(code), 128)
        ops = list(kepler.instructions(code))
        # A group's first instruction is reached through the group's address.
        self.assertEqual([op.branch_target() for op in ops[7:10]], [0x0, 0x40, 0x60])
        self.assertEqual(ops[11].word, kepler.NOP)
        self.assertEqual(ops[11].sched, kepler.PAD_SCHED)
        self.assertEqual(kepler.assemble("\n".join(op.text() for op in ops)), code)

    def test_float_immediates(self):
        self.assertEqual(kepler.encode("FMUL R2, R3, 0.5", 8, {}),
                         kepler.encode("FMUL R2, R3, 0x3f000000", 8, {}))
        self.assertIn("0x3f000000", kepler.decode(kepler.encode("FMUL R2, R3, 0.5", 8, {}), 8).text())
        # A 32-bit pattern goes in FMUL32I; FMUL holds only the top 20 bits.
        kepler.encode("FMUL32I R2, R3, 1.1", 8, {})
        with self.assertRaises(ValueError):
            kepler.encode("FMUL R2, R3, 1.1", 8, {})

    def test_reject_bad_inputs(self):
        for source in ["NOP", "NOP | sched=0x100", "NOP | stall=1", "MAGIC R1 | sched=0",
                       "MOV R256, R0 | sched=0", "MOV R1, c[0x0][0x42] | sched=0",
                       "LDG.E R2, [R2+0x10] | sched=0", "BRA 0x4 | sched=0",
                       "BRA 0x48 | sched=0", "SSY nowhere | sched=0", "@P0 SSY 0x0 | sched=0",
                       "x: NOP | sched=0\nx: NOP | sched=0"]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                kepler.assemble(source)
        with self.assertRaises(ValueError):
            kepler.assemble("NOP | sched=0", base=8)
        for bad in [bytes(8), bytes(64), b"\xff" * 64]:
            with self.assertRaises(ValueError):
                list(kepler.instructions(bad))

    def test_reject_missing_required_operands(self):
        for mnemonic in ("MOV", "IADD32I", "LDG.E", "STS", "BRA", "@P0 BRA"):
            source = f"{mnemonic} | sched=0x20"
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "operand form"):
                kepler.assemble(source)

    def test_operand_free_instructions_roundtrip(self):
        source = "NOP | sched=0x20\nEXIT | sched=0x20"
        code = kepler.assemble(source)
        instructions = list(kepler.instructions(code))
        self.assertEqual([op.form.root for op in instructions[:2]], ["NOP", "EXIT"])
        self.assertEqual(kepler.assemble("\n".join(op.text() for op in instructions)), code)

    def test_cli_roundtrip(self):
        cli = Path(__file__).with_name("sass.py")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "demo.sass"
            out = Path(tmp) / "demo.bin"
            src.write_text("MOV R2, R3 | sched=0x20\nEXIT | sched=0x20")
            subprocess.run([sys.executable, "-B", cli, "asm", "--arch", "SM37", src, "-o", out],
                           check=True)
            dis = subprocess.check_output([sys.executable, "-B", cli, "dis", "--arch", "SM37", out],
                                          text=True)
            self.assertEqual(kepler.assemble(dis), out.read_bytes())

    @unittest.skipUnless(os.environ.get("NVDISASM_SM37"), "set NVDISASM_SM37 to CUDA 11.4 nvdisasm")
    def test_nvidia_sm37(self):
        # NVIDIA must decode every sample of every form, and its text must
        # encode back to the same word. Also the ptxas kernel, as a whole.
        nv = os.environ["NVDISASM_SM37"]
        for seed in (1, 2, 3):
            words = [w for _, w in kepler_samples(seed, per_form=8)]
            kepler.differential(kepler_image(words), f"forms-{seed}.bin", nv)
        kepler.differential(code_bytes(PTXAS_DECODE_SET), "decode_set.bin", nv)

    @unittest.skipUnless(os.environ.get("PTXAS_SM37"), "set PTXAS_SM37 to CUDA 11.4 ptxas")
    def test_ptxas_sm37_reference(self):
        # Recompile the reference kernels: ptxas must still emit the golden
        # words above, and every kernel must decode and assemble back to its
        # own bytes. With NVDISASM_SM37 set, NVIDIA must agree on each one.
        ptx = Path(__file__).with_name("sm37_reference.ptx")
        with tempfile.TemporaryDirectory() as tmp:
            cubin = Path(tmp) / "sm37_reference.cubin"
            subprocess.run([os.environ["PTXAS_SM37"], "-arch=sm_37", ptx, "-o", cubin],
                           check=True, capture_output=True)
            kernels = cubin_text_sections(cubin.read_bytes())
        self.assertEqual(sorted(kernels), ["decode_set", "gemv_q8", "ldg", "misc", "smoke"])
        self.assertEqual(kernels["smoke"], code_bytes(PTXAS_SMOKE))
        self.assertEqual(kernels["decode_set"], code_bytes(PTXAS_DECODE_SET))
        nv = os.environ.get("NVDISASM_SM37")
        for name, code in sorted(kernels.items()):
            with self.subTest(kernel=name):
                code = without_uncontrolled_tail(code)
                ops = list(kepler.instructions(code))
                self.assertEqual(kepler.assemble("\n".join(op.text() for op in ops)), code)
                if nv:
                    kepler.differential(code, f"{name}.bin", nv)


class AuditTests(unittest.TestCase):
    def test_explicit_wait_fixes_xu_reuse(self):
        start = "MUFU.EX2 R3, R2 | wr=0 stall=2\n"
        self.assertIn("xu-barrier-reuse", findings(start + "MUFU.RCP R7, R8 | wr=0"))
        self.assertFalse(findings(start + "MUFU.RCP R7, R3 | wr=0 wait=1 stall=2\nEXIT | wait=1"))

    def test_cfg_merge_and_backedge(self):
        body = "@P0 BRA join\nMUFU.RSQ R8, R4 | wr=1\njoin: MUFU.RSQ R9, R3 | wr=1"
        self.assertIn("xu-barrier-reuse", findings(body))
        self.assertIn("xu-barrier-reuse", findings("loop: F2I.NTZ R3, R2 | wr=1\nBRA loop"))
        self.assertNotIn("xu-barrier-reuse", findings(body.replace("join: MUFU","join: NOP | wait=2\nMUFU")))

    def test_lsu_raw_war(self):
        self.assertIn("scoreboard-RAW", findings("LDG.E.128 R8, [R4.64] | wr=2\nMOV R16, R11"))
        self.assertIn("scoreboard-WAR", findings("STG.E [R4.64], R8 | rd=1\nMOV R5, RZ"))
        self.assertFalse(findings("LDG.E R8, [R4.64] | wr=2 stall=2\nMOV R10, R8 | wait=4"))

    def test_wait_right_behind_the_barrier_it_waits_on(self):
        # The barrier is set a cycle after issue: stall 1 lets the next wait pass early.
        self.assertIn("scoreboard-early-wait", findings("LDG.E R8, [R4.64] | wr=2\nMOV R10, R8 | wait=4"))
        self.assertIn("scoreboard-early-wait", findings("STG.E [R4.64], R8 | rd=1 stall=0\nMOV R5, RZ | wait=2"))
        self.assertIn("scoreboard-early-wait", findings("MUFU.EX2 R3, R2 | wr=3\nMUFU.EX2 R5, R4 | wr=3 wait=8"))
        self.assertNotIn("scoreboard-early-wait", findings("LDG.E R8, [R4.64] | wr=2\nNOP\nMOV R10, R8 | wait=4"))
        self.assertNotIn("scoreboard-early-wait", findings("LDG.E R8, [R4.64] | wr=2\nMOV R10, R9 | wait=8"))

    def test_volta_sm70_wide_lsu_and_hmma_hazards(self):
        # SM70 global loads/stores carry .SYS after .64/.128; upper bundle regs and alignment must still be checked.
        self.assertIn("scoreboard-RAW", findings("LDG.E.128.SYS R8, [R4] | wr=2\nMOV R16, R11", arch="SM70"))
        self.assertIn("scoreboard-RAW", findings("LDG.E.128.STRONG.SYS R8, [R4] | wr=2\nMOV R16, R11", arch="SM70"))
        self.assertIn("scoreboard-WAR", findings("STG.E.64.SYS [R4], R8 | rd=1\nMOV R9, RZ", arch="SM70"))
        self.assertIn("register-bundle", findings("LDG.E.128.SYS R10, [R4] | wr=2", arch="SM70"))
        self.assertIn("register-bundle", findings("STG.E.64.SYS [R4], R9 | rd=1", arch="SM70"))
        self.assertIn("tensor-latency", findings("HMMA.884.F32.F32.STEP0 R64, R0.ROW, R16.COL, R64\nMOV R8, R65", arch="SM70"))

    def test_hmma_f16_register_pairs(self):
        op = "HMMA.16816.F16 R162, R56, R66, R162"
        self.assertNotIn("register-bundle", findings(op))
        self.assertIn("tensor-latency", findings(op + "\nMOV R8, R163"))
        self.assertNotIn("tensor-latency", findings(op + "\nMOV R8, R164"))

    def test_tensor_latency_and_bank(self):
        for op in ("HMMA.16816.F32 R16, R8, R4, RZ",
                   "IMMA.16832.S8.S8 R16, R8.ROW, R4.COL, RZ"):
            self.assertIn("tensor-latency", findings(op + "\nMOV R8, R17"))
            self.assertNotIn("tensor-latency", findings(op + " | stall=12 yield=1\n"
                                                       "NOP | stall=12 yield=1\nMOV R8, R17"))
        self.assertIn("register-bank", findings("FFMA R2, R4, R6, R8"))
        self.assertNotIn("register-bank", findings("FFMA R2, R4, R5, R8"))

    def test_reserved_and_control_flow(self):
        self.assertEqual(findings("NOP | stall=12 rd=6"), {"stall-yield","barrier-index"})
        self.assertIn("branch-target", findings("BRA 0x100"))
        self.assertEqual(findings("EXIT\nMUFU.EX2 R2, R3 | wr=0\nMUFU.RCP R4, R5 | wr=0"), set())

    def test_volta_sm70_extended_hazards(self):
        # 64-bit pair widths on CS2R and FP64 forms, XU barrier reuse, ATOMG LSU tracking, HMMA.884.F16.
        self.assertIn("register-bundle", findings("CS2R R9, SRZ", arch="SM70"))
        self.assertIn("scoreboard-RAW", findings("CS2R R8, SR_GLOBALTIMERLO | wr=0\nMOV R16, R9", arch="SM70"))
        self.assertIn("register-bundle", findings("ATOMG.E.ADD.STRONG.GPU PT, R8, [R5], R10 | wr=0", arch="SM70"))
        self.assertIn("scoreboard-WAR", findings("ATOMG.E.ADD.STRONG.GPU PT, RZ, [R4], R10 | rd=1\nMOV R5, RZ", arch="SM70"))
        self.assertIn("untracked-result", findings("ATOMG.E.ADD.STRONG.GPU PT, R8, [R4], R10", arch="SM70"))
        self.assertNotIn("untracked-result", findings("ATOMG.E.ADD.STRONG.GPU PT, RZ, [R4], R10", arch="SM70"))
        self.assertIn("tensor-latency", findings("HMMA.884.F16.F16.STEP0 R64, R0.ROW, R16.COL, R64\nMOV R8, R65", arch="SM70"))
        self.assertIn("register-bundle", findings("LDG.E.128.STRONG.GPU R10, [R4] | wr=0", arch="SM70"))
        self.assertIn("scoreboard-WAR", findings("STG.E.EF.128.SYS [R4], R8 | rd=1\nMOV R11, RZ", arch="SM70"))
        for bad in ("I2F.F64.U32 R9, R2 | wr=0", "FRND.F64 R8, R3 | wr=0",
                    "F2F.F32.F64 R9, R3 | wr=0", "DMUL R8, R4, R3 | wr=0",
                    "DADD R8, R4, -R3 | wr=0", "DFMA R8, R4, R6, R3 | wr=0"):
            with self.subTest(bad=bad):
                self.assertIn("register-bundle", findings(bad, arch="SM70"))
        self.assertIn("scoreboard-RAW", findings("DMUL R8, R4, R6 | wr=0\nMOV R16, R9", arch="SM70"))
        self.assertIn("xu-barrier-reuse", findings("I2F.F64.U32 R8, R2 | wr=0\nDMUL R10, R4, R6 | wr=0", arch="SM70"))
        self.assertIn("xu-barrier-reuse", findings("FRND.F64 R8, R4 | wr=0\nDFMA R10, R4, R6, R12 | wr=0", arch="SM70"))
        self.assertIn("xu-barrier-reuse", findings("DADD R8, R4, -R6 | wr=0\nF2F.F32.F64 R10, R12 | wr=0", arch="SM70"))
        self.assertIn("scoreboard-RAW", findings("IADD3 R8, P1, R2, R4, R6 | wr=0\nIADD3.X R10, R2, R4, R6, P1, !PT", arch="SM70"))

    def test_volta_sm70_pr_mask_hazards(self):
        # P2R/P2R.B1 read and R2P (B0/B1) write the P0..P6 bits selected by the low 7 bits of the immediate mask.
        for p2r in ("P2R R10, PR, RZ, {mask}", "P2R.B1 R10, PR, RZ, {mask}"):
            with self.subTest(p2r=p2r):
                self.assertIn("scoreboard-RAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{p2r.format(mask='0x2')}", arch="SM70"))
                self.assertNotIn("scoreboard-RAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{p2r.format(mask='0x4')}", arch="SM70"))
                self.assertNotIn("scoreboard-RAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{p2r.format(mask='0x200')}", arch="SM70"))
                self.assertEqual(findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0 stall=2\n{p2r.format(mask='0x2')} | wait=1", arch="SM70"), set())
        for r2p in ("R2P PR, R4, {mask}", "R2P PR, R4.B1, {mask}"):
            with self.subTest(r2p=r2p):
                self.assertIn("scoreboard-RAW", findings(
                    f"{r2p.format(mask='0x2')} | wr=0\n@P1 MOV R8, R9", arch="SM70"))
                self.assertNotIn("scoreboard-RAW", findings(
                    f"{r2p.format(mask='0x4')} | wr=0\n@P1 MOV R8, R9", arch="SM70"))
                self.assertEqual(findings(
                    f"{r2p.format(mask='0x2')} | wr=0 stall=2\n@P1 MOV R8, R9 | wait=1", arch="SM70"), set())
                self.assertIn("scoreboard-WAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{r2p.format(mask='0x2')}", arch="SM70"))
                self.assertNotIn("scoreboard-WAW", findings(
                    f"IADD3 R8, P1, R2, R3, R4 | wr=0\n{r2p.format(mask='0x4')}", arch="SM70"))
        for p2r, r2p in (("P2R R10, PR, RZ, {mask}", "R2P PR, R4, {mask}"),
                         ("P2R.B1 R10, PR, RZ, {mask}", "R2P PR, R4.B1, {mask}")):
            with self.subTest(p2r=p2r, r2p=r2p):
                self.assertIn("scoreboard-WAR", findings(
                    f"{p2r.format(mask='0x2')} | rd=1\n{r2p.format(mask='0x2')}", arch="SM70"))
                self.assertNotIn("scoreboard-WAR", findings(
                    f"{p2r.format(mask='0x2')} | rd=1\n{r2p.format(mask='0x4')}", arch="SM70"))
                # Bit 7 (PT) is read-only/always-true and must not create a P7 hazard.
                self.assertEqual(findings(
                    f"{r2p.format(mask='0x80')} | wr=0\n{p2r.format(mask='0x80')}", arch="SM70"), set())
                self.assertEqual(findings(
                    f"{r2p.format(mask='0xff')} | wr=0\n{p2r.format(mask='0x80')}", arch="SM70"), set())
                raw_all = audit(list(instructions(assemble(
                    f"{r2p.format(mask='0xff')} | wr=0\n{p2r.format(mask='0xff')}", arch="SM70"), arch="SM70")))
                self.assertEqual([(f.code, f.detail) for f in raw_all],
                                 [("scoreboard-RAW", "B0: P0,P1,P2,P3,P4,P5,P6")])


def maxwell_samples(seed, per_form):
    """Random encodings of every SM50 form. NaNs are left out: nvdisasm drops their payload."""
    rng = random.Random(seed)
    words = []
    for f in maxwell.FORMS:
        for _ in range(per_form):
            pc = maxwell.slot_pc(len(words))
            w = f.base
            if f.guarded:
                w |= maxwell.GUARD.insert(rng.randrange(16))
            for key in f.keys:
                field = maxwell.FIELDS[key]
                if field.kind == "special":
                    v = rng.choice(list(SPECIAL))
                elif field.kind == "target":
                    v = rng.randrange(-(1 << 18), 1 << 18) * 8
                    if (pc + 8 + v) % 32 == 8:
                        v -= 8
                    v %= 1 << 24
                else:
                    v = rng.choice([0, (1 << field.bits) - 1, rng.randrange(1 << field.bits)])
                    exponent = {"fimm": 11, "f32": 23}.get(field.kind)
                    if exponent and v >> exponent & 255 == 255:
                        v &= ~(1 << exponent)
                w |= field.insert(v)
            words.append(w)
    return words


def maxwell_image(words, sched=0x7e0):
    words = words + [maxwell.NOP] * (-len(words) % maxwell.BUNDLE)
    control = maxwell.bundle_control([sched] * maxwell.BUNDLE)
    return code_bytes(w for i in range(0, len(words), maxwell.BUNDLE)
                      for w in [control] + words[i:i+maxwell.BUNDLE])


# Forms that only hand-written kernels use: ptxas picks other instructions.
NOT_FROM_PTXAS = {
    "IADD {D}, {A}, {I}", "LOP.AND {D}, {A}, {I}", "LOP.OR {D}, {A}, {I}", "LOP.XOR {D}, {A}, {I}",
    "XMAD {D}, {A}.H1, {B}, {C}", "XMAD.MRG {D}, {A}, {B}, {C}", "XMAD.PSL {D}, {A}, {I16}, {C}",
    "XMAD.CBCC {D}, {A}, {B}, {C}",
    "ISETP.LT.AND {P}, {Q}, {A}, {B}, {R}", "ISETP.LT.AND {P}, {Q}, {A}, {I}, {R}",
    "ISETP.EQ.AND {P}, {Q}, {A}, {B}, {R}", "ISETP.EQ.AND {P}, {Q}, {A}, {I}, {R}",
}


class MaxwellTests(unittest.TestCase):
    def test_compare_codes(self):
        """ISETP keeps the condition in bits 49..51 and signedness in bit 48."""
        codes = {"LT": 1, "EQ": 2, "LE": 3, "GT": 4, "NE": 5, "GE": 6}
        forms = [f for f in maxwell.FORMS if f.name.startswith("ISETP.")]
        self.assertTrue(forms)
        for f in forms:
            self.assertEqual(codes[f.name.split(".")[1]], f.base >> 49 & 7, f.name)
            self.assertEqual(".U32" not in f.name, bool(f.base >> 48 & 1), f.name)

    def test_nvidia_text(self):
        # Words and their text as CUDA 11.4 nvdisasm prints them.
        for word, text in (
                (0x5cc00a0001070c08, "IADD3 R8, R12, R16, R20"),
                (0x5cc20a0001070c08, "IADD3 R8, R12, R16, -R20"),
                (0x5cc00a2001070c08, "IADD3.RS R8, R12, R16, R20"),
                (0xef4e100001070c08, "LDS.U.128 R8, [R12+0x10]"),
                (0x4c10800002070c08, "IADD R8.CC, R12, c[0x0][0x80]"),
                (0x5b300a1801070c08, "XMAD.PSL.CBCC R8, R12.H1, R16.H1, R20"),
                (0x5b000a2801070c08, "XMAD.MRG R8, R12, R16.H1, R20"),
                (0x5cb0018000771a09, "F2I.S32.F32.TRUNC R9, R7"),
                (0xeed420000007ff05, "LDG.E R5, [RZ]"),
                (0xeed420000087ff05, "LDG.E R5, [0x8]"),
                (0x4bd7000000870505, "LEA R5, R5, c[0x0][0x20]"),
                (0xf0a81b8000070000, "BAR.SYNC 0x0"),
                (0x1c0ffffffff71212, "IADD32I R18, R18, -0x1"),
                (0x1e03dcccccd70c08, "FMUL32I R8, R12, 0.10000000149011611938"),
                (0xe290000001800000, "SSY 0x20")):
            with self.subTest(text=text):
                self.assertEqual(maxwell.decode(word).text().partition(" | ")[0], text)
                self.assertEqual(maxwell.encode(text, 0, {}), word)
        with self.assertRaises(ValueError):
            maxwell.encode("@P0 SSY 0x20", 0, {})

    def test_every_form_roundtrip(self):
        code = maxwell_image(maxwell_samples(0, per_form=16))
        ops = list(maxwell.instructions(code))
        self.assertEqual(maxwell.assemble("\n".join(op.text() for op in ops)), code)
        for bits in (0x7fc00000, 0xffc00000, 0x7f800001, 0xffedb000, 0x7f800000, 0xff800000, 0x80000000):
            self.assertEqual(maxwell.float_bits(maxwell.float_text(bits)), bits)

    @unittest.skipUnless(os.environ.get("NVDISASM_SM50"), "set NVDISASM_SM50 to CUDA 11.4 nvdisasm")
    def test_nvidia_sm50(self):
        # NVIDIA must decode every sample of every form and print our text for it.
        for seed in (1, 2, 3):
            maxwell.differential(maxwell_image(maxwell_samples(seed, per_form=16)),
                                 f"forms-{seed}.bin", os.environ["NVDISASM_SM50"])

    @unittest.skipUnless(os.environ.get("PTXAS_SM50"), "set PTXAS_SM50 to CUDA 11.4 ptxas")
    def test_ptxas_sm50_reference(self):
        # The source of the SM50 inference kernels and the other forms: every kernel must
        # decode, assemble back to its own bytes and pass the scheduling audit. With
        # NVDISASM_SM50 set, NVIDIA must agree on each instruction.
        here = Path(__file__).resolve().parent
        nv = os.environ.get("NVDISASM_SM50")
        pack_ptx = here.parents[1] / "kernels/sm37/kernels_sm37.ptx"
        pack_obj = here.parents[1] / "kernels/sm50/dense/build/kernels_sm50.o"
        pack = {}
        nop_bundle = maxwell.assemble("\n".join(["NOP | sched=0x007e0"] * 3))
        def strip_nop_bundles(code):
            while code.endswith(nop_bundle) and len(code) > 32:
                code = code[:-32]
            return code
        self.assertTrue(pack_obj.exists(), f"missing {pack_obj}; build TARGET=nvidia-gm107 first")
        image = read_image(pack_obj)
        bounds = [start for start, _ in image.entries] + [len(image.data)]
        for i, (_, name) in enumerate(image.entries):
            pack[name] = strip_nop_bundles(image.data[bounds[i]:bounds[i + 1]])
        seen = set()
        for ptx in (pack_ptx, here / "sm50_reference.ptx"):
            with tempfile.TemporaryDirectory() as tmp:
                cubin = Path(tmp) / "reference.cubin"
                subprocess.run([os.environ["PTXAS_SM50"], "-arch=sm_50", ptx, "-o", cubin],
                               check=True, capture_output=True)
                kernels = cubin_text_sections(cubin.read_bytes())
            self.assertTrue(kernels)
            if ptx == pack_ptx:
                self.assertEqual(sorted(kernels), sorted(pack))
            for name, code in sorted(kernels.items()):
                with self.subTest(kernel=name):
                    ops = list(maxwell.instructions(code))
                    seen |= {f"{op.form.name} {op.form.template}" for op in ops}
                    self.assertEqual(maxwell.assemble("\n".join(op.text() for op in ops)), code)
                    self.assertEqual(maxwell_hazards.audit(ops), [])
                    if nv:
                        maxwell.differential(code, f"{name}.bin", nv)
                    if ptx == pack_ptx:
                        self.assertEqual(pack[name], strip_nop_bundles(code))
        self.assertEqual({f"{f.name} {f.template}" for f in maxwell.FORMS} - seen, NOT_FROM_PTXAS)

    def test_hazard_audit(self):
        def codes(*lines):
            return {f.code for f in maxwell_hazards.audit(list(maxwell.instructions(maxwell.assemble("\n".join(lines)))))}
        load = "LDG.E R4, [R6+0x0] | sched=0x00712"          # wr=0
        self.assertEqual(set(), codes(load, "MOV R6, R4 | sched=0x00ff6", "EXIT | sched=0x007ff"))
        # 0x017f6 waits on SB1, not SB0.
        self.assertEqual({"scoreboard-RAW", "scoreboard-WAR"},
                         codes(load, "MOV R6, R4 | sched=0x017f6", "EXIT | sched=0x007ff"))
        # The address register is replaced while the load may still read it.
        self.assertEqual({"scoreboard-WAR"}, codes(load, "MOV R6, RZ | sched=0x007f6", "EXIT | sched=0x007ff"))
        self.assertEqual({"fixed-latency"},
                         codes("ISETP.EQ.AND P0, PT, R0, RZ, PT | sched=0x007f6", "@P0 EXIT | sched=0x007ff"))
        # Stall 13 reaches its full length only with yield (bit 4 clear).
        setp = "ISETP.EQ.AND P0, PT, R0, RZ, PT | sched="
        self.assertEqual({"fixed-latency"}, codes(setp + "0x007fd", "@P0 EXIT | sched=0x007ff"))
        self.assertEqual(set(), codes(setp + "0x007ed", "@P0 EXIT | sched=0x007ff"))
        self.assertEqual({"scoreboard-RAW"},
                         codes("I2F.F32.S32 R2, R2 | sched=0x007f6", "FMUL R4, R2, R3 | sched=0x007f6"))

    def audit_codes(self, *lines, **options):
        ops = list(maxwell.instructions(maxwell.assemble("\n".join(lines))))
        return {f.code for f in maxwell_hazards.audit(ops, **options)}

    def test_hazard_audit_skipped_instructions(self):
        # A guarded instruction may be skipped, and then settles nothing.
        exit_, use = "EXIT | sched=0x007ff", "MOV R8, R4 | sched=0x007f6"
        load = "LDS.U.32 R4, [R6] | sched=0x007f2"
        for guard, expected in (("", set()), ("@P0 ", {"scoreboard-RAW"}), ("@!PT ", {"scoreboard-RAW"})):
            with self.subTest(guard=guard):
                self.assertEqual(expected, self.audit_codes(
                    load, guard + "BAR.SYNC 0x0 | sched=0x007f6", use, exit_))
                # The second load's SB0 covers the first one only if it runs.
                self.assertEqual(expected, self.audit_codes(
                    load, guard + "LDS.U.32 R5, [R7] | sched=0x00712",
                    "MOV R8, R4 | sched=0x00ff6", exit_))
        # The wait mask in the schedule applies even to a skipped instruction.
        self.assertEqual(set(), self.audit_codes(
            "LDS.U.32 R4, [R6] | sched=0x00712", "@!PT BAR.SYNC 0x0 | sched=0x00ff6", use, exit_))

    def test_hazard_audit_sync(self):
        # SYNC goes to the join point saved on the path, wherever it is laid out.
        for use, expected in (("0x007f6", {"scoreboard-RAW"}), ("0x00ff6", set())):
            self.assertEqual(expected, self.audit_codes(
                "SSY joined | sched=0x007f6", "BRA body | sched=0x007ff",
                "joined:", "LDG.E R4, [R6] | sched=0x00712", f"MOV R8, R4 | sched={use}",
                "EXIT | sched=0x007ff", "body:", "SYNC | sched=0x007ff"))
        # The join point itself lies before its SSY.
        self.assertEqual({"scoreboard-RAW"}, self.audit_codes(
            "BRA start | sched=0x007ff",
            "joined:", "LDG.E R4, [R6] | sched=0x00712", "MOV R8, R4 | sched=0x007f6",
            "EXIT | sched=0x007ff", "start:", "SSY joined | sched=0x007f6", "SYNC | sched=0x007ff"))
        # Nested regions: the inner SYNC must not go to the outer join point.
        self.assertEqual({"scoreboard-RAW"}, self.audit_codes(
            "SSY outer | sched=0x007f6", "SSY inner | sched=0x007f6", "SYNC | sched=0x007ff",
            "inner:", "LDG.E R4, [R6] | sched=0x00712", "SYNC | sched=0x007ff",
            "outer:", "MOV R8, R4 | sched=0x007f6", "EXIT | sched=0x007ff"))
        self.assertEqual({"branch-target"}, self.audit_codes(
            "SSY 0x1000 | sched=0x007f6", "EXIT | sched=0x007ff"))
        self.assertEqual({"sync-target"}, self.audit_codes("SYNC | sched=0x007ff"))
        # One join point may be on the stack twice: repeat, middle, repeat, end.
        self.assertEqual({"scoreboard-RAW"}, self.audit_codes(
            "SSY end | sched=0x007f6", "SSY repeat | sched=0x007f6",
            "SSY middle | sched=0x007f6", "SSY repeat | sched=0x007f6", "SYNC | sched=0x007ff",
            "repeat:", "LDS.U.32 R4, [R6] | sched=0x007f2", "SYNC | sched=0x007ff",
            "middle:", "BAR.SYNC 0x0 | sched=0x007f6", "SYNC | sched=0x007ff",
            "end:", "MOV R8, R4 | sched=0x007f6", "EXIT | sched=0x007ff"))
        # A loop that pushes without ever syncing still terminates.
        self.assertEqual(set(), self.audit_codes(
            "again:", "SSY done | sched=0x007f6", "BRA again | sched=0x007ff",
            "done:", "EXIT | sched=0x007ff"))

    def test_hazard_audit_never_executed(self):
        # @!PT leaves only the schedule: no branch, no SYNC, no register access.
        exit_ = "EXIT | sched=0x007ff"
        for line in ("SYNC", "BRA 0x1000", "BRA dead", "LDG.E R4, [R6]", "MOV R6, R4"):
            with self.subTest(line=line):
                self.assertEqual(set(), self.audit_codes(
                    "LDG.E R4, [R6] | sched=0x007f2", f"@!PT {line} | sched=0x007f6", exit_,
                    "dead:", "SYNC | sched=0x007ff"))
        # @P0 may execute each of them.
        self.assertEqual({"sync-target"}, self.audit_codes("@P0 SYNC | sched=0x007ff", exit_))
        self.assertEqual({"branch-target"}, self.audit_codes("@P0 BRA 0x1000 | sched=0x007ff", exit_))

    def test_raw_image_entries(self):
        # A raw image may hold several kernels: the second one is audited too.
        code = maxwell.assemble("\n".join((
            "EXIT | sched=0x007ff", "NOP | sched=0x007e0", "NOP | sched=0x007e0",
            "LDG.E R4, [R6] | sched=0x00712", "MOV R8, R4 | sched=0x007f6", "EXIT | sched=0x007ff")))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "two.bin"
            path.write_bytes(code)
            self.assertEqual({"scoreboard-RAW": 1}, verify(read_image(path), "SM50")["counts"])

    def test_no_overlapping_forms(self):
        for i, a in enumerate(maxwell.FORMS):
            for b in maxwell.FORMS[i+1:]:
                both = a.mask & b.mask
                self.assertNotEqual(
                    a.base & both, b.base & both,
                    f"SM50 forms overlap: {a.name} ({a.template}) vs {b.name} ({b.template})")

    def test_round_trip_and_bundles(self):
        src = """
start:
    MOV R1, c[0x0][0x20] | sched=0x0007f6
    S2R R0, SR_TID.X | sched=0x00071f
    ISETP.GE.U32.AND P0, PT, R0, c[0x0][0x150], PT | sched=0x000fed
    @P0 BRA done | sched=0x0007f0
    FFMA R2, R0, R0, c[0x0][0x148] | sched=0x0007f1
    STG.E [R4+0x0], R2 | sched=0x0007f5
done:
    EXIT | sched=0x0007ff
    BRA done | sched=0x0007ff
"""
        code = maxwell.assemble(src)
        self.assertEqual(len(code) % 32, 0)
        ops = list(maxwell.instructions(code))
        re = maxwell.assemble("\n".join(op.text() for op in ops))
        self.assertEqual(re, code)


if __name__ == "__main__":
    unittest.main()
