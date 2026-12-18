"""Fix SageAttention 2.2.0's sm90_compile.py name collision (idempotent).

In v2.2.0 the register_fake implementation of
sageattention_sm90::qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf has the
SAME Python name as the custom op, so the module attribute that core.py calls
(sageattn_qk_int8_pv_fp8_cuda_sm90 -> sm90_compile.<name>) is the shape-only
fake: the Hopper kernel is never launched and the output is left unwritten.
Fixed upstream in d9704247a5 ("fix same name issue in sm09_compile.py"),
after the v2.2.0 tag. Python-only; no rebuild needed.

    python patch_sage_sm90.py envs/sage/sm90/sageattention/sm90_compile.py
"""
import sys
from pathlib import Path

NAME = "qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf"
FAKE = f'@torch.library.register_fake("sageattention_sm90::{NAME}")\ndef {NAME}('
FIXED = f'@torch.library.register_fake("sageattention_sm90::{NAME}")\ndef {NAME}_fake_impl('

for path in map(Path, sys.argv[1:]):
    text = path.read_text()
    if FIXED in text:
        print(f"{path}: already patched")
    elif text.count(FAKE) == 1:
        path.write_text(text.replace(FAKE, FIXED))
        print(f"{path}: patched ({NAME} fake renamed to {NAME}_fake_impl)")
    else:
        sys.exit(f"{path}: unexpected sm90_compile.py layout; inspect manually")
