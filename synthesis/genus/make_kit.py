"""
Build the Genus kit: one folder (and a .tar.gz of it) to copy to the lab PC.

    python synthesis/genus/make_kit.py

Writes synthesis/genus/hsa_genus_kit/ and synthesis/genus/hsa_genus_kit.tar.gz:

    rtl/baseline/   hardware/hsa_baseline/rtl   (HSA, P0/P1)
    rtl/n6/         hardware/pp_bsr/rtl       (N1 + N6)
    rtl/novelty/    hardware/lsp/rtl          (N1 + N6 + N7) + xpm_memory_tdpram_genus.sv
    lib/            the two gsclib045 .lib files (Cadence GPDK045, not distributed; see GPDK045_LIB_DIR)
    genus_run.tcl, run_genus.sh

The RTL is copied, never edited in place. The copies are made plain ASCII with LF line endings (the sources have
box-drawing characters in comments and some CRLF files); only comment characters change.
"""

import os
import shutil
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
KIT = os.path.join(HERE, 'hsa_genus_kit')
TAR = os.path.join(HERE, 'hsa_genus_kit.tar.gz')

RTL = {'baseline': os.path.join(ROOT, 'hardware', 'hsa_baseline', 'rtl'),
       'n6': os.path.join(ROOT, 'hardware', 'pp_bsr', 'rtl'),
       'novelty': os.path.join(ROOT, 'hardware', 'lsp', 'rtl')}
# The Cadence GPDK045 / gsclib045 .lib files are licensed and not distributed here. Point GPDK045_LIB_DIR at them.
LIB_DIR = os.environ.get('GPDK045_LIB_DIR', '')
FILES = ['pe.sv', 'line_switch.sv', 'pe_group.sv', 'pe_line.sv', 'systolic_array.sv', 'hsa_top.sv']
LIBS = ['slow_vdd1v0_basicCells.lib', 'fast_vdd1v0_basicCells.lib']
ASCII = {'─': '-', '—': '-', '–': '-', '→': '->', '←': '<-', '×': 'x', '≤': '<=', '≥': '>=', '·': '.',
         '…': '...', '‘': "'", '’': "'", '“': '"', '”': '"', 'ℓ': 'l', '│': '|', '≈': '~', '÷': '/'}


def to_ascii(text):
    text = text.replace('\r\n', '\n')
    out = []
    for ch in text:
        out.append(ch if ord(ch) < 128 else ASCII.get(ch, '?'))
    return ''.join(out)


def copy_text(src, dst):
    with open(src, encoding='utf-8') as f:
        text = to_ascii(f.read())
    with open(dst, 'w', encoding='ascii', newline='\n') as f:
        f.write(text)


def main():
    if os.path.isdir(KIT):
        shutil.rmtree(KIT)
    for design, src in RTL.items():
        os.makedirs(os.path.join(KIT, 'rtl', design))
        for f in FILES:
            copy_text(os.path.join(src, f), os.path.join(KIT, 'rtl', design, f))
    copy_text(os.path.join(HERE, 'xpm_memory_tdpram_genus.sv'),
              os.path.join(KIT, 'rtl', 'novelty', 'xpm_memory_tdpram_genus.sv'))
    os.makedirs(os.path.join(KIT, 'lib'))
    for lib in LIBS:
        if LIB_DIR and os.path.isfile(os.path.join(LIB_DIR, lib)):
            shutil.copy(os.path.join(LIB_DIR, lib), os.path.join(KIT, 'lib', lib))
        else:
            print(f"note: {lib} not copied; place it in {os.path.join(KIT, 'lib')} (set GPDK045_LIB_DIR to automate)")
    for f in ('genus_run.tcl', 'run_genus.sh', 'genus_run_nl.tcl', 'run_genus_nl.sh'):
        copy_text(os.path.join(HERE, f), os.path.join(KIT, f))

    def mode(ti):
        ti.mode = 0o755 if ti.isdir() or ti.name.endswith('.sh') else 0o644
        return ti
    with tarfile.open(TAR, 'w:gz') as t:
        t.add(KIT, arcname='hsa_genus_kit', filter=mode)
    n = sum(len(fs) for _, _, fs in os.walk(KIT))
    print(f"kit: {KIT} ({n} files)\ntar: {TAR} ({os.path.getsize(TAR) / 1e6:.1f} MB)")


if __name__ == '__main__':
    main()
