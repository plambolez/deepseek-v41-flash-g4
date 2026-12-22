"""Optional second probe. Restore only the row tiles requested by a CPU worker."""

from pathlib import Path

src = Path("/opt/basalt/src/kernels/cpu/native_expert.cpp")
s = src.read_text()
if "qtest::" in s:
    raise RuntimeError("already installed")
gu = "        mxfp4_512_gu_rows(blob, f.gu_row, f.up_off, n, glu_of(f), act, nt, ff, r0, r1);"
down = "        mxfp4_512_down_rows(blob + f.down_off, f.d_row, n, hq, nt, out, r0, r1);"
if s.count(gu) != 1 or s.count(down) != 1:
    raise RuntimeError("expected v3")
s = s.replace(
    gu,
    """        if (qtest::compressed(blob)) {
            if (nt!=1 || n!=5120) std::abort();
            constexpr int plane = (5120/32)*17*16;
            alignas(64) uint8_t tile[2*plane];
            for (int first=r0/16*16; first<r1; first+=16) {
                qtest::group(blob,0,first/16,tile);
                qtest::group(blob,1,first/16,tile+plane);
                float* dst=ff[0]+first;
                mxfp4_512_gu_rows(tile,f.gu_row,plane,n,glu_of(f),act,nt,&dst,
                                  std::max(0,r0-first),std::min(16,r1-first));
            }
            return;
        }
"""
    + gu,
)
s = s.replace(
    down,
    """        if (qtest::compressed(blob)) {
            if (nt!=1 || n!=2304) std::abort();
            alignas(64) uint8_t tile[(2304/32)*17*16];
            for (int first=r0/16*16; first<r1; first+=16) {
                qtest::group(blob,2,first/16,tile);
                float* dst=out[0]+first;
                mxfp4_512_down_rows(tile,f.d_row,n,hq,nt,&dst,
                                    std::max(0,r0-first),std::min(16,r1-first));
            }
            return;
        }
"""
    + down,
)
src.write_text(f'#include "{Path(__file__).resolve().parent}/hook.hpp"\n' + s)
