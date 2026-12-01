"""Global shared-policy cut variants for binary uniform-weight max coverage only."""
from functools import lru_cache
import numpy as np
import solver_models as original

ReferenceOracle = original.Oracle


class FusedOracle(ReferenceOracle):
    """The primary min cut evaluates recourse; the secondary tie-break chooses the cut."""
    def fixed(self, i, cnt):
        return (cnt > 1) | ((cnt == 1) & (self.mult[i] * self.B >= self.m))

    def affine(self, i, side, fixed):
        w = self.w[i] * side
        return (int((self.b[i] * side).sum() + (w * fixed).sum()),
                self.A[:, i, :].astype(np.int32) @ (w * ~fixed).astype(np.int32))

    @lru_cache(maxsize=20)
    def information(self, p):
        cnt = self.A[list(p)].sum(axis=0, dtype=np.int16) if p else np.zeros_like(self.w)
        cap = self.b + self.w * (cnt > 0)
        fs = np.empty(self.n, dtype=int)
        cuts = []
        for i in range(self.n):
            fixed = self.fixed(i, cnt[i])
            core = self.m * self.b[i] + self.w[i] * np.where(fixed, self.m, self.B * self.mult[i])
            fs[i], cut = self.cut(cap[i], core)
            cuts.append(cut)
        return cnt, cap, fs, cuts

    def row(self, i, counts, cap, cut, pareto):
        assert pareto
        return self.affine(i, cut, self.fixed(i, counts))


def build(net, warm, variant):
    # Separate worker process per run. Original code stays unchanged on disk.
    if variant == "B8":
        eng = original.Engine(net, "B8", warm)
    else:
        assert variant in ("Fused", "Root")
        saved = original.Oracle
        try:
            original.Oracle = FusedOracle
            eng = original.Engine(net, "B8", warm)
        finally:
            original.Oracle = saved
    eng.extra_root = 0
    if variant == "Root":
        o = eng.o
        cnt, cap, _, wc = o.information(tuple(warm))
        # Shared core x_j=B/m. m * c_e(core) is integer.
        for i in range(o.n):
            fixed = o.mult[i] * o.B >= o.m
            c = o.m * o.b[i] + o.w[i] * np.minimum(o.m, o.B * o.mult[i])
            d, cut = o.cut(c)
            b, k = o.row(i, cnt[i], cap[i], wc[i], True)
            if d < o.m * b + o.B * int(k.sum()):
                rb, rk = o.affine(i, cut, fixed)
                assert o.m * rb + o.B * int(rk.sum()) == d
                eng.extra_root += eng.add([i], rb, rk)
    return eng
