"""
Core spiking neural network architecture: persistent fixed-weight binary ALU,
information-theoretic word/concept calibration (Miller-Madow MI & BROJA PID),
2-slot FIFO role working memory, MDL strategy switch, and recurrent E/I pool.
"""

import math
import re
from collections import Counter

import numpy as np
from brian2 import (
    Hz,
    Network,
    NeuronGroup,
    PoissonInput,
    SpikeGeneratorGroup,
    SpikeMonitor,
    Synapses,
    defaultclock,
    ms,
    network_operation,
    prefs,
    start_scope,
)

prefs.codegen.target = "numpy"
defaultclock.dt = 0.5 * ms


class SpikingALU:
    """
    Persistent Brian2 arithmetic unit compiled once at initialization.
    Supports unitary add/sub, 16x16 spiking AND-grid multiplication, and
    fixed 32-bit bit-weighted scaling banks for 0.5 and pi.
    """

    MUL_BITS = 16
    SCALE_BITS = 32

    def __init__(self):
        start_scope()
        n_grid = self.MUL_BITS * self.MUL_BITS

        self.acc = NeuronGroup(1, model="acc : 1\nscale_sgn : 1", method="exact", name="alu_acc")

        self.u_exc = SpikeGeneratorGroup(1, np.array([], dtype=int), np.array([]) * ms, name="alu_u_exc")
        self.u_inh = SpikeGeneratorGroup(1, np.array([], dtype=int), np.array([]) * ms, name="alu_u_inh")
        self.s_ue = Synapses(self.u_exc, self.acc, on_pre="acc_post += 1.0", name="alu_s_ue")
        self.s_ue.connect()
        self.s_ui = Synapses(self.u_inh, self.acc, on_pre="acc_post -= 1.0", name="alu_s_ui")
        self.s_ui.connect()

        self.in_a = SpikeGeneratorGroup(self.MUL_BITS, np.array([], dtype=int), np.array([]) * ms, name="alu_in_a")
        self.in_b = SpikeGeneratorGroup(self.MUL_BITS, np.array([], dtype=int), np.array([]) * ms, name="alu_in_b")
        self.in_neg = SpikeGeneratorGroup(1, np.array([], dtype=int), np.array([]) * ms, name="alu_in_neg")

        self.grid = NeuronGroup(
            n_grid,
            model="a_bit : 1\nv : 1\nsgn : 1",
            threshold="v >= 1.0",
            reset="v = 0.0",
            method="exact",
            name="alu_grid",
        )
        self.grid_mon = SpikeMonitor(self.grid, name="alu_grid_mon")

        self.s_neg_grid = Synapses(self.in_neg, self.grid, on_pre="sgn_post = -sgn_post", name="alu_s_ng")
        self.s_neg_grid.connect()
        self.s_neg_acc = Synapses(self.in_neg, self.acc, on_pre="scale_sgn_post = -scale_sgn_post", name="alu_s_na")
        self.s_neg_acc.connect()

        a_i = np.repeat(np.arange(self.MUL_BITS, dtype=int), self.MUL_BITS)
        b_i = np.tile(np.arange(self.MUL_BITS, dtype=int), self.MUL_BITS)
        g_j = np.arange(n_grid, dtype=int)

        self.s_a = Synapses(self.in_a, self.grid, on_pre="a_bit_post = 1.0", name="alu_s_a")
        self.s_a.connect(i=a_i, j=g_j)
        self.s_b = Synapses(self.in_b, self.grid, on_pre="v_post += a_bit_post", name="alu_s_b")
        self.s_b.connect(i=b_i, j=g_j)

        self.s_grid_acc = Synapses(
            self.grid, self.acc, model="w_pow : 1", on_pre="acc_post += w_pow * sgn_pre", name="alu_s_ga"
        )
        self.s_grid_acc.connect()
        self.s_grid_acc.w_pow = np.array([float(1 << (int(ia) + int(ib))) for ia, ib in zip(a_i, b_i)])

        self.in_half = SpikeGeneratorGroup(self.SCALE_BITS, np.array([], dtype=int), np.array([]) * ms, name="alu_in_half")
        self.s_half = Synapses(
            self.in_half, self.acc, model="w_pow : 1", on_pre="acc_post += w_pow * scale_sgn_post", name="alu_s_half"
        )
        self.s_half.connect()
        self.s_half.w_pow = np.array([0.5 * float(1 << k) for k in range(self.SCALE_BITS)])

        self.in_pi = SpikeGeneratorGroup(self.SCALE_BITS, np.array([], dtype=int), np.array([]) * ms, name="alu_in_pi")
        self.s_pi = Synapses(
            self.in_pi, self.acc, model="w_pow : 1", on_pre="acc_post += w_pow * scale_sgn_post", name="alu_s_pi"
        )
        self.s_pi.connect()
        self.s_pi.w_pow = np.array([math.pi * float(1 << k) for k in range(self.SCALE_BITS)])

        self.net = Network(
            self.acc, self.u_exc, self.u_inh, self.s_ue, self.s_ui,
            self.in_a, self.in_b, self.in_neg, self.grid, self.grid_mon,
            self.s_neg_grid, self.s_neg_acc, self.s_a, self.s_b, self.s_grid_acc,
            self.in_half, self.s_half, self.in_pi, self.s_pi,
        )

    def _clear_and_reset(self):
        empty_i, empty_t = np.array([], dtype=int), np.array([]) * ms
        for g in (self.u_exc, self.u_inh, self.in_a, self.in_b, self.in_neg, self.in_half, self.in_pi):
            g.set_spikes(empty_i, empty_t)
        self.acc.acc = 0.0
        self.acc.scale_sgn = 1.0
        self.grid.a_bit = 0.0
        self.grid.v = 0.0
        self.grid.sgn = 1.0

    def _run_unary(self, exc_times=None, inh_times=None):
        t0 = self.net.t
        self._clear_and_reset()
        exc_t = np.array(exc_times or [], dtype=float)
        inh_t = np.array(inh_times or [], dtype=float)
        if len(exc_t):
            self.u_exc.set_spikes(np.zeros(len(exc_t), dtype=int), exc_t * ms + t0)
        if len(inh_t):
            self.u_inh.set_spikes(np.zeros(len(inh_t), dtype=int), inh_t * ms + t0)
        all_t = np.concatenate([exc_t, inh_t]) if (len(exc_t) + len(inh_t)) else np.array([0.0])
        self.net.run((float(np.max(all_t)) + 2.0) * ms)
        return float(self.acc.acc[0])

    def count(self, n):
        n = int(round(n))
        if n >= 0:
            return self._run_unary(exc_times=[1.0 + 0.5 * i for i in range(n)])
        return self._run_unary(inh_times=[1.0 + 0.5 * i for i in range(-n)])

    def add(self, a, b):
        exc, inh, t_cur = [], [], 1.0
        for v_op in (int(round(a)), int(round(b))):
            target = exc if v_op >= 0 else inh
            for _ in range(abs(v_op)):
                target.append(t_cur)
                t_cur += 0.5
        return self._run_unary(exc_times=exc, inh_times=inh)

    def sub(self, a, b):
        return self.add(a, -int(round(b)))

    def mul(self, a, b, return_spikes=False):
        a_int, b_int = int(round(a)), int(round(b))
        a_mag, b_mag = abs(a_int), abs(b_int)
        if a_mag >= (1 << self.MUL_BITS) or b_mag >= (1 << self.MUL_BITS):
            raise ValueError(f"SpikingALU.mul operands ({a_int}, {b_int}) exceed {self.MUL_BITS}-bit range.")

        t0 = self.net.t
        self._clear_and_reset()
        if a_mag == 0 or b_mag == 0:
            return (0.0, 0) if return_spikes else 0.0

        neg_t = []
        if a_int < 0:
            neg_t.append(0.5)
        if b_int < 0:
            neg_t.append(1.0)
        if neg_t:
            self.in_neg.set_spikes(np.zeros(len(neg_t), dtype=int), np.array(neg_t) * ms + t0)

        a_bits = [k for k in range(self.MUL_BITS) if (a_mag >> k) & 1]
        b_bits = [k for k in range(self.MUL_BITS) if (b_mag >> k) & 1]
        self.in_a.set_spikes(np.array(a_bits, dtype=int), np.full(len(a_bits), 1.5) * ms + t0)
        self.in_b.set_spikes(np.array(b_bits, dtype=int), np.full(len(b_bits), 3.0) * ms + t0)

        prev_g = int(self.grid_mon.num_spikes)
        self.net.run(6.0 * ms)
        grid_spk = int(self.grid_mon.num_spikes) - prev_g
        val = float(self.acc.acc[0])
        return (val, grid_spk) if return_spikes else val

    def scale_by_constant(self, value, constant_name):
        """Scale an integer value using the fixed 'half' or 'pi' weight bank."""
        n = int(round(value))
        mag = abs(n)
        if mag == 0:
            return 0.0
        if mag >= (1 << self.SCALE_BITS):
            raise ValueError(f"SpikingALU scale operand {n} exceeds {self.SCALE_BITS}-bit range.")

        t0 = self.net.t
        self._clear_and_reset()
        if n < 0:
            self.in_neg.set_spikes(np.array([0], dtype=int), np.array([0.5]) * ms + t0)

        bits = [k for k in range(self.SCALE_BITS) if (mag >> k) & 1]
        times = np.array([1.5 + 0.5 * idx for idx in range(len(bits))]) * ms + t0
        if constant_name == "half":
            self.in_half.set_spikes(np.array(bits, dtype=int), times)
        elif constant_name == "pi":
            self.in_pi.set_spikes(np.array(bits, dtype=int), times)
        else:
            raise ValueError(f"Unknown fixed constant bank {constant_name!r}; expected 'half' or 'pi'.")

        run_ms = 1.5 + 0.5 * len(bits) + 2.5
        self.net.run(run_ms * ms)
        return float(self.acc.acc[0])


COMPOSITE_TOOLS = ["area_rect", "perim_rect", "area_circ", "perim_circ", "area_trap", "perim_trap"]
PRIMITIVES = ["add", "sub", "mul"]
ALL_OPERATORS = COMPOSITE_TOOLS + [f"direct_{p}" for p in PRIMITIVES]

ROLES = ["length", "width", "radius", "top", "bottom", "height", "leg", "minuend", "subtrahend", "operand"]
ROLE_TO_IDX = {r: i for i, r in enumerate(ROLES)}
N_REGS = len(ROLES) + 2  # 0..9: named roles, 10..11: positional op0 / op1
OP0_REG, OP1_REG = len(ROLES), len(ROLES) + 1

GEOM_ROLE_WORDS = {"length", "width", "radius", "top", "bottom", "base", "height", "leg", "slant"}
STOPWORDS = {
    "a", "an", "the", "of", "and", "with", "in", "this", "is", "are", "whose", "which",
    "to", "for", "please", "given", "here", "problem", "there", "i", "them", "on", "at", "by",
}
# Copula verbs ("are", "have") are excluded so missing minuends fall back to op0 cleanly.
ROLE_CUES = {
    "length": "length", "long": "length", "width": "width", "wide": "width", "radius": "radius",
    "top": "top", "bottom": "bottom", "base": "bottom", "height": "height",
    "leg": "leg", "slant": "leg",
    "from": "minuend", "start": "minuend",
    "subtract": "subtrahend", "eat": "subtrahend", "give": "subtrahend",
    "minus": "subtrahend", "remove": "subtrahend", "lose": "subtrahend",
}
TYPO_MAP = {"lenght": "length", "widht": "width", "trapazoid": "trapezoid"}

# op_name -> (regA_wires, regB_wires, mode [0=acc, 1=mul, 2=mdl], constant_bank)
TOOL_MICROCIRCUIT_MAP = {
    "area_rect":   ([(ROLE_TO_IDX["length"], 1)], [(ROLE_TO_IDX["width"], 1)], 2, None),
    "perim_rect":  ([(ROLE_TO_IDX["length"], 2), (ROLE_TO_IDX["width"], 2)], [], 0, None),
    "area_circ":   ([(ROLE_TO_IDX["radius"], 1)], [(ROLE_TO_IDX["radius"], 1)], 1, "pi"),
    "perim_circ":  ([(ROLE_TO_IDX["radius"], 2)], [], 0, "pi"),
    "area_trap":   ([(ROLE_TO_IDX["top"], 1), (ROLE_TO_IDX["bottom"], 1)], [(ROLE_TO_IDX["height"], 1)], 1, "half"),
    "perim_trap":  ([(ROLE_TO_IDX["top"], 1), (ROLE_TO_IDX["bottom"], 1), (ROLE_TO_IDX["leg"], 2)], [], 0, None),
    "direct_add":  ([(OP0_REG, 1), (OP1_REG, 1)], [], 0, None),
    "direct_sub":  ([(ROLE_TO_IDX["minuend"], 1), (ROLE_TO_IDX["subtrahend"], -1)], [], 0, None),
    "direct_mul":  ([(OP0_REG, 1)], [(OP1_REG, 1)], 1, None),
}


def tokenize(text):
    return [TYPO_MAP.get(t, t) for t in re.findall(r"[a-z]+|\d+", text.lower())]


def build_training_datasets(n_per_class=30, seed=42):
    rng = np.random.default_rng(seed)
    openers = ["find the", "calculate the", "compute the", "determine the", "what is the"]
    fillers = ["please", "given", "for this", "in this problem", "here"]
    comp = {t: [] for t in COMPOSITE_TOOLS}
    for k in range(n_per_class):
        op, fl = openers[k % len(openers)], fillers[int(rng.integers(0, len(fillers)))]
        L, W, r = (int(rng.integers(2, 12)) for _ in range(3))
        top, bot, h, leg = (
            int(rng.integers(2, 10)),
            int(rng.integers(4, 14)),
            int(rng.integers(2, 10)),
            int(rng.integers(2, 10)),
        )
        if k % 2 == 0:
            rect = f"with length {L} and width {W}"
            ta = f"with top {top} bottom {bot} and height {h}"
            tp = f"with top {top} bottom {bot} and leg {leg}"
        else:
            rect = f"with width {W} and length {L}"
            ta = f"with height {h} bottom {bot} and top {top}"
            tp = f"with leg {leg} top {top} and bottom {bot}"
        comp["area_rect"].append((f"{fl} {op} area of a rectangle {rect}", "area_rect"))
        comp["perim_rect"].append((f"{fl} {op} perimeter of a rectangle {rect}", "perim_rect"))
        comp["area_circ"].append((f"{fl} {op} area of a circle with radius {r}", "area_circ"))
        comp["perim_circ"].append((f"{fl} {op} perimeter of a circle with radius {r}", "perim_circ"))
        comp["area_trap"].append((f"{fl} {op} area of a trapezoid {ta}", "area_trap"))
        comp["perim_trap"].append((f"{fl} {op} perimeter of a trapezoid {tp}", "perim_trap"))
    composite_data = [comp[t][k] for k in range(n_per_class) for t in COMPOSITE_TOOLS]

    # Keep composite openers out of primitive templates to avoid spurious word-MI leakage.
    prim = {p: [] for p in PRIMITIVES}
    for k in range(n_per_class):
        fl = fillers[int(rng.integers(0, len(fillers)))]
        a, b = int(rng.integers(5, 20)), int(rng.integers(1, 9))
        adds = [
            f"{fl} i have {a} apple and buy {b} more",
            f"{fl} total of {a} plus {b}",
            f"{fl} there are {a} apple and get {b} more",
        ]
        subs = [
            f"{fl} there are {a} apple and i eat {b} of them",
            f"{fl} subtract {b} from {a}",
            f"{fl} start with {a} and remove {b}",
            f"{fl} {a} minus {b}",
            f"{fl} i have {a} apple and lose {b}",
        ]
        muls = [
            f"{fl} there are {a} boxes with {b} apple each",
            f"{fl} buy {a} packs times {b} apple",
            f"{fl} {a} times {b} each",
        ]
        prim["add"].append((adds[k % len(adds)], "add"))
        prim["sub"].append((subs[k % len(subs)], "sub"))
        prim["mul"].append((muls[k % len(muls)], "mul"))
    primitive_data = [prim[p][k] for k in range(n_per_class) for p in PRIMITIVES]
    return composite_data, primitive_data


def entropy_mm(counts, bias_corrected=True):
    n = sum(counts.values())
    if n == 0:
        return 0.0
    nz = [c for c in counts.values() if c > 0]
    h = -sum((c / n) * math.log2(c / n) for c in nz)
    if bias_corrected:
        h += (len(nz) - 1) / (2.0 * n * math.log(2.0))
    return h


def mi_discrete(x, y, bias_corrected=True):
    n = len(y)
    if n == 0:
        return 0.0
    h_y = entropy_mm(Counter(y.tolist()), bias_corrected)
    h_cond = 0.0
    for xv in set(x.tolist()):
        m = x == xv
        h_cond += (m.sum() / n) * entropy_mm(Counter(y[m].tolist()), bias_corrected)
    return max(h_y - h_cond, 0.0)


def compute_spike_presence_mi(X_spk, Y_spk, vocab, n_perm=200, seed=0):
    rng = np.random.default_rng(seed)
    mi_sig, mi_raw = {}, {}
    for idx, w in enumerate(vocab):
        x = X_spk[:, idx]
        obs = mi_discrete(x, Y_spk)
        mi_raw[w] = obs
        if obs == 0.0 or x.sum() in (0, len(x)):
            mi_sig[w] = 0.0
            continue
        null = [mi_discrete(x, rng.permutation(Y_spk)) for _ in range(n_perm)]
        mi_sig[w] = obs if obs > float(np.percentile(null, 95)) else 0.0
    return mi_sig, mi_raw


def compute_pid_broja(x1, x2, y):
    """Exact 2-source binary BROJA partial information decomposition."""
    x1 = np.asarray(x1, dtype=int)
    x2 = np.asarray(x2, dtype=int)
    y = np.asarray(y, dtype=int)
    if len(y) == 0:
        return {"joint": 0.0, "redundancy": 0.0, "unique1": 0.0, "unique2": 0.0, "synergy": 0.0}

    def mi_joint(pxxy):
        py = pxxy.sum(axis=(0, 1), keepdims=True)
        px = pxxy.sum(axis=2, keepdims=True)
        nz = pxxy > 1e-15
        return float(np.sum(pxxy[nz] * np.log2(pxxy[nz] / (px * py + 1e-30)[nz])))

    def mi_marg(pxy):
        px = pxy.sum(axis=1, keepdims=True)
        py_ = pxy.sum(axis=0, keepdims=True)
        nz = pxy > 1e-15
        return float(np.sum(pxy[nz] * np.log2(pxy[nz] / (px * py_ + 1e-30)[nz])))

    P = np.zeros((2, 2, 2), dtype=float)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                P[a, b, c] = np.mean((x1 == a) & (x2 == b) & (y == c))

    py = P.sum(axis=(0, 1))
    px1y = P.sum(axis=1)
    px2y = P.sum(axis=0)
    joint_p = mi_joint(P)
    mi1 = mi_marg(px1y)
    mi2 = mi_marg(px2y)

    bounds = [
        (max(0.0, px1y[1, c] + px2y[1, c] - py[c]),
         min(px1y[1, c], px2y[1, c]), px1y[1, c], px2y[1, c], py[c])
        for c in (0, 1)
    ]

    def make_Q(q0, q1):
        Q = np.zeros((2, 2, 2), dtype=float)
        for c, q in ((0, q0), (1, q1)):
            _, _, a1, b1, pc = bounds[c]
            Q[1, 1, c] = q
            Q[1, 0, c] = max(0.0, a1 - q)
            Q[0, 1, c] = max(0.0, b1 - q)
            Q[0, 0, c] = max(0.0, pc - a1 - b1 + q)
        return Q

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    q0 = 0.5 * (bounds[0][0] + bounds[0][1])
    q1 = 0.5 * (bounds[1][0] + bounds[1][1])
    for _ in range(10):
        for idx_q in (0, 1):
            lo, hi = bounds[idx_q][0], bounds[idx_q][1]
            if hi - lo > 1e-12:
                ef = (lambda q: mi_joint(make_Q(q, q1))) if idx_q == 0 else (lambda q: mi_joint(make_Q(q0, q)))
                c1, c2 = hi - phi * (hi - lo), lo + phi * (hi - lo)
                f1, f2 = ef(c1), ef(c2)
                for _ in range(20):
                    if f1 < f2:
                        hi, c2, f2 = c2, c1, f1
                        c1 = hi - phi * (hi - lo)
                        f1 = ef(c1)
                    else:
                        lo, c1, f1 = c1, c2, f2
                        c2 = lo + phi * (hi - lo)
                        f2 = ef(c2)
                if idx_q == 0:
                    q0 = 0.5 * (lo + hi)
                else:
                    q1 = 0.5 * (lo + hi)

    ui1_red = mi_joint(make_Q(q0, q1))
    red = max(0.0, mi1 + mi2 - ui1_red)
    return {
        "joint": joint_p,
        "redundancy": red,
        "unique1": max(0.0, mi1 - red),
        "unique2": max(0.0, mi2 - red),
        "synergy": max(0.0, joint_p - ui1_red),
    }


def mr_branching_estimator(spike_times_ms, dt_bin=4.0, k_max=50):
    """Multistep regression branching ratio estimator over [0.0, 0.996]."""
    if len(spike_times_ms) < 5:
        return 0.0, dt_bin, np.zeros(k_max), 0.0
    T = float(np.max(spike_times_ms)) + dt_bin
    a, _ = np.histogram(spike_times_ms, bins=np.arange(0.0, T + dt_bin, dt_bin))
    a = a.astype(float)
    r_k = np.zeros(k_max)
    for k in range(1, k_max + 1):
        if len(a) <= k + 2:
            break
        x, y = a[:-k], a[k:]
        vx = np.var(x)
        r_k[k - 1] = np.mean((x - x.mean()) * (y - y.mean())) / vx if vx > 1e-12 else 0.0

    # Guard against finite-sample white-noise fluctuations fitting spurious long tails.
    noise_floor = max(0.015, 2.0 / math.sqrt(max(1, len(a))))
    if r_k[0] <= noise_floor or (r_k[0] <= 1.5 * noise_floor and r_k[1] <= noise_floor):
        return 0.0, dt_bin, r_k, 0.0

    ks = np.arange(1, k_max + 1)
    ms_grid = np.linspace(0.0, 0.996, 500)
    best_err, best_m, best_b = 1e18, 0.0, 0.0
    for m in ms_grid:
        mk = (m ** ks) if m > 0.0 else np.zeros_like(ks, dtype=float)
        denom = float(np.dot(mk, mk))
        if denom < 1e-12:
            continue
        b = max(0.0, float(np.dot(mk, r_k) / denom))
        err = float(np.mean((r_k - b * mk) ** 2))
        if err < best_err:
            best_err, best_m, best_b = err, float(m), b
    tau_ms = -dt_bin / math.log(best_m) if 0.0 < best_m < 1.0 else dt_bin
    return best_m, tau_ms, r_k, best_b


def compute_avalanche_stats(spike_times_ms, bin_sizes=(2.0, 4.0, 8.0, 16.0)):
    if len(spike_times_ms) < 2:
        return {bs: {"n_avalanches": 0, "mean_size": 0.0, "max_size": 0, "f_s1": 0.0} for bs in bin_sizes}
    T = float(np.max(spike_times_ms)) + max(bin_sizes)
    out = {}
    for bs in bin_sizes:
        counts, _ = np.histogram(spike_times_ms, bins=np.arange(0.0, T + bs, bs))
        sizes, cur = [], 0
        for val_c in counts:
            if val_c > 0:
                cur += int(val_c)
            elif cur > 0:
                sizes.append(cur)
                cur = 0
        if cur > 0:
            sizes.append(cur)
        if sizes:
            s_arr = np.array(sizes)
            out[bs] = {
                "n_avalanches": len(sizes),
                "mean_size": float(np.mean(s_arr)),
                "max_size": int(np.max(s_arr)),
                "f_s1": float(np.mean(s_arr == 1)),
            }
        else:
            out[bs] = {"n_avalanches": 0, "mean_size": 0.0, "max_size": 0, "f_s1": 0.0}
    return out


def compute_history_dependence(spike_times_ms, dt_bin=5.0, n_shuf=200, pct=99.0, seed=0):
    if len(spike_times_ms) < 20:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    T = float(np.max(spike_times_ms)) + dt_bin
    pop = (np.histogram(spike_times_ms, bins=np.arange(0.0, T + dt_bin, dt_bin))[0] > 0).astype(int)
    p1 = float(np.mean(pop))
    if p1 <= 1e-6 or p1 >= 1.0 - 1e-6:
        return 0.0, 0.0
    H0 = -(p1 * math.log2(p1) + (1.0 - p1) * math.log2(1.0 - p1))

    lag_bins = [1, 2, 4, 8, 16]
    sig_mi = []
    for k in lag_bins:
        if len(pop) <= k + 10:
            continue
        past, cur = pop[:-k], pop[k:]
        obs = mi_discrete(past, cur, bias_corrected=False)
        null = [mi_discrete(rng.permutation(past), cur, bias_corrected=False) for _ in range(n_shuf)]
        thresh = float(np.percentile(null, pct))
        excess = max(0.0, obs - float(np.mean(null))) if obs > thresh else 0.0
        sig_mi.append((k * dt_bin, excess / H0))

    max_b = 15
    if len(pop) > max_b + 20:
        cur = pop[max_b:]
        b0 = pop[max_b - 1:-1]
        # Contiguous compressed past windows for lags 2..4 and 5..10.
        b1 = (np.convolve(pop, np.ones(3, dtype=int), mode="full")[max_b - 2:len(pop) - 2] > 0).astype(int)
        b2 = (np.convolve(pop, np.ones(6, dtype=int), mode="full")[max_b - 5:len(pop) - 5] > 0).astype(int)
        past_code = b0 + 2 * b1 + 4 * b2
        obs_tot = mi_discrete(past_code, cur, bias_corrected=False)
        null_tot = [mi_discrete(rng.permutation(past_code), cur, bias_corrected=False) for _ in range(n_shuf)]
        R_tot = max(0.0, min(1.0, (obs_tot - float(np.mean(null_tot))) / H0)) if obs_tot > float(np.percentile(null_tot, pct)) else 0.0
    else:
        R_tot = 0.0

    w_arr = np.array([val_w for _, val_w in sig_mi])
    l_arr = np.array([val_t for val_t, _ in sig_mi])
    tau_R = float(np.sum(l_arr * w_arr) / np.sum(w_arr)) if (R_tot > 0.0 and np.sum(w_arr) > 1e-12) else 0.0
    return float(R_tot), tau_R


class RecurrentReservoir:
    """N=100 (80 E + 20 I) recurrent LIF cortical dynamical pool."""

    def __init__(self, n_exc=80, n_inh=20, seed=7):
        self.n_exc = n_exc
        self.n_inh = n_inh
        self.n_tot = n_exc + n_inh
        self.seed = seed

    def _run_pool(self, w_ee, p_rate, stim_pairs, n_trials=160, base_ms=20000.0):
        start_scope()
        np.random.seed(self.seed)
        G = NeuronGroup(
            self.n_tot,
            """dv/dt = (-(v - v_bg) + I_e - I_i) / (10*ms) : 1 (unless refractory)
               dI_e/dt = -I_e / (35*ms) : 1
               dI_i/dt = -I_i / (40*ms) : 1
               v_bg : 1""",
            threshold="v >= 1.0",
            reset="v = 0",
            refractory=2 * ms,
            method="exact",
        )
        G.v_bg = np.random.default_rng(self.seed).uniform(0.40, 0.93, size=self.n_tot)
        G.v = G.v_bg * 0.8
        E, I = G[:self.n_exc], G[self.n_exc:]
        # Weight 1.15 ensures single Poisson kicks stay supra-threshold at dt = 0.5 ms.
        P = PoissonInput(G, "v", N=1, rate=p_rate * Hz, weight=1.15)
        S_ee = Synapses(E, E, "w:1", on_pre="I_e_post += w")
        S_ee.connect(condition="i != j", p=0.22)
        S_ee.w = w_ee
        S_ei = Synapses(E, I, "w:1", on_pre="I_e_post += w")
        S_ei.connect(p=0.22)
        S_ei.w = w_ee * 0.80
        S_ie = Synapses(I, E, "w:1", on_pre="I_i_post += w")
        S_ie.connect(p=0.25)
        S_ie.w = w_ee * 3.00

        stim = SpikeGeneratorGroup(2, np.array([], dtype=int), np.array([]) * ms)
        s_in0 = Synapses(stim, E[:24], on_pre="v_post += 1.15")
        s_in0.connect(condition="i == 0")
        s_in1 = Synapses(stim, E[24:48], on_pre="v_post += 1.15")
        s_in1.connect(condition="i == 1")
        st_i, st_t = [], []
        for k, (x1_on, x2_on) in enumerate(stim_pairs):
            tb = base_ms + k * 110.0
            if x1_on:
                for dt_s in (0.0, 2.5, 5.0):
                    st_i.append(0)
                    st_t.append(tb + dt_s)
            if x2_on:
                for dt_s in (25.0, 27.5, 30.0):
                    st_i.append(1)
                    st_t.append(tb + dt_s)
        stim.set_spikes(np.array(st_i, dtype=int), np.array(st_t) * ms)

        M = SpikeMonitor(G)
        Network(G, P, S_ee, S_ei, S_ie, stim, s_in0, s_in1, M).run((base_ms + n_trials * 110.0) * ms)
        return np.array(M.t / ms), np.array(M.i)

    def benchmark_regimes(self, n_trials=160):
        rng_tr = np.random.default_rng(self.seed)
        tx1 = rng_tr.integers(0, 2, size=n_trials)
        tx2 = rng_tr.integers(0, 2, size=n_trials)
        ty_xor = tx1 ^ tx2
        ty_and = tx1 & tx2
        pairs = list(zip(tx1.tolist(), tx2.tolist()))

        results = {}
        base_ms = 20000.0
        rev_rate_hz = 0.70

        for label in ("reverberating", "ai_uncoupled"):
            if label == "reverberating":
                w_ee, p_rate = 0.074, 0.15
            else:
                w_ee, p_rate = 0.0, max(0.1, rev_rate_hz)

            all_t, all_i = self._run_pool(w_ee, p_rate, pairs, n_trials=n_trials, base_ms=base_ms)
            spont_mask = all_t < base_ms
            sp_t, sp_i = all_t[spont_mask], all_i[spont_mask]
            rate_hz = float(len(sp_t) / (self.n_tot * (base_ms / 1000.0)))
            if label == "reverberating":
                rev_rate_hz = rate_hz

            m_100, tau_100, r_k, _ = mr_branching_estimator(sp_t, dt_bin=4.0)
            rng_sub = np.random.default_rng(self.seed + 99)
            m_25, tau_25, _, _ = mr_branching_estimator(sp_t[np.isin(sp_i, rng_sub.choice(self.n_tot, 25, replace=False))])
            m_15, tau_15, _, _ = mr_branching_estimator(sp_t[np.isin(sp_i, rng_sub.choice(self.n_tot, 15, replace=False))])
            aval = compute_avalanche_stats(sp_t, bin_sizes=(2.0, 4.0, 8.0, 16.0))
            r_tot, tau_r = compute_history_dependence(sp_t, seed=self.seed)

            e_pre = np.array([
                int(np.sum(
                    (all_t >= base_ms + k * 110.0 + 15.0)
                    & (all_t < base_ms + k * 110.0 + 25.0)
                    & (all_i >= 48)
                    & (all_i < self.n_exc)
                ) > 0)
                for k in range(n_trials)
            ])
            pre_mi = mi_discrete(tx1, e_pre, bias_corrected=False)
            rng_n = np.random.default_rng(self.seed + 3)
            pre_null = [mi_discrete(rng_n.permutation(tx1), e_pre, bias_corrected=False) for _ in range(100)]
            pre_echo_sig = max(0.0, pre_mi - float(np.mean(pre_null))) if pre_mi > float(np.percentile(pre_null, 95)) else 0.0

            feat_raw = np.zeros((n_trials, 16), dtype=float)
            for k in range(n_trials):
                tb = base_ms + k * 110.0
                mask = (all_t >= tb + 27.0) & (all_t < tb + 55.0) & (all_i < self.n_exc)
                for ni in all_i[mask]:
                    feat_raw[k, int(ni) // 5] += 1.0
            feat = np.column_stack([feat_raw, (feat_raw >= 1).astype(float), np.ones(n_trials)])
            n_tr = 100

            W_xor = np.linalg.solve(
                feat[:n_tr].T @ feat[:n_tr] + 2.0 * np.eye(feat.shape[1]),
                feat[:n_tr].T @ (ty_xor[:n_tr] * 2.0 - 1.0),
            )
            xor_acc = float(np.mean((feat[n_tr:] @ W_xor > 0).astype(int) == ty_xor[n_tr:]))

            W_and = np.linalg.solve(
                feat[:n_tr].T @ feat[:n_tr] + 2.0 * np.eye(feat.shape[1]),
                feat[:n_tr].T @ (ty_and[:n_tr] * 2.0 - 1.0),
            )
            and_acc = float(np.mean((feat[n_tr:] @ W_and > 0).astype(int) == ty_and[n_tr:]))

            results[label] = {
                "rate_hz": rate_hz,
                "m_100": m_100, "tau_100": tau_100,
                "m_25": m_25, "tau_25": tau_25,
                "m_15": m_15, "tau_15": tau_15,
                "r1_4": [round(float(val_r), 3) for val_r in r_k[:4]],
                "avalanches": aval,
                "R_tot": r_tot, "tau_R": tau_r,
                "pre_echo_mi": pre_echo_sig,
                "delayed_xor_acc": xor_acc,
                "delayed_and_acc": and_acc,
            }
        return results


class InfoTheorySNN:
    """
    Hybrid spiking task solver: MI-gated word filter, competitive STDP concept
    recruitment, R-STDP tool mapping, 2-slot role working memory, MDL switch, and ALU.
    """

    def __init__(self, composite_data, primitive_data, seed=12):
        self.composite_data, self.primitive_data = composite_data, primitive_data
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.alu = SpikingALU()

        texts = [s for s, _ in composite_data + primitive_data]
        self.vocab = sorted({
            t for s in texts for t in tokenize(s)
            if not t.isdigit() and t not in GEOM_ROLE_WORDS and t not in STOPWORDS
        })
        self.word_to_idx = {w: i for i, w in enumerate(self.vocab)}
        self.n_words = len(self.vocab)

        self.n_concept = 10
        self.W_MAX_C, self.V_TH_C = 0.58, 0.90
        self.ep_ms = 110.0

        self.mi_comp, self.mi_comp_raw = {}, {}
        self.mi_prim, self.mi_prim_raw = {}, {}
        self.gain_comp = np.zeros(self.n_words)
        self.gain_prim = np.zeros(self.n_words)
        self.gain_any = np.zeros(self.n_words)

        self.w_wc = None
        self.mask_wc = None
        self.w_ct = None
        self.pid_gate_ct = None
        self.w_wp = None

        self.used_concepts = set()
        self.concept_tool = {}
        self.concept_mi = np.zeros(self.n_concept)
        self.concept_synergy = np.zeros(self.n_concept)
        self.concept_redundancy = np.zeros(self.n_concept)
        self.y_comp_spikes = None
        self.y_prim_spikes = None

    def _encode_sensory_stream(self, text, t_offset=0.0):
        tokens = tokenize(text)
        cue_idx, cue_t = [], []
        num_t, done_t = [], []
        oov_t = []
        t_cur = 2.0
        for tok in tokens:
            if tok in ROLE_CUES:
                cue_idx.append(ROLE_TO_IDX[ROLE_CUES[tok]])
                cue_t.append(t_offset + t_cur)
                t_cur += 2.0
            elif tok.isdigit():
                val = int(tok)
                for _ in range(val):
                    num_t.append(t_offset + t_cur)
                    t_cur += 0.5
                done_t.append(t_offset + t_cur + 1.0)
                t_cur += 3.0
            elif tok not in self.word_to_idx and tok not in STOPWORDS and tok not in GEOM_ROLE_WORDS and tok not in ROLE_CUES:
                oov_t.append(t_offset + t_cur)
                t_cur += 1.0

        word_burst_t = max(35.0, t_cur + 5.0)
        words = list(dict.fromkeys(t for t in tokens if t in self.word_to_idx))
        word_idx, word_t = [], []
        oov_bursts = list(oov_t)
        for pulse in (word_burst_t, word_burst_t + 25.0, word_burst_t + 50.0):
            for w in words:
                word_idx.append(self.word_to_idx[w])
                word_t.append(t_offset + pulse)
            if oov_t:
                oov_bursts.append(t_offset + pulse - 1.0)
        oov_bursts = sorted(set(oov_bursts))
        sync_t = np.array([
            t_offset + word_burst_t,
            t_offset + word_burst_t + 25.0,
            t_offset + word_burst_t + 50.0,
        ], dtype=float)
        return (
            np.array(cue_idx, dtype=int), np.array(cue_t, dtype=float),
            np.array(num_t, dtype=float), np.array(done_t, dtype=float),
            np.array(word_idx, dtype=int), np.array(word_t, dtype=float),
            np.array(oov_bursts, dtype=float), sync_t, word_burst_t,
        )

    def _collect_spike_episodes(self, dataset, label_names):
        start_scope()
        n_ep = len(dataset)
        w_in = SpikeGeneratorGroup(self.n_words, [], [] * ms)
        t_in = SpikeGeneratorGroup(len(label_names), [], [] * ms)
        wf = NeuronGroup(
            self.n_words, "dv/dt=-v/(8*ms):1 (unless refractory)\nmi_gain:1",
            threshold="v>=1.0", reset="v=0", refractory=5 * ms, method="exact",
        )
        wf.mi_gain = 1.0
        tn = NeuronGroup(len(label_names), "dv/dt=-v/(8*ms):1", threshold="v>=1.0", reset="v=0", method="exact")
        s_wf = Synapses(w_in, wf, on_pre="v_post += 5.0*mi_gain_post")
        s_wf.connect(j="i")
        s_tn = Synapses(t_in, tn, on_pre="v_post += 2.0")
        s_tn.connect(j="i")
        f_mon, t_mon = SpikeMonitor(wf), SpikeMonitor(tn)

        wi, wt, ti, tt = [], [], [], []
        for ep, (txt, lbl) in enumerate(dataset):
            t0 = ep * self.ep_ms
            for w in dict.fromkeys(tok for tok in tokenize(txt) if tok in self.word_to_idx):
                wi.append(self.word_to_idx[w])
                wt.append(t0 + 25.0)
            ti.append(label_names.index(lbl))
            tt.append(t0 + 25.0)
        w_in.set_spikes(np.array(wi, dtype=int), np.array(wt) * ms)
        t_in.set_spikes(np.array(ti, dtype=int), np.array(tt) * ms)
        Network(w_in, t_in, wf, tn, s_wf, s_tn, f_mon, t_mon).run(n_ep * self.ep_ms * ms)

        X_spk = np.zeros((n_ep, self.n_words), dtype=int)
        for tv, iv in zip(np.array(f_mon.t / ms), np.array(f_mon.i)):
            ep = int(tv // self.ep_ms)
            if 0 <= ep < n_ep:
                X_spk[ep, int(iv)] = 1
        Y_spk = np.zeros(n_ep, dtype=int)
        for tv, iv in zip(np.array(t_mon.t / ms), np.array(t_mon.i)):
            ep = int(tv // self.ep_ms)
            if 0 <= ep < n_ep:
                Y_spk[ep] = int(iv)
        return X_spk, Y_spk

    def _train_phase1_concepts(self):
        start_scope()
        w_in = SpikeGeneratorGroup(self.n_words, [], [] * ms)
        chk_in = SpikeGeneratorGroup(1, [], [] * ms)
        rst_in = SpikeGeneratorGroup(1, [], [] * ms)

        wf = NeuronGroup(
            self.n_words, "dv/dt=-v/(8*ms):1 (unless refractory)\nmi_gain:1",
            threshold="v>=1.0", reset="v=0", refractory=5 * ms, method="exact",
        )
        wf.mi_gain = self.gain_any
        s_in_f = Synapses(w_in, wf, on_pre="v_post += 6.5*mi_gain_post")
        s_in_f.connect(j="i")

        nov = NeuronGroup(1, "dv/dt=-v/(20*ms):1 (unless refractory)",
                          threshold="v>=1.0", reset="v=0", refractory=5 * ms, method="exact")
        s_chk = Synapses(chk_in, nov, on_pre="v_post += 1.5")
        s_chk.connect()

        cn = NeuronGroup(
            self.n_concept,
            """
            dv/dt = (-v + I_syn) / (6*ms) : 1 (unless refractory)
            dI_syn/dt = -I_syn / (3*ms) : 1
            committed : 1
            recruiting : 1
            thresh_base : 1
            thresh_off : 1
            """,
            threshold=f"v >= {self.V_TH_C} + thresh_base + thresh_off",
            reset="v = 0; I_syn = 0; committed = 1.0",
            refractory=8 * ms,
            method="exact",
        )
        wta_c = Synapses(cn, cn, on_pre="v_post=0; I_syn_post=0")
        wta_c.connect(condition="i != j")
        s_cn_stoprec = Synapses(cn, cn, on_pre="thresh_base_post = 0.0; recruiting_post = 0.0", delay=0.5 * ms)
        s_cn_stoprec.connect()
        s_cn_nov = Synapses(cn, nov, on_pre="v_post = -5.0")
        s_cn_nov.connect()
        s_nov_cn = Synapses(
            nov, cn,
            on_pre="thresh_base_post = -0.60; recruiting_post = 1.0; thresh_off_post = committed_post; v_post = 0; I_syn_post = 0",
        )
        s_nov_cn.connect()

        syn_wc = Synapses(
            wf, cn,
            model="""w:1
                     mask:1
                     dxa/dt=-xa/(14*ms):1 (event-driven)
                     dxb/dt=-xb/(10*ms):1 (event-driven)""",
            on_pre=f"I_syn_post+=4.0*w; xa+=1.0; w=clip(w - (1.0 + 3.0*recruiting_post)*0.04*0.15*xb, 0.0, {self.W_MAX_C}*mask)",
            on_post=f"xb+=1.0; w=clip(w * ((1.0 - recruiting_post)*0.50 + int(xa > 0.05)*(1.0 - (1.0 - recruiting_post)*0.50)) + (1.0 + 3.0*recruiting_post)*0.12*xa, 0.0, {self.W_MAX_C}*mask)",
            method="exact",
        )
        syn_wc.connect()
        pre_i = np.array(syn_wc.i[:])
        self.mask_wc = (self.gain_comp[pre_i] > 0.25).astype(float)
        syn_wc.mask = self.mask_wc
        syn_wc.w = np.where(self.mask_wc > 0.5, 0.34, 0.0)
        syn_wc.delay = "j * 1.5 * ms"

        s_rst_c = Synapses(rst_in, cn, on_pre="v_post=0; I_syn_post=0; thresh_base_post=0.0; recruiting_post=0.0; thresh_off_post=0.0")
        s_rst_c.connect()
        s_rst_n = Synapses(rst_in, nov, on_pre="v_post=0")
        s_rst_n.connect()
        c_mon, f_mon = SpikeMonitor(cn), SpikeMonitor(wf)

        wi, wt, ci_list, ri_list = [], [], [], []
        ep_idx = 0
        for _ in range(2):
            for txt, _ in self.composite_data:
                t0 = ep_idx * self.ep_ms
                words = list(dict.fromkeys(tok for tok in tokenize(txt) if tok in self.word_to_idx))
                for pulse in (15.0, 45.0, 75.0):
                    for w in words:
                        wi.append(self.word_to_idx[w])
                        wt.append(t0 + pulse)
                ci_list.append(t0 + 36.0)
                ri_list.append(t0 + 102.0)
                ep_idx += 1

        w_in.set_spikes(np.array(wi, dtype=int), np.array(wt) * ms)
        chk_in.set_spikes(np.zeros(len(ci_list), dtype=int), np.array(ci_list) * ms)
        rst_in.set_spikes(np.zeros(len(ri_list), dtype=int), np.array(ri_list) * ms)

        Network(
            w_in, chk_in, rst_in, wf, nov, cn, s_in_f, s_chk, wta_c,
            s_cn_stoprec, s_cn_nov, s_nov_cn, syn_wc, s_rst_c, s_rst_n, c_mon, f_mon,
        ).run(ep_idx * self.ep_ms * ms)

        self.w_wc = np.array(syn_wc.w[:])
        n_ep = len(self.composite_data)
        acts = np.zeros((n_ep, self.n_concept), dtype=int)
        filt_ep = np.zeros((n_ep, self.n_words), dtype=int)
        t_eval = n_ep * self.ep_ms
        for tv, iv in zip(np.array(c_mon.t / ms), np.array(c_mon.i)):
            if tv >= t_eval:
                ep = int((tv - t_eval) // self.ep_ms)
                if 0 <= ep < n_ep:
                    acts[ep, int(iv)] = 1
        for tv, iv in zip(np.array(f_mon.t / ms), np.array(f_mon.i)):
            if tv >= t_eval:
                ep = int((tv - t_eval) // self.ep_ms)
                if 0 <= ep < n_ep:
                    filt_ep[ep, int(iv)] = 1

        self.used_concepts = {c for c in range(self.n_concept) if acts[:, c].sum() > 0}
        w_mat = np.zeros((self.n_concept, self.n_words))
        for k in range(len(syn_wc)):
            w_mat[int(syn_wc.j[k]), int(syn_wc.i[k])] = float(self.w_wc[k])
        return acts, filt_ep, w_mat

    def _train_phase2_tools(self):
        start_scope()
        n_ep = len(self.composite_data)
        n_epochs = 4
        w_in = SpikeGeneratorGroup(self.n_words, [], [] * ms)
        rst_in = SpikeGeneratorGroup(1, [], [] * ms)

        wf = NeuronGroup(
            self.n_words, "dv/dt=-v/(8*ms):1 (unless refractory)\nmi_gain:1",
            threshold="v>=1.0", reset="v=0", refractory=5 * ms, method="exact",
        )
        wf.mi_gain = self.gain_any
        s_in_f = Synapses(w_in, wf, on_pre="v_post+=6.5*mi_gain_post")
        s_in_f.connect(j="i")

        cn = NeuronGroup(
            self.n_concept,
            "dv/dt=(-v+I_syn)/(6*ms):1 (unless refractory)\ndI_syn/dt=-I_syn/(3*ms):1",
            threshold=f"v>={self.V_TH_C}", reset="v=0; I_syn=0", refractory=8 * ms, method="exact",
        )
        wta_c = Synapses(cn, cn, on_pre="v_post=0; I_syn_post=0")
        wta_c.connect(condition="i!=j")
        syn_wc = Synapses(wf, cn, "w:1", on_pre="I_syn_post+=4.0*w")
        syn_wc.connect()
        syn_wc.w = self.w_wc
        syn_wc.delay = "j * 1.5 * ms"

        tn = NeuronGroup(
            len(COMPOSITE_TOOLS), "dv/dt=-v/(30*ms):1 (unless refractory)\nspk_ep:1",
            threshold="v>=0.90", reset="v=0; spk_ep+=1.0", refractory=4 * ms, method="exact",
        )
        wta_t = Synapses(tn, tn, on_pre="v_post-=0.6")
        wta_t.connect(condition="i!=j")
        syn_ct = Synapses(
            cn, tn,
            model="""w:1
                     pid_gate:1
                     elig:1
                     pre_cnt:1
                     dxa/dt=-xa/(20*ms):1 (event-driven)
                     dxb/dt=-xb/(20*ms):1 (event-driven)""",
            on_pre="v_post+=w; xa+=1.0; pre_cnt+=1.0; elig-=0.2*xb*pid_gate",
            on_post="xb+=1.0; elig+=1.0*xa*pid_gate",
            method="exact",
        )
        syn_ct.connect()
        syn_ct.w = self.rng.uniform(0.20, 0.35, size=len(syn_ct))
        gate_vec = self.concept_mi + self.concept_synergy
        self.pid_gate_ct = gate_vec[np.array(syn_ct.i[:])]
        syn_ct.pid_gate = self.pid_gate_ct

        s_rst_c = Synapses(rst_in, cn, on_pre="v_post=0; I_syn_post=0")
        s_rst_c.connect()
        s_rst_t = Synapses(rst_in, tn, on_pre="v_post=0; spk_ep_post=0")
        s_rst_t.connect()

        ep_targets = [int(self.y_comp_spikes[k]) for k in range(n_ep)] * n_epochs
        post_ct = np.array(syn_ct.j[:])
        gate_ct = np.array(syn_ct.pid_gate[:])
        epoch_scores = [0] * n_epochs
        ep_counter = [-1]

        @network_operation(dt=100 * ms, when="end")
        def rstdp_phase2(t):
            if float(t / ms) < 50.0:
                return
            idx = ep_counter[0] + 1
            ep_counter[0] = idx
            if idx >= len(ep_targets):
                return
            t_idx = ep_targets[idx]
            ep_num = idx // n_ep
            t_cnt = np.array(tn.spk_ep[:])
            pred = int(np.argmax(t_cnt)) if t_cnt.sum() > 0 else int(np.argmax(tn.v[:]))
            w = np.array(syn_ct.w[:])
            elig = np.array(syn_ct.elig[:])
            pre_cnt = np.array(syn_ct.pre_cnt[:])

            if pred == t_idx and t_cnt[t_idx] > 0:
                epoch_scores[ep_num] += 1
                w[post_ct == pred] += 0.12 * elig[post_ct == pred]
                w[post_ct != t_idx] -= 0.04 * pre_cnt[post_ct != t_idx] * gate_ct[post_ct != t_idx]
            else:
                if t_cnt[pred] > 0:
                    w[post_ct == pred] -= 0.12 * elig[post_ct == pred]
                w[post_ct == t_idx] += 0.08 * pre_cnt[post_ct == t_idx] * gate_ct[post_ct == t_idx]
            syn_ct.w = np.clip(w, -0.8, 1.5)
            syn_ct.elig = 0.0
            syn_ct.pre_cnt = 0.0

        wi, wt, ri = [], [], []
        for ep in range(n_epochs * n_ep):
            t0 = ep * 100.0
            ri.append(t0 + 1.0)
            txt, _ = self.composite_data[ep % n_ep]
            for pulse in (15.0, 40.0, 65.0):
                for w in dict.fromkeys(tok for tok in tokenize(txt) if tok in self.word_to_idx):
                    wi.append(self.word_to_idx[w])
                    wt.append(t0 + pulse)

        w_in.set_spikes(np.array(wi, dtype=int), np.array(wt) * ms)
        rst_in.set_spikes(np.zeros(len(ri), dtype=int), np.array(ri) * ms)
        Network(
            w_in, rst_in, wf, cn, tn, s_in_f, wta_c, syn_wc, wta_t, syn_ct,
            s_rst_c, s_rst_t, rstdp_phase2,
        ).run((n_epochs * n_ep * 100.0 + 1.0) * ms)

        self.w_ct = np.array(syn_ct.w[:])
        for e in range(n_epochs):
            print(f"  epoch {e + 1}: {epoch_scores[e]}/{n_ep}")

    def _train_phase3_primitives(self):
        start_scope()
        n_ep = len(self.primitive_data)
        n_epochs = 6
        w_in = SpikeGeneratorGroup(self.n_words, [], [] * ms)
        rst_in = SpikeGeneratorGroup(1, [], [] * ms)

        wf = NeuronGroup(
            self.n_words, "dv/dt=-v/(8*ms):1 (unless refractory)\nmi_gain:1",
            threshold="v>=1.0", reset="v=0", refractory=5 * ms, method="exact",
        )
        wf.mi_gain = self.gain_any
        s_in_f = Synapses(w_in, wf, on_pre="v_post+=6.5*mi_gain_post")
        s_in_f.connect(j="i")

        pn = NeuronGroup(
            len(PRIMITIVES), "dv/dt=-v/(40*ms):1 (unless refractory)\nspk_ep:1",
            threshold="v>=1.0", reset="v=0; spk_ep+=1.0", refractory=4 * ms, method="exact",
        )
        wta_p = Synapses(pn, pn, on_pre="v_post=0")
        wta_p.connect(condition="i!=j")
        syn_wp = Synapses(
            wf, pn,
            model="""w:1
                     mi_p:1
                     elig:1
                     pre_cnt:1
                     dxa/dt=-xa/(20*ms):1 (event-driven)
                     dxb/dt=-xb/(20*ms):1 (event-driven)""",
            on_pre="v_post+=w; xa+=1.0; pre_cnt+=1.0; elig-=0.15*xb*mi_p",
            on_post="xb+=1.0; elig+=1.0*xa*mi_p",
            method="exact",
        )
        syn_wp.connect()
        pre_i = np.array(syn_wp.i[:])
        mi_norm = self.gain_prim[pre_i]
        syn_wp.mi_p = mi_norm
        syn_wp.w = np.where(mi_norm > 0.0, self.rng.uniform(0.12, 0.20, size=len(syn_wp)), 0.0)
        s_rst_p = Synapses(rst_in, pn, on_pre="v_post=0; spk_ep_post=0")
        s_rst_p.connect()

        ep_targets = [int(self.y_prim_spikes[k]) for k in range(n_ep)] * n_epochs
        post_wp = np.array(syn_wp.j[:])
        mi_wp = np.array(syn_wp.mi_p[:])
        epoch_scores = [0] * n_epochs
        ep_counter = [-1]

        @network_operation(dt=100 * ms, when="end")
        def rstdp_phase3(t):
            if float(t / ms) < 50.0:
                return
            idx = ep_counter[0] + 1
            ep_counter[0] = idx
            if idx >= len(ep_targets):
                return
            p_idx = ep_targets[idx]
            ep_num = idx // n_ep
            p_cnt = np.array(pn.spk_ep[:])
            pred = int(np.argmax(p_cnt)) if p_cnt.sum() > 0 else int(np.argmax(pn.v[:]))
            w = np.array(syn_wp.w[:])
            elig = np.array(syn_wp.elig[:])
            pre_cnt = np.array(syn_wp.pre_cnt[:])

            if pred == p_idx and p_cnt[p_idx] > 0:
                epoch_scores[ep_num] += 1
                w[post_wp == pred] += 0.16 * elig[post_wp == pred]
            else:
                if p_cnt[pred] > 0:
                    w[post_wp == pred] -= 0.16 * elig[post_wp == pred]
                w[post_wp == p_idx] += 0.24 * pre_cnt[post_wp == p_idx] * np.maximum(mi_wp[post_wp == p_idx], 0.0)
            syn_wp.w = np.clip(w, -0.5, 1.3)
            syn_wp.elig = 0.0
            syn_wp.pre_cnt = 0.0

        wi, wt, ri = [], [], []
        for ep in range(n_epochs * n_ep):
            t0 = ep * 100.0
            ri.append(t0 + 1.0)
            txt, _ = self.primitive_data[ep % n_ep]
            for pulse in (15.0, 40.0, 65.0):
                for w in dict.fromkeys(tok for tok in tokenize(txt) if tok in self.word_to_idx):
                    wi.append(self.word_to_idx[w])
                    wt.append(t0 + pulse)

        w_in.set_spikes(np.array(wi, dtype=int), np.array(wt) * ms)
        rst_in.set_spikes(np.zeros(len(ri), dtype=int), np.array(ri) * ms)
        Network(
            w_in, rst_in, wf, pn, s_in_f, wta_p, syn_wp, s_rst_p, rstdp_phase3,
        ).run((n_epochs * n_ep * 100.0 + 1.0) * ms)

        self.w_wp = np.array(syn_wp.w[:])
        for e in (0, 2, 5):
            print(f"  epoch {e + 1}: {epoch_scores[e]}/{n_ep}")

    def train(self):
        print("=== Phase 0: Word MI Calibration ===")
        X_c, Y_c = self._collect_spike_episodes(self.composite_data, COMPOSITE_TOOLS)
        X_p, Y_p = self._collect_spike_episodes(self.primitive_data, PRIMITIVES)
        self.y_comp_spikes, self.y_prim_spikes = Y_c, Y_p
        self.mi_comp, self.mi_comp_raw = compute_spike_presence_mi(X_c, Y_c, self.vocab, seed=self.seed)
        self.mi_prim, self.mi_prim_raw = compute_spike_presence_mi(X_p, Y_p, self.vocab, seed=self.seed + 1)
        max_c = max(self.mi_comp.values()) or 1.0
        max_p = max(self.mi_prim.values()) or 1.0
        self.gain_comp = np.array([self.mi_comp[w] / max_c for w in self.vocab])
        self.gain_prim = np.array([self.mi_prim[w] / max_p for w in self.vocab])
        self.gain_any = np.maximum(self.gain_comp, self.gain_prim)

        for w in ("find", "compute", "area", "perimeter", "rectangle", "circle", "trapezoid", "minus", "lose", "times"):
            if w in self.word_to_idx:
                print(f"  '{w:9s}' spk_MI_comp={self.mi_comp[w]:.3f}  spk_MI_prim={self.mi_prim[w]:.3f}  gain={self.gain_any[self.word_to_idx[w]]:.2f}")

        print("\n=== Phase 1: Concept Recruitment + BROJA PID ===")
        acts, filt_ep, w_mat = self._train_phase1_concepts()
        print(f"Learned pair nodes ({len(self.used_concepts)} active):")
        covered = set()
        for c in sorted(self.used_concepts):
            top = np.argsort(w_mat[c])[::-1][:3]
            active = [(self.vocab[i], round(w_mat[c, i], 2)) for i in top if w_mat[c, i] > 0.25]
            t_idx = int(np.bincount(Y_c[acts[:, c] == 1], minlength=len(COMPOSITE_TOOLS)).argmax())
            self.concept_tool[c] = t_idx
            self.concept_mi[c] = mi_discrete(acts[:, c], (Y_c == t_idx).astype(int))
            covered.add(t_idx)
            if len(active) >= 2:
                i1, i2 = self.word_to_idx[active[0][0]], self.word_to_idx[active[1][0]]
                pid = compute_pid_broja(filt_ep[:, i1], filt_ep[:, i2], (Y_c == t_idx).astype(int))
                self.concept_synergy[c] = pid["synergy"]
                self.concept_redundancy[c] = pid["redundancy"]
                conj = " & ".join(w for w, _ in active)
                print(f"  Node {c}: {{{conj}}} -> {COMPOSITE_TOOLS[t_idx]:10s} I(C;T)={self.concept_mi[c]:.3f} "
                      f"BROJA_Syn={pid['synergy']:.3f} BROJA_Red={pid['redundancy']:.3f}")
        print(f"  coverage: {len(covered)}/{len(COMPOSITE_TOOLS)} tools dedicated")
        assert len(covered) == len(COMPOSITE_TOOLS), "Concept layer failed 6/6 coverage"

        print("\n=== Phase 2: R-STDP (concept -> tool) ===")
        self._train_phase2_tools()

        print("\n=== Phase 3: R-STDP (word -> primitive) ===")
        self._train_phase3_primitives()

    def solve(self, problem_text):
        start_scope()
        (cue_i, cue_t, num_t, done_t, word_i, word_t,
         oov_t, sync_t, word_start) = self._encode_sensory_stream(problem_text)
        exec_start = word_start + 72.0

        cue_in = SpikeGeneratorGroup(len(ROLES), cue_i, cue_t * ms)
        num_in = SpikeGeneratorGroup(1, np.zeros(len(num_t), dtype=int), num_t * ms)
        done_in = SpikeGeneratorGroup(1, np.zeros(len(done_t), dtype=int), done_t * ms)
        w_in = SpikeGeneratorGroup(self.n_words, word_i, word_t * ms)
        oov_in = SpikeGeneratorGroup(1, np.zeros(len(oov_t), dtype=int), oov_t * ms)
        sync_clk = SpikeGeneratorGroup(1, np.zeros(len(sync_t), dtype=int), sync_t * ms)

        # Non-decaying 2-slot FIFO role registers; `filled` separates true 0 from missing values.
        role_regs = NeuronGroup(
            N_REGS,
            """wm0 : 1
               wm1 : 1
               wm_stage : 1
               q0_busy : 1
               q1_busy : 1
               q_stage : 1
               val : 1
               filled : 1""",
            method="exact",
        )
        role_regs.wm0[OP0_REG] = 10.0

        s_cue_wm = Synapses(
            cue_in, role_regs[:len(ROLES)],
            on_pre="wm0_post += int(q0_busy_post < 0.5); wm1_post += int(q0_busy_post >= 0.5) * int(q1_busy_post < 0.5)",
        )
        s_cue_wm.connect(j="i")
        s_cue_flag1 = Synapses(cue_in, role_regs[:len(ROLES)], on_pre="q1_busy_post = q0_busy_post", delay=0.5 * ms)
        s_cue_flag1.connect()
        s_cue_flag0 = Synapses(cue_in, role_regs[:len(ROLES)], on_pre="q0_busy_post = 1.0", delay=1.0 * ms)
        s_cue_flag0.connect()

        s_done_fill = Synapses(done_in, role_regs, on_pre="filled_post += int(wm0_post >= 0.35)")
        s_done_fill.connect()
        s_done_stage = Synapses(
            done_in, role_regs[:len(ROLES)],
            on_pre="wm_stage_post = wm1_post; q_stage_post = q1_busy_post", delay=0.5 * ms,
        )
        s_done_stage.connect()
        s_done_apply = Synapses(
            done_in, role_regs[:len(ROLES)],
            on_pre="wm0_post = wm_stage_post; wm1_post = 0.0; q0_busy_post = q_stage_post; q1_busy_post = 0.0",
            delay=1.0 * ms,
        )
        s_done_apply.connect()

        s_done_op0 = Synapses(done_in, role_regs[OP0_REG:OP0_REG + 1], on_pre="wm0_post = 0.0", delay=0.5 * ms)
        s_done_op0.connect()
        s_done_op1 = Synapses(
            done_in, role_regs[OP1_REG:OP1_REG + 1],
            on_pre="wm0_post = 10.0 * int(filled_post < 0.5)", delay=0.5 * ms,
        )
        s_done_op1.connect()
        s_num_all = Synapses(num_in, role_regs, on_pre="val_post += int(wm0_post >= 0.35)")
        s_num_all.connect()

        # Route OOV inhibition only onto role_bridge so unknown shapes don't infer known ones
        # while unknown object nouns still allow known operators.
        role_bridge = NeuronGroup(
            3, "dv/dt=-v/(8*ms):1 (unless refractory)\nmem:1",
            threshold="v>=1.0", reset="v=0", refractory=5 * ms, method="exact",
        )
        s_rb = Synapses(cue_in, role_bridge, "w:1", on_pre="mem_post += w")
        s_rb.connect(
            i=[ROLE_TO_IDX["length"], ROLE_TO_IDX["width"], ROLE_TO_IDX["radius"],
               ROLE_TO_IDX["top"], ROLE_TO_IDX["bottom"], ROLE_TO_IDX["height"]],
            j=[0, 0, 1, 2, 2, 1],
        )
        s_rb.w = [0.72, 0.72, 1.25, 0.72, 0.72, -2.0]
        s_oov_rb = Synapses(oov_in, role_bridge, on_pre="mem_post = -10.0; v_post = 0")
        s_oov_rb.connect()
        s_sync_rb = Synapses(sync_clk, role_bridge, on_pre="v_post += 1.5*int(mem_post >= 1.0)")
        s_sync_rb.connect()

        wf = NeuronGroup(
            self.n_words, "dv/dt=-v/(8*ms):1 (unless refractory)\nmi_gain:1",
            threshold="v>=1.0", reset="v=0", refractory=5 * ms, method="exact",
        )
        wf.mi_gain = self.gain_any
        filter_mon = SpikeMonitor(wf)
        s_in_f = Synapses(w_in, wf, on_pre="v_post += 6.5*mi_gain_post")
        s_in_f.connect(j="i")
        s_rb_f = Synapses(role_bridge, wf, on_pre="v_post += 3.5")
        s_rb_f.connect(
            i=[0, 1, 2],
            j=[self.word_to_idx["rectangle"], self.word_to_idx["circle"], self.word_to_idx["trapezoid"]],
        )

        cn = NeuronGroup(
            self.n_concept,
            "dv/dt=(-v+I_syn)/(6*ms):1 (unless refractory)\ndI_syn/dt=-I_syn/(3*ms):1",
            threshold=f"v>={self.V_TH_C}", reset="v=0; I_syn=0", refractory=8 * ms, method="exact",
        )
        concept_mon = SpikeMonitor(cn)
        wta_c = Synapses(cn, cn, on_pre="v_post=0; I_syn_post=0")
        wta_c.connect(condition="i!=j")
        syn_wc = Synapses(wf, cn, "w:1", on_pre="I_syn_post += 4.0*w")
        syn_wc.connect()
        syn_wc.w = self.w_wc
        syn_wc.delay = "j * 1.5 * ms"

        tn = NeuronGroup(
            len(COMPOSITE_TOOLS), "dv/dt=-v/(30*ms):1 (unless refractory)",
            threshold="v>=0.90", reset="v=0", refractory=4 * ms, method="exact",
        )
        tool_mon = SpikeMonitor(tn)
        wta_t = Synapses(tn, tn, on_pre="v_post-=0.6")
        wta_t.connect(condition="i!=j")
        syn_ct = Synapses(cn, tn, "w:1", on_pre="v_post += w")
        syn_ct.connect()
        syn_ct.w = self.w_ct

        pn = NeuronGroup(
            len(PRIMITIVES), "dv/dt=-v/(40*ms):1 (unless refractory)",
            threshold="v>=1.0", reset="v=0", refractory=4 * ms, method="exact",
        )
        prim_mon = SpikeMonitor(pn)
        wta_p = Synapses(pn, pn, on_pre="v_post=0")
        wta_p.connect(condition="i!=j")
        syn_wp = Synapses(wf, pn, "w:1", on_pre="v_post += w")
        syn_wp.connect()
        syn_wp.w = self.w_wp
        s_tn_no_prim = Synapses(tn, pn, on_pre="v_post = -10.0")
        s_tn_no_prim.connect()
        s_f_g_pn = Synapses(wf, pn, "inh_g:1", on_pre="v_post -= 10.0 * inh_g")
        s_f_g_pn.connect()
        s_f_g_pn.inh_g = (self.gain_comp[np.array(s_f_g_pn.i[:])] > 0.25).astype(float)

        op_bank = NeuronGroup(len(ALL_OPERATORS), "op_flag : 1", method="exact")
        s_tn_op = Synapses(tn, op_bank[:6], on_pre="op_flag_post = 1.0")
        s_tn_op.connect(j="i")
        s_pn_op = Synapses(pn, op_bank[6:9], on_pre="op_flag_post = 1.0", delay=0.5 * ms)
        s_pn_op.connect(j="i")

        Network(
            cue_in, num_in, done_in, w_in, oov_in, sync_clk, role_regs,
            s_cue_wm, s_cue_flag1, s_cue_flag0, s_done_fill, s_done_stage, s_done_apply,
            s_done_op0, s_done_op1, s_num_all,
            role_bridge, s_rb, s_oov_rb, s_sync_rb, wf, filter_mon, s_in_f, s_rb_f,
            cn, concept_mon, wta_c, syn_wc, tn, tool_mon, wta_t, syn_ct,
            pn, prim_mon, wta_p, s_tn_no_prim, s_f_g_pn, syn_wp,
            op_bank, s_tn_op, s_pn_op,
        ).run(exec_start * ms)

        passed = [self.vocab[i] for i in range(self.n_words) if filter_mon.count[i] > 0]
        reg_vals = np.array(role_regs.val[:], dtype=float)
        reg_filled = np.array(role_regs.filled[:], dtype=float) > 0.5
        bound_roles = {ROLES[r]: [int(round(reg_vals[r]))] for r in range(len(ROLES)) if reg_filled[r]}
        op_vals = [
            int(round(reg_vals[OP0_REG])) if reg_filled[OP0_REG] else None,
            int(round(reg_vals[OP1_REG])) if reg_filled[OP1_REG] else None,
        ]
        active_ops = np.flatnonzero(np.array(op_bank.op_flag[:]) > 0.5)

        if len(active_ops) == 0:
            spare = self.n_concept - len(self.used_concepts)
            return {
                "problem": problem_text, "bound_roles": bound_roles, "op_regs": op_vals,
                "filtered": passed, "tool": "unmapped_novel_pattern",
                "trace": f"no concept/tool matched ({spare} spare nodes available)",
                "answer": None, "novelty_detected": True,
            }

        t_counts = np.array(tool_mon.count[:])
        p_counts = np.array(prim_mon.count[:])
        op_idx = int(np.argmax(t_counts)) if t_counts.sum() > 0 else 6 + int(np.argmax(p_counts))
        op_name = ALL_OPERATORS[op_idx]

        regA_wires, regB_wires, exec_mode, scale_bank = TOOL_MICROCIRCUIT_MAP[op_name]
        if op_name == "direct_sub" and not reg_filled[ROLE_TO_IDX["minuend"]]:
            if reg_filled[OP0_REG] and reg_filled[OP1_REG]:
                regA_wires = [(OP0_REG, 1), (ROLE_TO_IDX["subtrahend"], -1)]

        for r_idx, _ in regA_wires + regB_wires:
            if not reg_filled[r_idx]:
                r_label = ROLES[r_idx] if r_idx < len(ROLES) else f"op{r_idx - len(ROLES)}"
                raise ValueError(
                    f"Tool '{op_name}' missing required operand '{r_label}' (decoded roles={bound_roles}, ops={op_vals})."
                )

        # Space drain spikes dynamically so log_bits updates never collide across multi-wire ops.
        n_wires_max = max(
            1,
            sum(abs(rep) for _, rep in regA_wires),
            sum(abs(rep) for _, rep in regB_wires),
        )
        step_ms = max(4.0, float(n_wires_max + 1))

        start_scope()
        src_regs = NeuronGroup(
            N_REGS, "rem : 1", threshold="rem >= 0.5", reset="rem -= 1.0",
            refractory=(step_ms - 0.5) * ms, method="exact",
        )
        src_regs.rem = reg_vals

        RegA = NeuronGroup(1, "mag : 1\nsgn : 1\nlog_bits : 1\ncnt : 1", method="exact")
        RegB = NeuronGroup(1, "mag : 1\nlog_bits : 1\ncnt : 1", method="exact")

        route_syns = []
        slot_a = 0
        for r_idx, rep in regA_wires:
            sgn_str = "+=" if rep > 0 else "-="
            for _ in range(abs(rep)):
                d_ms = slot_a * 1.0
                syn_a = Synapses(src_regs, RegA, on_pre=f"mag_post += 1.0; sgn_post {sgn_str} 1.0", delay=d_ms * ms)
                syn_a.connect(condition=f"i == {r_idx}")
                syn_b_log = Synapses(
                    src_regs, RegA,
                    on_pre="log_bits_post += log((cnt_post + 2.0)/(cnt_post + 1.0))/log(2.0)",
                    delay=d_ms * ms,
                )
                syn_b_log.connect(condition=f"i == {r_idx}")
                syn_b_cnt = Synapses(src_regs, RegA, on_pre="cnt_post += 1.0", delay=(d_ms + 0.5) * ms)
                syn_b_cnt.connect(condition=f"i == {r_idx}")
                route_syns += [syn_a, syn_b_log, syn_b_cnt]
                slot_a += 1

        slot_b = 0
        for r_idx, rep in regB_wires:
            for _ in range(abs(rep)):
                d_ms = slot_b * 1.0
                syn_b = Synapses(src_regs, RegB, on_pre="mag_post += 1.0", delay=d_ms * ms)
                syn_b.connect(condition=f"i == {r_idx}")
                syn_bl = Synapses(
                    src_regs, RegB,
                    on_pre="log_bits_post += log((cnt_post + 2.0)/(cnt_post + 1.0))/log(2.0)",
                    delay=d_ms * ms,
                )
                syn_bl.connect(condition=f"i == {r_idx}")
                syn_bc = Synapses(src_regs, RegB, on_pre="cnt_post += 1.0", delay=(d_ms + 0.5) * ms)
                syn_bc.connect(condition=f"i == {r_idx}")
                route_syns += [syn_b, syn_bl, syn_bc]
                slot_b += 1

        max_op = float(np.max(reg_vals)) if len(reg_vals) else 0.0
        load_ms = max(60.0, (max_op + 2.0) * (step_ms + 0.5) + 10.0)
        Network(src_regs, RegA, RegB, *route_syns).run(load_ms * ms)

        a_signed = int(round(RegA.sgn[0]))
        a_mag = abs(a_signed)
        b_mag = int(round(RegB.mag[0]))
        l_mul_bits_neural = 2.0 + float(RegA.log_bits[0]) + float(RegB.log_bits[0])

        extra_info = {}
        if exec_mode == 0:
            ans_val = self.alu.count(a_signed) if scale_bank is None else self.alu.scale_by_constant(a_signed, scale_bank)
            trace = f"[ACC] signed_sum={a_signed}, scale={scale_bank or '1'} -> {ans_val}"
        elif exec_mode == 1:
            prod, mul_alu_spk = self.alu.mul(a_signed, b_mag, return_spikes=True)
            ans_val = prod if scale_bank is None else self.alu.scale_by_constant(int(round(prod)), scale_bank)
            trace = f"[MUL ({mul_alu_spk} grid spk)] {a_signed} x {b_mag}, scale={scale_bank or '1'} -> {ans_val}"
        else:
            if a_mag == 0 or b_mag == 0:
                ans_val = self.alu.count(0)
                trace = "[MDL->ADD (0 unary spk)] = 0.0"
                extra_info["optimizer"] = {
                    "L_add_bits": 0.0, "L_mul_bits": l_mul_bits_neural,
                    "mdl_spikes": 0, "switch_spikes": 0,
                    "tool_spikes": {"add": 0, "mul": 0}, "alu_spikes": 0,
                    "chosen_tool": "add", "halted_early": False,
                }
            else:
                start_scope()
                rows_to_probe = min(b_mag, int(math.ceil((l_mul_bits_neural + 4.0) / max(a_mag, 1))))
                row_gap = max(30.0, min(a_mag, int(math.ceil(l_mul_bits_neural)) + 10) * 2.0 + 15.0)
                row_t = np.array([20.0 + row_gap * k for k in range(rows_to_probe)], dtype=float)
                row_clk = SpikeGeneratorGroup(1, np.zeros(len(row_t), dtype=int), row_t * ms)
                col_burst = NeuronGroup(
                    1, "a_cap : 1\nrem : 1\nhalted : 1",
                    threshold="rem >= 0.5", reset="rem -= 1.0",
                    refractory=1.0 * ms, method="exact",
                )
                col_burst.a_cap = float(a_mag)
                s_row_col = Synapses(row_clk, col_burst, on_pre="rem_post += a_cap_post * (1.0 - halted_post)")
                s_row_col.connect()

                mdl_mon_grp = NeuronGroup(
                    1,
                    """dv/dt = (-v + drive) / (12*ms) : 1 (unless refractory)
                       drive = 2.0 * int(cum_bits > mdl_mul_bits) : 1
                       cum_bits : 1
                       mdl_mul_bits : 1""",
                    threshold="v >= 1.0", reset="v = 0", refractory=25 * ms, method="euler",
                )
                mdl_mon_grp.mdl_mul_bits = l_mul_bits_neural
                mdl_mon = SpikeMonitor(mdl_mon_grp)
                s_col_mdl = Synapses(col_burst, mdl_mon_grp, on_pre="cum_bits_post += 1.0")
                s_col_mdl.connect()

                strategy_sw = NeuronGroup(
                    1,
                    "dv/dt = (-v + 6.5*int(latched >= 0.5)) / (40*ms) : 1 (unless refractory)\ndlatched/dt = -latched / (800*ms) : 1",
                    threshold="v >= 1.0", reset="v = 0; latched = clip(latched + 0.6, 0.0, 1.5)",
                    refractory=8 * ms, method="euler",
                )
                sw_mon = SpikeMonitor(strategy_sw)
                s_mdl_sw = Synapses(mdl_mon_grp, strategy_sw, on_pre="v_post += 1.15")
                s_mdl_sw.connect()
                s_sw_halt_col = Synapses(strategy_sw, col_burst, on_pre="halted_post = 1.0; rem_post = 0.0")
                s_sw_halt_col.connect()

                tool_bank = NeuronGroup(
                    2, "dv/dt = -v / (60*ms) : 1 (unless refractory)",
                    threshold="v >= 1.0", reset="v = 0", refractory=0.5 * ms, method="exact",
                )
                bank_mon = SpikeMonitor(tool_bank)
                s_col_add = Synapses(col_burst, tool_bank[0:1], on_pre="v_post += 1.05")
                s_col_add.connect()
                s_sw_stop = Synapses(strategy_sw, tool_bank[0:1], on_pre="v_post -= 3.0")
                s_sw_stop.connect()
                s_sw_mul = Synapses(strategy_sw, tool_bank[1:2], on_pre="v_post += 1.05")
                s_sw_mul.connect()

                tail_ms = max(450.0, 20.0 * (l_mul_bits_neural + 20.0))
                run_ms = float(row_t[-1]) + tail_ms
                Network(
                    row_clk, col_burst, s_row_col, mdl_mon_grp, mdl_mon, s_col_mdl,
                    strategy_sw, sw_mon, s_mdl_sw, s_sw_halt_col,
                    tool_bank, bank_mon, s_col_add, s_sw_stop, s_sw_mul,
                ).run(run_ms * ms)

                add_spk, mul_spk = int(bank_mon.count[0]), int(bank_mon.count[1])
                chosen = "mul" if (mul_spk >= 3 and mul_spk >= add_spk + 2) else "add"
                if chosen == "mul":
                    prod, alu_spk = self.alu.mul(a_signed, b_mag, return_spikes=True)
                    ans_val = prod if scale_bank is None else self.alu.scale_by_constant(int(round(prod)), scale_bank)
                    trace = f"[MDL->MUL ({alu_spk} grid spk)] {a_signed} x {b_mag} = {ans_val}"
                else:
                    ans_val = self.alu.count(add_spk) if scale_bank is None else self.alu.scale_by_constant(add_spk, scale_bank)
                    alu_spk = add_spk
                    trace = f"[MDL->ADD ({alu_spk} unary spk)] = {ans_val}"

                extra_info["optimizer"] = {
                    "L_add_bits": float(mdl_mon_grp.cum_bits[0]),
                    "L_mul_bits": l_mul_bits_neural,
                    "mdl_spikes": int(mdl_mon.num_spikes),
                    "switch_spikes": int(sw_mon.num_spikes),
                    "tool_spikes": {"add": add_spk, "mul": mul_spk},
                    "alu_spikes": alu_spk,
                    "chosen_tool": chosen,
                    "halted_early": int(col_burst.halted[0]) > 0,
                }

        res = {
            "problem": problem_text, "bound_roles": bound_roles, "op_regs": op_vals,
            "filtered": passed, "tool": op_name, "trace": trace,
            "answer": ans_val, "novelty_detected": False,
        }
        res.update(extra_info)
        return res
