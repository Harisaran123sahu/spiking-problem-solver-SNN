"""End-to-end verification suite for snn_core."""

import math
import time

import numpy as np

from snn_core import (
    InfoTheorySNN,
    RecurrentReservoir,
    build_training_datasets,
    mr_branching_estimator,
)


def show(res):
    print(f"\nProblem: '{res['problem']}'")
    print(f"  RoleRegs: {res['bound_roles']} | OpRegs: {res['op_regs']} | Filtered: {res['filtered']}")
    print(f"  Tool: {res['tool']}")
    if "optimizer" in res:
        o = res["optimizer"]
        print(
            f"  MDL: emitted={o['L_add_bits']:.0f} L_mul={o['L_mul_bits']:.2f} "
            f"halted_early={o['halted_early']} spikes={o['tool_spikes']} alu_spk={o['alu_spikes']} -> {o['chosen_tool'].upper()}"
        )
    print(f"  {res['trace']}")


def run_all_tests():
    t_boot = time.perf_counter()
    comp_data, prim_data = build_training_datasets(n_per_class=30, seed=42)
    model = InfoTheorySNN(comp_data, prim_data, seed=12)
    model.train()

    print("\n===== TEST 0: SpikingALU =====")
    alu = model.alu
    assert alu.add(-3, 5) == 2 and alu.sub(3, 5) == -2 and alu.add(-3, -4) == -7
    assert alu.mul(4, 3) == 12 and alu.mul(-4, 3) == -12 and alu.mul(-4, -3) == 12 and alu.mul(0, 5) == 0
    val_10x8, spk_10x8 = alu.mul(10, 8, return_spikes=True)
    assert val_10x8 == 80.0 and spk_10x8 == 2
    assert alu.mul(40, 3) == 120.0 and alu.mul(50, 5) == 250.0 and alu.mul(70, 70) == 4900.0
    assert alu.mul(1024, 512) == 524288.0 and alu.mul(-12345, 678) == -8369910.0 and alu.mul(65535, 65535) == 4294836225.0
    assert math.isclose(alu.scale_by_constant(36, "pi"), 36.0 * math.pi, rel_tol=1e-9)
    assert alu.scale_by_constant(30, "half") == 15.0
    print(f"  ALU OK (mul(10,8)=80.0 in {spk_10x8} grid spk; mul(65535,65535)=4294836225.0)")

    print("\n===== TEST 1: Role Working Memory & MDL Switch =====")
    r1 = model.solve("find the area of a rectangle with width 3 and length 4")
    r2 = model.solve("find the area of length 3 and width 2")
    r3 = model.solve("find the area of lenght 2 and width 1")
    r4 = model.solve("find the area of length 2 and width 2")
    r5 = model.solve("find the area of a rectangle with length 10 and width 8")
    r6 = model.solve("find the area of a rectangle with length 150 and width 2")
    r7 = model.solve("find the area of a rectangle whose length and width are 70 and 70")
    r8 = model.solve("find the area of a rectangle with length 1000 and width 500")
    r0 = model.solve("find the area of length 0 and width 5")
    for r in (r1, r2, r3, r4, r5, r6, r7, r8, r0):
        show(r)
    assert r1["optimizer"]["chosen_tool"] == "mul" and r1["answer"] == 12.0
    assert r1["optimizer"]["L_add_bits"] < 12.0 and r1["optimizer"]["halted_early"]
    assert r2["optimizer"]["chosen_tool"] == "mul" and r2["answer"] == 6.0
    assert r3["optimizer"]["chosen_tool"] == "add" and r3["answer"] == 2.0
    assert r4["optimizer"]["chosen_tool"] == "add" and r4["answer"] == 4.0
    assert r5["optimizer"]["L_add_bits"] <= 20.0 and r5["optimizer"]["alu_spikes"] == 2 and r5["answer"] == 80.0
    assert r6["bound_roles"]["length"] == [150] and r6["answer"] == 300.0
    assert r7["bound_roles"] == {"length": [70], "width": [70]} and r7["answer"] == 4900.0
    assert r8["optimizer"]["chosen_tool"] == "mul" and r8["optimizer"]["halted_early"] and r8["answer"] == 500000.0
    assert r0["optimizer"]["chosen_tool"] == "add" and r0["bound_roles"] == {"length": [0], "width": [5]} and r0["answer"] == 0.0

    print("\n===== TEST 2: Order Invariance & Arithmetic Primitives =====")
    ta = model.solve("find the area of a trapezoid with height 3 top 4 and bottom 6")
    tb = model.solve("find the area of a trapezoid with top 4 bottom 6 and height 3")
    sa = model.solve("subtract 3 from 10")
    sb = model.solve("start with 10 and eat 3")
    sc = model.solve("10 minus 3")
    sd = model.solve("i have 10 apples and lose 3")
    se = model.solve("find the area of a big rectangle with length 4 and width 3")
    da = model.solve("compute the total of 8 plus 9")
    db = model.solve("find the total of 8 plus 9")
    dm = model.solve("compute 7 times 6 each")
    for r in (ta, tb, sa, sb, sc, sd, se, da, db, dm):
        show(r)
    assert ta["answer"] == 15.0 and tb["answer"] == 15.0
    assert sa["answer"] == 7.0 and sb["answer"] == 7.0
    assert sc["tool"] == "direct_sub" and sc["answer"] == 7.0
    assert sd["tool"] == "direct_sub" and sd["answer"] == 7.0
    assert se["tool"] == "area_rect" and se["answer"] == 12.0
    assert da["tool"] == "direct_add" and da["answer"] == 17.0
    assert db["tool"] == "direct_add" and db["answer"] == 17.0
    assert dm["tool"] == "direct_mul" and dm["answer"] == 42.0

    print("\n===== TEST 3: Single-Word Novelty & Missing Operands =====")
    for single in ("area", "perimeter", "rectangle", "circle", "trapezoid"):
        rs = model.solve(single)
        print(f"  '{single}' -> tool={rs['tool']} novelty={rs['novelty_detected']}")
        assert rs["novelty_detected"] is True
    for bad in ("find the area of a circle", "find the area of a rectangle", "subtract 3"):
        try:
            model.solve(bad)
            raise AssertionError(f"Expected ValueError on missing operand prompt: {bad!r}")
        except ValueError as err:
            print(f"  [CAUGHT] {err}")

    print("\n===== TEST 4: Out-of-Vocabulary Handling =====")
    n1 = model.solve("find the area of a triangle with base 6 and height 4")
    n2 = model.solve("find the area of a triangle with length 6 and width 4")
    n3 = model.solve("find the area of a cylinder with radius 5 and height 10")
    ok_oov1 = model.solve("i have 10 bananas and lose 3")
    ok_oov2 = model.solve("find the area of a rectangle with length 4 and width 3 in meters")
    for r in (n1, n2, n3, ok_oov1, ok_oov2):
        show(r)
    assert n1["novelty_detected"] is True and n2["novelty_detected"] is True and n3["novelty_detected"] is True
    assert ok_oov1["tool"] == "direct_sub" and ok_oov1["answer"] == 7.0 and ok_oov1["novelty_detected"] is False
    assert ok_oov2["tool"] == "area_rect" and ok_oov2["answer"] == 12.0 and ok_oov2["novelty_detected"] is False

    print("\n===== TEST 5: Recurrent E/I Reservoir Benchmark =====")
    rng_syn = np.random.default_rng(1)
    A = np.zeros(10000, dtype=float)
    for step in range(1, len(A)):
        A[step] = rng_syn.binomial(int(A[step - 1]), 0.30) + rng_syn.poisson(2.0)
    syn_spks = np.array([t_i * 4.0 + rng_syn.uniform(0, 3.9) for t_i, cnt in enumerate(A) for _ in range(int(cnt))])
    m_syn, tau_syn, rk_syn, _ = mr_branching_estimator(syn_spks)
    print(f"  [SYNTHETIC m=0.30] MR m_hat={m_syn:.4f} (r1={rk_syn[0]:.4f}, tau={tau_syn:.2f} ms)")
    assert 0.15 <= m_syn <= 0.45

    reservoir = RecurrentReservoir(seed=7)
    dyn = reservoir.benchmark_regimes(n_trials=160)
    for name, d in dyn.items():
        print(
            f"  [{name.upper()}] rate={d['rate_hz']:.2f} Hz | "
            f"MR m_hat(N=100)={d['m_100']:.4f} (tau={d['tau_100']:.1f} ms) | "
            f"subsampled m_25={d['m_25']:.4f}, m_15={d['m_15']:.4f}"
        )
        print(
            f"    r1..4={d['r1_4']} | R_tot={d['R_tot']:.4f} (tau_R={d['tau_R']:.1f} ms) | "
            f"PreEchoMI={d['pre_echo_mi']:.4f} bits | Delayed_XOR={d['delayed_xor_acc']*100:.1f}% | Delayed_AND={d['delayed_and_acc']*100:.1f}%"
        )
        a4 = d["avalanches"][4.0]
        print(
            f"    Avalanches (bs=4ms): count={a4['n_avalanches']}, mean={a4['mean_size']:.2f}, max={a4['max_size']}, f(s=1)={a4['f_s1']:.3f}"
        )

    rev, ai = dyn["reverberating"], dyn["ai_uncoupled"]
    assert 0.88 <= rev["m_100"] <= 0.998 and rev["m_100"] > ai["m_100"]
    assert rev["avalanches"][4.0]["mean_size"] > ai["avalanches"][4.0]["mean_size"]
    assert ai["R_tot"] < 0.01 and rev["R_tot"] > ai["R_tot"] + 0.02
    assert (ai["R_tot"] > 0.0) or (ai["tau_R"] == 0.0)
    assert rev["pre_echo_mi"] > 0.05 and rev["delayed_xor_acc"] > ai["delayed_xor_acc"] + 0.10

    print(f"\nAll tests passed in {time.perf_counter() - t_boot:.2f}s!")


if __name__ == "__main__":
    run_all_tests()
