#!/usr/bin/env python3
"""test_case43_triton_to_copy_mul_silu.py - case43_triton_to_copy_mul_silu independent re-test.

Precision  : allclose(rtol=1e-5, atol=1e-5) on .float() views, plus exact
             equality and max|diff| reported.  bf16 silu(x) * y.
             The kernel reproduces torch's rounding order, so the bf16 cases are
             bit-exact; the fp32 transcendentals differ only in the last ULP.
Performance: interleaved_mad_v1 - 5 blocks x 3 windows, alternating
             reference/kernel order, 25 warmup calls and 100 calls per window.
             Median of all 15 windows per side, with a MAD envelope on the gain.
Verdict    : precision PASS and the kernel median faster than the PyTorch
             reference.  The profiler average is printed for information only:
             it is a trace-derived number, not a same-process measurement.
Usage: cd kernel_tests && python3 test_case43_triton_to_copy_mul_silu.py     (PASS=exit 0 / FAIL=exit 1)
"""
import copy, json, os, statistics, subprocess, sys
from pathlib import Path
import torch

try:                      # torch.musa only exists once torch_musa is imported
    import torch_musa     # noqa: F401
except ImportError:
    pass

CASE = 'case43_triton_to_copy_mul_silu'
PROFILER_MS = 0.1899
RTOL = 1e-5
ATOL = 1e-5
WARMUP = 25
REPS = 100
WINDOWS = 3
BLOCKS = 5

HERE = Path(__file__).resolve().parent
# case file resolution: KERNEL_CASES_DIR env -> sibling ../kernel_cases
CASES_DIR = os.environ.get('KERNEL_CASES_DIR')


def _pick_case():
    cands = []
    if CASES_DIR:
        cands.append(Path(CASES_DIR) / (CASE + '.py'))
    cands += [HERE.parent / 'kernel_cases' / (CASE + '.py')]
    for c in cands:
        if c.exists():
            print('[case] using %s' % c)
            return c
    raise SystemExit('case file not found: %s (repo provides ../kernel_cases; '
                     'set KERNEL_CASES_DIR to override)' % (CASE + '.py'))


CASE_FILE = _pick_case()


def _pick_bundle():
    cands = [HERE.parent / 'kernel_results' / CASE, HERE.parent / CASE]
    for c in cands:
        if (c / 'kernel.py').exists():
            return c
    raise SystemExit('case dir not found: ' + ' | '.join(str(c) for c in cands))


BUNDLE = _pick_bundle()
RESULTS = HERE / 'results'

BE = torch.musa if (hasattr(torch, 'musa') and torch.musa.is_available()) else torch.cuda
DEV = torch.device('musa' if BE is torch.musa else 'cuda')


def window(fn):
    """One window: WINDOWS timed blocks of REPS calls -> per-call means."""
    for _ in range(WARMUP):
        fn()
    BE.synchronize()
    samples = []
    for _ in range(WINDOWS):
        s = BE.Event(enable_timing=True)
        e = BE.Event(enable_timing=True)
        s.record()
        for _ in range(REPS):
            fn()
        e.record()
        BE.synchronize()
        samples.append(s.elapsed_time(e) / REPS)
    return samples


def mad_bounds(values):
    """Median +/- 2 * 1.4826 * MAD: the noise envelope, not a confidence interval."""
    center = statistics.median(values)
    radius = 2 * 1.4826 * statistics.median(abs(x - center) for x in values)
    return [center - radius, center + radius]


def interleaved(ref_fn, ker_fn):
    """5 blocks, alternating order, so drift hits both sides equally."""
    ref_all, ker_all = [], []
    for block in range(BLOCKS):
        order = ('ref', 'ker') if block % 2 == 0 else ('ker', 'ref')
        for role in order:
            got = window(ref_fn if role == 'ref' else ker_fn)
            (ref_all if role == 'ref' else ker_all).append(got)
    ref_s = [x for w in ref_all for x in w]
    ker_s = [x for w in ker_all for x in w]
    gains = [100 * (a - b) / a for a, b in zip(ref_s, ker_s)]
    return {'ref_samples': ref_s, 'ker_samples': ker_s,
            'ref_med': statistics.median(ref_s),
            'ker_med': statistics.median(ker_s),
            'gain_pct': statistics.median(gains),
            'gain_envelope_pct': mad_bounds(gains)}


def _flat(v):
    if isinstance(v, torch.Tensor):
        return [v]
    if isinstance(v, (tuple, list)):
        out = []
        for i in v:
            out += _flat(i)
        return out
    return []


def main():
    if not list(BUNDLE.glob('*.so')):
        print('[build] no .so in %s, running setup.py build_ext --inplace' % CASE)
        r = subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'],
                           cwd=BUNDLE, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]

    g = {}
    exec(compile(open(CASE_FILE).read(), str(CASE_FILE), 'exec'), g)
    init = g['get_init_inputs']() if 'get_init_inputs' in g else []
    model = g['Model'](*init).to(DEV) if init else g['Model']().to(DEV)
    inputs = [t.to(DEV) if isinstance(t, torch.Tensor) else t for t in g['get_inputs']()]

    # The reference runs on its own copy: several cases rotate/fill in place, so
    # evaluating it on `inputs` would hand the kernel already-mutated data.
    ref_inputs = copy.deepcopy(inputs)
    ref = _flat(model(*ref_inputs))

    sys.path.insert(0, str(BUNDLE))
    import kernel as ka
    out = _flat(ka.kernel_function(*inputs))

    assert len(ref) == len(out), 'output count mismatch: %d vs %d' % (len(ref), len(out))
    eps_ok, exact_ok, maxd = True, True, 0.0
    for i, (a, b) in enumerate(zip(ref, out)):
        assert a.shape == b.shape, 'out%d shape %s vs %s' % (i, tuple(a.shape), tuple(b.shape))
        eps_ok &= bool(torch.allclose(b.float(), a.float(), atol=ATOL, rtol=RTOL))
        exact_ok &= bool(torch.equal(a, b))
        maxd = max(maxd, (a.float() - b.float()).abs().max().item())

    timing = interleaved(lambda: model(*ref_inputs), lambda: ka.kernel_function(*inputs))
    rmed, kmed = timing['ref_med'], timing['ker_med']

    ok = bool(eps_ok and kmed < rmed)
    print('case    : %s' % CASE)
    print('shapes  : %s' % str([tuple(t.shape) for t in inputs if isinstance(t, torch.Tensor)]))
    print('precision: rtol=%g atol=%g -> %s  exact=%s  max|diff|=%.3e'
          % (RTOL, ATOL, 'PASS' if eps_ok else 'FAIL', 'Y' if exact_ok else 'N', maxd))
    print('perf    : reference med %.4f ms | kernel med %.4f ms' % (rmed, kmed))
    print('gain    : %.2f%%  envelope [%.2f%%, %.2f%%]'
          % (timing['gain_pct'], timing['gain_envelope_pct'][0],
             timing['gain_envelope_pct'][1]))
    print('speedup : vs reference %.2fx | vs profiler %.4f ms -> %.2fx (info)'
          % (rmed / kmed, PROFILER_MS, PROFILER_MS / kmed))
    print('VERDICT :', 'PASS' if ok else 'FAIL')

    RESULTS.mkdir(exist_ok=True)
    json.dump({'case': CASE, 'rtol': RTOL, 'atol': ATOL,
               'precision_pass': bool(eps_ok), 'exact_equal': bool(exact_ok),
               'max_abs_diff': maxd, 'reference_med': rmed, 'kernel_med': kmed,
               'vs_reference': rmed / kmed, 'vs_profiler': PROFILER_MS / kmed,
               'gain_pct': timing['gain_pct'],
               'gain_envelope_pct': timing['gain_envelope_pct'],
               'timing_rule': 'interleaved_mad_v1',
               'verdict': 'PASS' if ok else 'FAIL',
               'ref_samples': timing['ref_samples'],
               'ka_samples': timing['ker_samples']},
              open(RESULTS / ('test_' + CASE + '.json'), 'w'), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
