"""Power-flow tests for ``SolUtil.PowerFlow``.

Ports the cookbook power-flow validation: build a MATPOWER case, solve
it, and cross-check the LoopEqn formulation against the legacy per-bus
scalar formulation. The two builds are algebraically identical, so their
complex bus voltages, slack injections, and reconstructed currents must
agree to Newton tolerance.

The LoopEqn path is only supported by the Numba-JIT module printer (the
inline ``made_numerical`` path does not accept ``LoopEqn``), so
``loopeqn=True`` pays a one-off compile cost; the test exercises both
paths.

The fixture ``test_power_flow/case9.xlsx`` is the IEEE 9-bus EPS case
shared with the cookbook IES chapter (a MATPOWER-format xlsx with
``bus`` / ``branch`` / ``gen`` / ``setting`` sheets parsed by
``load_mpc``).
"""
import sys

import numpy as np
import pytest

from SolUtil import PowerFlow


@pytest.fixture
def case_file(datadir):
    f = datadir / 'case9.xlsx'
    if not f.exists():
        pytest.skip(f'case9 fixture not available at {f}')
    return str(f)


def _complex_voltage(pf):
    return pf.Vm * np.exp(1j * pf.Va)


def test_pf_scalar_converges(case_file):
    pf = PowerFlow(case_file, loopeqn=False)
    pf.run()
    assert pf.run_succeed
    # voltage magnitudes are physical (per-unit, near 1.0)
    assert np.all(pf.Vm > 0.8) and np.all(pf.Vm < 1.2)


def test_pf_loopeqn_converges(case_file):
    pf = PowerFlow(case_file, loopeqn=True)
    pf.run()
    assert pf.run_succeed
    assert np.all(pf.Vm > 0.8) and np.all(pf.Vm < 1.2)


def test_pf_loopeqn_matches_scalar(case_file):
    """LoopEqn and legacy scalar formulations must converge to the same
    complex bus voltage and the same reconstructed slack / pv injections."""
    pf_scalar = PowerFlow(case_file, loopeqn=False)
    pf_scalar.run()
    assert pf_scalar.run_succeed

    pf_loop = PowerFlow(case_file, loopeqn=True)
    pf_loop.run()
    assert pf_loop.run_succeed

    V_scalar = _complex_voltage(pf_scalar)
    V_loop = _complex_voltage(pf_loop)
    np.testing.assert_allclose(V_loop, V_scalar, rtol=1e-6, atol=1e-6)

    np.testing.assert_allclose(pf_loop.Pg, pf_scalar.Pg, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pf_loop.Qg, pf_scalar.Qg, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pf_loop.ix, pf_scalar.ix, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(pf_loop.iy, pf_scalar.iy, rtol=1e-6, atol=1e-6)


def test_pf_default_is_loopeqn():
    """Default formulation is the LoopEqn build (since 0.9.0)."""
    import inspect
    sig = inspect.signature(PowerFlow.__init__)
    assert sig.parameters['loopeqn'].default is True


def test_pf_scalar_path_is_deprecated(case_file):
    """The legacy inline scalar path warns it is deprecated."""
    with pytest.warns(DeprecationWarning):
        PowerFlow(case_file, loopeqn=False)


def test_pf_two_instances_are_independent(case_file):
    """Two PowerFlow objects in one process have independent models, params,
    and initial states, and do not pollute ``sys.path``."""
    path_before = list(sys.path)
    pf_a = PowerFlow(case_file)
    pf_b = PowerFlow(case_file)
    assert sys.path == path_before
    assert pf_a.pfmdl is not pf_b.pfmdl
    assert pf_a.pfmdl.p is not pf_b.pfmdl.p
    assert pf_a.y0 is not pf_b.y0

    pf_a.Pg = pf_a.Pg * 1.1
    pf_a.run()
    pf_b.run()
    assert pf_a.run_succeed and pf_b.run_succeed
    assert pf_b.Vm.shape == (pf_b.nb,)
    assert not np.allclose(pf_a.Pg, pf_b.Pg)


def _capture_loopeqn_backend(monkeypatch, *, backend=None):
    """Run ``loopeqn_pf_mdl`` against a stub ``PowerFlow`` and return the kwargs
    forwarded to ``made_numerical``."""
    import SolUtil.energyflow.power_flow as pf_mod

    sentinel_spf = object()
    sentinel_y0 = object()
    sentinel_npf = object()
    captured = {}

    class _StubPF:
        def mdlpf_loopeqn(self):
            return sentinel_spf, sentinel_y0

    def _fake_made_numerical(spf, y0, **kwargs):
        captured['spf'] = spf
        captured['y0'] = y0
        captured.update(kwargs)
        return sentinel_npf

    monkeypatch.setattr(pf_mod, 'made_numerical', _fake_made_numerical)
    npf, y0 = pf_mod.loopeqn_pf_mdl(_StubPF(), backend=backend)
    assert npf is sentinel_npf
    assert y0 is sentinel_y0
    assert captured['spf'] is sentinel_spf
    assert captured['y0'] is sentinel_y0
    assert captured['sparse'] is True
    assert captured['jit'] is True
    assert captured['name'] == 'pf_loopeqn'
    return captured['backend']


def _backend_mod():
    import importlib
    return importlib.import_module('Solverz.code_printer.backend')


def test_loopeqn_backend_inline_falls_back_to_module_without_available_backends(monkeypatch):
    """Solverz 0.12.0 compatibility: missing ``available_backends`` falls back
    from ``'inline'`` to ``'module'``."""
    backend_mod = _backend_mod()

    monkeypatch.setattr(backend_mod, 'get_backend', lambda: 'inline')
    monkeypatch.delattr(backend_mod, 'available_backends', raising=False)
    assert _capture_loopeqn_backend(monkeypatch) == 'module'


def test_loopeqn_backend_inline_falls_back_to_module_when_no_solarz(monkeypatch):
    """Global ``'inline'`` falls back to ``'module'`` when ``'Solarz'`` is not
    among ``available_backends()``."""
    backend_mod = _backend_mod()

    monkeypatch.setattr(backend_mod, 'get_backend', lambda: 'inline')
    monkeypatch.setattr(
        backend_mod, 'available_backends', lambda: ('inline', 'module'),
        raising=False,
    )
    assert _capture_loopeqn_backend(monkeypatch) == 'module'


@pytest.mark.parametrize('avail,expected', [
    (('inline', 'module', 'Solarz'), 'Solarz'),
    (('inline', 'module', 'solarz'), 'solarz'),
])
def test_loopeqn_backend_inline_prefers_solarz_when_available(
        monkeypatch, avail, expected):
    """Global ``'inline'`` selects ``'Solarz'`` (case-insensitively) when
    registered in ``available_backends()``."""
    backend_mod = _backend_mod()

    monkeypatch.setattr(backend_mod, 'get_backend', lambda: 'inline')
    monkeypatch.setattr(
        backend_mod, 'available_backends', lambda: avail, raising=False,
    )
    assert _capture_loopeqn_backend(monkeypatch) == expected


def test_loopeqn_backend_respects_set_backend_module(monkeypatch):
    """Explicit ``Solverz.set_backend('module')`` passes ``'module'`` through
    even if ``'Solarz'`` is available."""
    backend_mod = _backend_mod()

    monkeypatch.setattr(
        backend_mod, 'available_backends',
        lambda: ('inline', 'module', 'Solarz'),
        raising=False,
    )
    with backend_mod.backend('module'):
        assert _capture_loopeqn_backend(monkeypatch) == 'module'


@pytest.mark.parametrize('selected', ['Solarz', 'custom_backend'])
def test_loopeqn_backend_passes_through_non_inline_global_backend(
        monkeypatch, selected):
    """Any non-``'inline'`` global backend is passed through unchanged."""
    backend_mod = _backend_mod()

    monkeypatch.setattr(backend_mod, 'get_backend', lambda: selected)
    assert _capture_loopeqn_backend(monkeypatch) == selected


def test_loopeqn_backend_explicit_kwarg_overrides_global(monkeypatch):
    """Explicit ``loopeqn_pf_mdl(pf, backend=...)`` wins over global backend."""
    backend_mod = _backend_mod()

    monkeypatch.setattr(backend_mod, 'get_backend', lambda: 'inline')
    monkeypatch.setattr(
        backend_mod, 'available_backends',
        lambda: ('inline', 'module', 'Solarz'),
        raising=False,
    )
    assert _capture_loopeqn_backend(monkeypatch, backend='module') == 'module'
    assert _capture_loopeqn_backend(monkeypatch, backend='custom') == 'custom'
