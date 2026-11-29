"""The touching conductive films on the other polarization and grid phase, from a checked-in golden.

``golden_c8_contact_cross_solver_ext.json`` extends the comparison of
``test_c8_contact_cross_solver_golden.py`` (p polarization, grid phase .375) to p at grid
phase .125 and to s at .375 and .125: Meep 1.35.0 with and without subpixel averaging,
FDTDX 0.6.3 on s (it can only place the interfaces on grid nodes), and Wavebit's own values
from the same fixture. Its record, ``golden_c8_contact_cross_solver_ext.reference.json``,
states the settings. The first payload is not rewritten; the p / .375 case appears here only
as the Meep 1.35.0 rerun, which is compared with the stored 1.34.0 values below.

These values are **evidence, not acceptance**: no verdict of the contact route depends on
them. As in the first module, the second table of
``docs/validation/fdtd/fdtd-conductive-contact.md`` (English and Korean) prints exactly these
values, and each sentence that subsection draws from them is asserted here, so neither can
drift from the numbers.

Meep is GPL-2.0-or-later and was run as a separate program; its source was not read. This
module needs only the standard library.
"""

import json

from tests.references import test_c8_contact_cross_solver_golden as first
from tools.repository_paths import repository_path

GOLDEN = 'tests/references/golden_c8_contact_cross_solver_ext.json'
# Fixed-kx characteristic-matrix reference of tests/fixtures/fdtd/conductive_contact.py for s
# polarization at wavelengths .9 / 1 / 1.1: r_s at the top face, t at the bottom face.
REF_S = {'r': (-0.3836250382730625 - 0.10162748754320894j, -0.43215906205108123 - 0.13115623213443625j,
               -0.49178752558994193 - 0.13720305499212837j),
         't': (-0.5730553101989048 + 0.15862855757210464j, -0.46998797389066443 + 0.33595866558966025j,
               -0.34021342061881876 + 0.43655343769801414j)}
REFERENCE = {'p': first.REFERENCE, 's': REF_S}
CASES = (('p125', 'p, .125'), ('s375', 's, .375'), ('s125', 's, .125'))
sci, _cells = first.sci, first._cells


def _golden():
    return json.loads(repository_path(GOLDEN).read_text(encoding='utf-8'))


def _amplitudes(g, key, quantity, periods='120'):
    return [complex(re_, im) for re_, im in g[f'{key}__{quantity}'][periods]]


def errors(g, key, quantity):
    """abs(q - reference) after 120 periods at the three wavelengths; the key's case names the polarization."""
    polarization = key.rsplit('_', 1)[1][0]
    return [abs(q - ref) for q, ref in zip(_amplitudes(g, key, quantity), REFERENCE[polarization][quantity])]


def change(g, key, quantity):
    """Largest abs(q after 120 periods - q after 60 periods) over the three wavelengths."""
    return max(abs(a - b) for a, b in zip(_amplitudes(g, key, quantity), _amplitudes(g, key, quantity, '60')))


def rows(g):
    """The rows of the second table: (case, quantity, Wavebit, Meep on, Meep off, FDTDX)."""
    three = lambda key, q: _cells(*(sci(e) for e in errors(g, key, q)))              # noqa: E731
    late = lambda key: _cells(sci(change(g, key, 'r')), sci(change(g, key, 't')))    # noqa: E731
    labels = ('abs(r - reference) after 120 periods (.9 / 1 / 1.1)', 'abs(t - reference) after 120 periods (.9 / 1 / 1.1)',
              'Largest change from 60 to 120 periods, r / t')
    out = []
    for case, name in CASES:
        tools = [f'{tool}_{case}' for tool in ('wavebit', 'meep', 'meep_unsmoothed')]
        out += [(name, labels[0], *(three(key, 'r') for key in tools), '-'),
                (name, labels[1], *(three(key, 't') for key in tools), '-'),
                (name, labels[2], *(late(key) for key in tools), '-')]
    name = 's, interfaces on grid nodes'
    return out + [(name, labels[0], '-', '-', '-', three('fdtdx_s', 'r')),
                  (name, labels[1], '-', '-', '-', three('fdtdx_s', 't')),
                  (name, labels[2], '-', '-', '-', late('fdtdx_s'))]


HEADING = {'en': '### Other polarization and grid phase', 'ko': '### 다른 편광과 격자 위상'}


def test_the_english_table_prints_the_golden():
    assert first._table(first.EN, HEADING['en']) == rows(_golden())


def test_the_korean_table_prints_the_same_values():
    printed = [row[2:] for row in first._table(first.KO, HEADING['ko'])]
    assert printed == [row[2:] for row in rows(_golden())]


def test_the_golden_holds_three_wavelengths_at_both_durations():
    g = _golden()
    for key, value in g.items():
        assert sorted(value) == ['120', '60'], key
        assert all(len(value[p]) == 3 and all(len(z) == 2 for z in value[p]) for p in value), key


def test_meep_1_35_reproduces_the_stored_1_34_values():
    """'Meep 1.35.0 reproduces the 1.34.0 amplitudes of the first table within 1e-14.'"""
    g, stored = _golden(), first._golden()
    for quantity in ('r', 't'):
        for periods in ('60', '120'):
            new = _amplitudes(g, 'meep_p375', quantity, periods)
            old = first._amplitudes(stored, 'meep', quantity, periods)
            assert max(abs(a - b) for a, b in zip(new, old)) < 1e-14


def test_wavebit_small_reflection_error_belongs_to_grid_phase_375():
    """'At phase .125 Wavebit's reflection error is 1.1e-3 to 1.6e-3, 5 to 13 times its phase .375 error.'"""
    g, stored = _golden(), first._golden()
    at_375 = {'p': first.errors(stored, 'wavebit', 'r'), 's': errors(g, 'wavebit_s375', 'r')}
    for polarization in ('p', 's'):
        at_125 = errors(g, f'wavebit_{polarization}125', 'r')
        assert all(1.1e-3 < e < 1.6e-3 for e in at_125), polarization
        ratios = [a / b for a, b in zip(at_125, at_375[polarization])]
        assert 4.9 < min(ratios) and max(ratios) < 13, (polarization, ratios)


def test_at_phase_125_wavebit_and_smoothed_meep_reflect_alike():
    """'There smoothed Meep's reflection error is 0.98 to 2.4 times Wavebit's.'"""
    g = _golden()
    ratios = [m / w for case in ('p125', 's125')
              for m, w in zip(errors(g, f'meep_{case}', 'r'), errors(g, f'wavebit_{case}', 'r'))]
    assert 0.98 < min(ratios) and max(ratios) < 2.4, ratios


def test_on_s_at_phase_375_smoothed_meep_is_smaller_at_one_wavelength():
    """'On s at .375 smoothed Meep is smaller at .9; Wavebit is 5 and 13 times smaller at 1 and 1.1.'"""
    g = _golden()
    ratios = [m / w for m, w in zip(errors(g, 'meep_s375', 'r'), errors(g, 'wavebit_s375', 'r'))]
    assert 0.75 < ratios[0] < 0.8 and 5 < ratios[1] < 5.5 and 12.5 < ratios[2] < 13


def test_the_staircases_stay_an_order_of_magnitude_above_wavebit():
    """'Unsmoothed Meep is at least 14 times above Wavebit in every case, FDTDX on s at least 18 times.'"""
    g = _golden()
    for case, _ in CASES:
        assert min(u / w for u, w in zip(errors(g, f'meep_unsmoothed_{case}', 'r'), errors(g, f'wavebit_{case}', 'r'))) > 14
    for case in ('s375', 's125'):
        assert min(f / w for f, w in zip(errors(g, 'fdtdx_s', 'r'), errors(g, f'wavebit_{case}', 'r'))) > 18


def test_transmission_errors():
    """'The staircases are 0.70 to 0.96 times Wavebit's; smoothed Meep is within 15 % on s at .375, 1.7 to 3.5 times larger at .125.'"""
    g = _golden()
    staircase = [u / w for case, _ in CASES
                 for u, w in zip(errors(g, f'meep_unsmoothed_{case}', 't'), errors(g, f'wavebit_{case}', 't'))]
    staircase += [f / w for case in ('s375', 's125') for f, w in zip(errors(g, 'fdtdx_s', 't'), errors(g, f'wavebit_{case}', 't'))]
    assert 0.70 < min(staircase) and max(staircase) < 0.96, staircase
    same = [m / w for m, w in zip(errors(g, 'meep_s375', 't'), errors(g, 'wavebit_s375', 't'))]
    assert 0.85 < min(same) and max(same) < 1.15, same
    larger = [m / w for case in ('p125', 's125') for m, w in zip(errors(g, f'meep_{case}', 't'), errors(g, f'wavebit_{case}', 't'))]
    assert 1.7 < min(larger) and max(larger) < 3.5, larger


def test_late_time_change():
    """'Wavebit stays below 6e-8; on s the external tools change by 4e-6 to 2.2e-5, 39 to 90 times their p values.'"""
    g, stored = _golden(), first._golden()
    for case, _ in CASES:
        assert max(change(g, f'wavebit_{case}', q) for q in ('r', 't')) < 6e-8, case
    on_s = {('meep', q): change(g, 'meep_s375', q) for q in ('r', 't')}
    on_s.update({('fdtdx', q): change(g, 'fdtdx_s', q) for q in ('r', 't')})
    assert 4e-6 < min(on_s.values()) and max(on_s.values()) < 2.2e-5
    ratios = [value / first.change(stored, tool, q) for (tool, q), value in on_s.items()]
    assert 39 < min(ratios) and max(ratios) < 90, ratios
    # The grid phase does not move the external tools' change on s.
    for q in ('r', 't'):
        assert abs(change(g, 'meep_s125', q) / change(g, 'meep_s375', q) - 1) < 0.01
