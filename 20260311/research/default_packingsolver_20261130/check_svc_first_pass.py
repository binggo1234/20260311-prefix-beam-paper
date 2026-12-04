"""Check isolated native first-pass SVC, full geometry and safe CLI handling."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from check_default import verify


def main():
    binary = Path(sys.argv[1]).resolve()
    cases = [
        (dict(x=3, y=4, copies=3), [dict(x=4, y=3, copies=3, oriented=False)], 3),
        (dict(x=10, y=10, copies=20), [dict(x=7, y=7, copies=3, oriented=False),
          dict(x=3, y=7, copies=3, oriented=False), dict(x=10, y=3, copies=3, oriented=False)], 3),
        (dict(x=10, y=10, copies=20), [dict(x=6, y=4, copies=4, oriented=False)], 1),
    ]
    observed_svc = False
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i, (stock, items, expected) in enumerate(cases):
            instance = dict(objective='bin-packing', bin_types=[stock], item_types=items)
            source = folder / f'case{i}.json'
            source.write_text(json.dumps(instance))
            prefix = folder / f'out{i}'
            args = [str(binary), str(source), str(prefix), '4', 'SVC1']
            process = subprocess.run(args, capture_output=True, text=True, timeout=8)
            assert process.returncode == 0, process.stderr
            result = json.loads(prefix.with_suffix('.json').read_text())
            verify(instance, result, prefix.with_suffix('.csv'))
            assert result['boards'] == expected
            assert result['whole_order_mode'] == 'SVC1'
            assert result['svc_iterations_limit'] == 1
            events = json.loads(prefix.with_suffix('.events.json').read_text())
            labels = [e['algorithm_label'] for e in events if e['algorithm_label']]
            assert all(label.startswith('SVC it 0') for label in labels), labels
            observed_svc |= bool(labels)
            before = prefix.with_suffix('.json').read_bytes()
            assert subprocess.run(args, capture_output=True, timeout=8).returncode != 0
            assert prefix.with_suffix('.json').read_bytes() == before
        assert observed_svc, 'at least one case must reach the SVC path'
        source = folder / 'case0.json'
        p = subprocess.run([str(binary), str(source), str(folder/'bad_mode'), '4', 'UNKNOWN'],
                           capture_output=True, text=True, timeout=8)
        assert p.returncode != 0 and 'mode' in p.stderr
        bad = dict(objective='knapsack', bin_types=[dict(x=10, y=10, copies=1)],
                   item_types=[dict(x=2, y=2, copies=2, oriented=False)])
        source = folder / 'unsupported.json'
        source.write_text(json.dumps(bad))
        p = subprocess.run([str(binary), str(source), str(folder/'bad_input'), '4', 'SVC1'],
                           capture_output=True, text=True, timeout=8)
        assert p.returncode != 0 and 'bin packing' in p.stderr
    print(json.dumps(dict(cases_passed=3, native_svc_observed=True,
                         geometry_checked=True, invalid_inputs_rejected=True,
                         existing_outputs_preserved=True)))


if __name__ == '__main__':
    main()
