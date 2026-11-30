"""Check the unmodified release source against the import manifest."""
import hashlib
import json
from pathlib import Path


def main():
    project = Path(__file__).resolve().parents[2]
    folder = project / 'third_party/packingsolver-0.1.1397'
    manifest = json.loads((folder.parent / 'packingsolver-0.1.1397.provenance.json').read_text())
    actual = {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in folder.rglob('*') if p.is_file()}
    if actual != manifest['files']:
        differences = sorted(set(actual) ^ set(manifest['files']))
        differences += sorted(p for p in actual.keys() & manifest['files'].keys()
                              if actual[p] != manifest['files'][p])
        raise RuntimeError('vendored release differs: ' + ', '.join(differences))
    print(json.dumps(dict(version=manifest['version'], verified_files=len(actual), unmodified=True)))


if __name__ == '__main__':
    main()
