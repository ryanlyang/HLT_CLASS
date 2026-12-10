"""Bind restored original bytes without rewriting historical source provenance."""
from pathlib import Path

from hlt_classification.data.cache_contracts import validate_content_hash
from hlt_classification.luka_fullstat import data
from . import contracts as c


def inventory(foundation):
    return [{k: record[k] for k in ('path', 'bytes', 'sha256')}
            for record in foundation['files']]


def bind(container, *, original_container, foundation):
    path = Path(container)
    if not path.is_absolute():
        raise ValueError('Raw container must be absolute')
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise ValueError('Raw container must be a directory')
    for i, record in enumerate(foundation['files'], 1):
        print(f'Authenticating original raw file {i}/{len(foundation["files"])}: '
              + record['path'], flush=True)
        data.authenticate_source(path, record)
    return c.artifact('RAW_SOURCE_BINDING',
        parents=dict(foundation=foundation['content_hash']),
        original_container=str(original_container), container=str(path),
        files=inventory(foundation), particle_decoding_performed=False)


def verify(binding, *, container, original_container, foundation):
    """Check location/identity binding; inference independently rehashes all bytes."""
    validate_content_hash(binding, expected_contract=c.PREFIX+'RAW_SOURCE_BINDING/v1')
    path = Path(container)
    if (binding['parents'] != dict(foundation=foundation['content_hash'])
            or binding['files'] != inventory(foundation)
            or binding['original_container'] != str(original_container)
            or binding['container'] != str(path)
            or not path.is_absolute() or str(path.resolve(strict=True)) != str(path)
            or binding['particle_decoding_performed'] is not False):
        raise ValueError('Original raw-source binding differs')
    # Detect missing files and path substitutions before a submission or worker
    # starts. Hashing 24 GiB is done at registration and by inference, rather
    # than repeated for each scheduler dry-review call.
    from hlt_classification.luka_fullstat.data import source_path
    for record in foundation['files']:
        raw, _ = source_path(path/'raw', record['path'])
        if raw.stat().st_size != record['bytes']:
            raise ValueError('Original raw-source size differs')
