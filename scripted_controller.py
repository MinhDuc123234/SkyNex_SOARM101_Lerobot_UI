"""Read SkyNex's built-in scripted simulator controller descriptor."""
import pickle
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACT = ROOT / 'models' / 'builtin' / 'pick_place_sim.pt'
FORMAT = 'skynex.scripted-pick-place.v1'


class _PlainData(pickle.Unpickler):
    """The descriptor holds only plain values; anything else is refused."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'{module}.{name}')


def _read_descriptor(path):
    """Read the small dict inside the .pt without importing torch (the first import can take over 30 s)."""
    try:
        with zipfile.ZipFile(path) as archive:
            name = next(n for n in archive.namelist() if n.endswith('/data.pkl'))
            with archive.open(name) as stream:
                return _PlainData(stream).load()
    except (zipfile.BadZipFile, StopIteration, pickle.UnpicklingError, EOFError):
        return None


def validate_artifact():
    if not ARTIFACT.is_file():
        raise ValueError('Không tìm thấy file bộ điều khiển gắp–thả .pt.')
    payload = _read_descriptor(ARTIFACT)
    if not isinstance(payload, dict) or payload.get('format') != FORMAT or payload.get('target') != 'mujoco':
        raise ValueError('File bộ điều khiển .pt không hợp lệ.')
    return payload
