import sys
from pathlib import Path

dependencies = ['torch', 'numpy', 'scipy']


def scope(key='gfie-official-42', directory='checkpoints'):
    """Load a checksum-verified SCOPE model in evaluation mode."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
    try:
        from scope.weights import fetch, load_model
        return load_model(fetch(key, directory))
    finally:
        sys.path.pop(0)
