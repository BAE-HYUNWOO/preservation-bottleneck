import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("PB_DATA_ROOT", ROOT/"data")).expanduser().resolve()
ARTIFACTS = DATA/"artifacts"
LOCAL = Path(os.environ.get("PB_LOCAL_ROOT", ROOT.parent/"private")).expanduser().resolve()
