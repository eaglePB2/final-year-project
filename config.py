import os
from pathlib import Path

# 1. The Single Source of Truth
ROOT_DIR = Path(__file__).parent.absolute()

# 2. Read-Only Data
DATA_DIR = ROOT_DIR / 'data'
UA_DETRAC_DIR = DATA_DIR / 'UA-DETRAC'
DAWN_DIR = DATA_DIR / 'dawn'

# 3. configuration
CONFIG_DIR = ROOT_DIR / 'configs'

# 4. source code / benchmark
SRC_DIR = ROOT_DIR / 'src'

# 5. Experimental Result
OUTPUT_DIR = ROOT_DIR / 'outputs'
YOLO_OUT = OUTPUT_DIR / 'ultralytics'
MMDET_OUT = OUTPUT_DIR / 'mmdetection'

# 6. Gives error if directory is not found
assert DATA_DIR.exists(), f"Fatal Error: Data directory not found at {DATA_DIR}"