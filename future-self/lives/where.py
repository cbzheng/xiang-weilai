"""Where the data live: outside the repository, in the folder that LIFE_HOME names."""
import os

HOME = os.environ.get("LIFE_HOME", "/home/user/lifework")
DATA = os.environ.get("LIFE_DATA", f"{HOME}/data")
OPEN = f"{DATA}/open"
