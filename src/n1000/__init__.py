"""1000 networks: a thousand synthetic networks of exactly a thousand nodes, each with ground truth."""
CORPUS = "n1000-v1"  # root of every seed name: changing it changes every network
N = 1000
M = 4000   # links in every network (within 1%): mean degree 8, four links per node
__version__ = "0.1.0"

from .net import Net  # noqa: E402,F401
from .load import load  # noqa: E402,F401
