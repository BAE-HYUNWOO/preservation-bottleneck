import importlib as _importlib
import sys as _sys
_module = _importlib.import_module(__package__.rsplit('.', 1)[0] + '.preservation_bottleneck.adaptive' if '.' in __package__ else 'preservation_bottleneck.adaptive')
_sys.modules[__name__] = _module
