try:
    from config_local import GRAINE
except ModuleNotFoundError:
    GRAINE = 42
