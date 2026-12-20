from src.common.envcheck import check as _check  # refuses a numpy that computes in place (Python 3.14 + numpy < 2.3.1)

_check()
