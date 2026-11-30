class Adjoint:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Adjoint requires a discrete reverse transition; see docs/search/action.md."
        )
