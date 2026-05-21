from pyscipopt import Model

from .utils import (
    _move_bounds_to_constraints,
    _get_cons_matrix,
    _create_dual_conss
)


def convert_primal_to_dual_mps(
    primal_path: str,
    dual_path: str
):
    primal_model = Model()
    primal_model.hideOutput()
    primal_model.readProblem(primal_path)

    dual_model = Model()
    dual_model.hideOutput()
    dual_model.setMaximize()

    _move_bounds_to_constraints(primal_model)
    cons_matrix = _get_cons_matrix(primal_model)
    _create_dual_conss(primal_model, dual_model, cons_matrix)
    dual_model.writeProblem(dual_path)
    print(f"Сохранено: {dual_path}")
