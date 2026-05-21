from pyscipopt import Model, quicksum, Variable
import scipy.sparse as sp
from scipy.sparse import csc_array 


def _move_bounds_to_constraints(model: Model):
    primal_var_list = model.getVars()
    for primal_var in primal_var_list:
        primal_var_lb  = primal_var.getLbOriginal()
        primal_var_ub  = primal_var.getUbOriginal()
        is_lb = _is_var_lb(primal_var_lb)
        is_ub = _is_var_ub(primal_var_ub)
        if is_lb and is_ub and _is_equal(primal_var_lb, primal_var_ub):
            model.addCons(primal_var == primal_var_lb, name=f"added_{str(primal_var)}_eq")
            continue
        if is_lb:
            expr = quicksum([primal_var, -primal_var_lb])
            model.addCons(expr >= 0, name=f"added_{str(primal_var)}_lb")
        if is_ub:
            expr = quicksum([primal_var, -primal_var_ub])
            model.addCons(expr <= 0, name=f"added_{str(primal_var)}_ub")


def _is_var_lb(var_lb: float) -> bool:
    return var_lb > -1e20


def _is_var_ub(var_ub: float) -> bool:
    return var_ub < 1e20


def _is_equal(a: float, b: float):
    EPS = 1e-9
    return abs(a - b) < EPS


def _get_cons_matrix(model: Model) -> csc_array:
    model_var_list = model.getVars()
    model_cons_list = model.getConss()
    data, rows, cols = [], [], []
    model_var_to_idx_map = {str(var): var.getIndex() for var in model_var_list}
    for row_idx, model_cons in enumerate(model_cons_list):
        for model_var, model_var_value in model.getValsLinear(model_cons).items():
            data.append(model_var_value)
            rows.append(row_idx)
            cols.append(model_var_to_idx_map[str(model_var)])
    cons_matrix = sp.csr_matrix(
        (data, (rows, cols)),
        shape=(len(model_cons_list), len(model_var_list))
    ).tocsc()
    return cons_matrix

def _create_dual_conss(
    primal_model: Model,
    dual_model: Model,
    cons_matrix: csc_array
):
    primal_var_list = primal_model.getVars()
    primal_cons_to_dual_var_map = _get_primal_cons_to_dual_var_map(
        primal_model,
        dual_model
    )
    primal_cons_list = list(primal_cons_to_dual_var_map.keys())
    for primal_var_idx, primal_var in enumerate(primal_var_list):
        col = cons_matrix[:, primal_var_idx]
        expr = quicksum(
            col.data[cons_col_idx] * primal_cons_to_dual_var_map[primal_cons_list[col.indices[cons_col_idx]]]
            for cons_col_idx in range(len(col.indices))
        )

        primal_var_value = primal_var.getObj()
        primal_var_lb    = primal_var.getLbOriginal()
        primal_var_ub    = primal_var.getUbOriginal()

        is_free     = not _is_var_lb(primal_var_lb) and not _is_var_ub(primal_var_ub)
        is_not_neg  = primal_var_lb == 0 and not _is_var_ub(primal_var_ub)
        is_not_pos  = not _is_var_lb(primal_var_lb)and primal_var_ub == 0

        if is_free: # free var => equal
            dual_model.addCons(expr == primal_var_value, name=f"d_{primal_var_idx}_eq")
        elif is_not_neg: # x >= lb => A^T y <= c
            dual_model.addCons(expr <= primal_var_value, name=f"d_{primal_var_idx}_le")
        elif is_not_pos: # x <= ub => A^T y >= c
            dual_model.addCons(expr >= primal_var_value, name=f"d_{primal_var_idx}_ge")
        else: # A^T y <= c и A^T y >= c => A^T y = c
            dual_model.addCons(expr == primal_var_value, name=f"d_{primal_var_idx}_eq")


def _get_primal_cons_to_dual_var_map(
    primal_model: Model,
    dual_model: Model
) -> dict[str, Variable]:
    dual_var_map: dict[str, Variable] = {}
    primal_cons_list = primal_model.getConss()
    for i, primal_cons in enumerate(primal_cons_list):
        primal_cons_lhs = primal_model.getLhs(primal_cons)
        primal_cons_rhs = primal_model.getRhs(primal_cons)
        if _is_equal(primal_cons_lhs, primal_cons_rhs): # Constraint is like expr == c  =>  y is free,  obj
            primal_var_lb, primal_var_ub, obj = -1e20, 1e20, primal_cons_rhs
            dual_var = dual_model.addVar(
                lb=primal_var_lb, ub=primal_var_ub,
                vtype="C",
                name=f"y_{i}",
                obj=obj
            )
            dual_var_map[primal_cons] = dual_var
            continue
        if _is_cons_lhs(primal_cons_lhs): # Constraint is like expr <= rhs  =>  y >= 0,  obj coeff = rhs
            primal_var_lb, primal_var_ub, obj = 0.0, 1e20, primal_cons_lhs
            dual_var = dual_model.addVar(
                lb=primal_var_lb, ub=primal_var_ub,
                vtype="C",
                name=f"y_{i}",
                obj=obj
            )
            dual_var_map[primal_cons] = dual_var
        else: # Constraint is like expr >= lhs  =>  y <= 0,  obj coeff = lhs
            primal_var_lb, primal_var_ub, obj = -1e20, 0.0, primal_cons_rhs
            dual_var = dual_model.addVar(
                lb=primal_var_lb, ub=primal_var_ub,
                vtype="C",
                name=f"y_{i}",
                obj=obj
            )
            dual_var_map[primal_cons] = dual_var
    return dual_var_map


def _is_cons_lhs(cons_lhs: float) -> bool:
    return cons_lhs > -1e20