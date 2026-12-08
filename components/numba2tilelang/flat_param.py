# -*- coding: utf-8 -*-
"""S1/S2 flat_param 窄通道——真实 §6 IR 捕获（186 原型，CPU 开发中）。

本模块只做两件事：
  1) `validate_args` / `check_signature`：参数级与签名一致性校验（§3/§5）；
  2) `capture(body, spec, meta) -> FlatParamIR`：在**已解析的 kernel body** 上构建 IR，
     不重新 `ast.parse(src)`、不再次内联。

发射在 `lowering_flat.lower_flat_param(ir)`：只读 IR，不读源码文本。
"""
import ast
from dataclasses import dataclass

from semantic import Expr, Unsupported

WANT_DTYPES = {'p_i': 'int64', 'p_f': 'float64', 'grid': 'float64'}
# v4 §9 的生成专用名（源不得用作绑定；187 起完整覆盖，含 _Y/_XY/bix/biy/tx/ty）
GENERATED_NAMES = frozenset({
    'shape', 'host_xlen', 'host_ylen', 'pi_len', 'pf_len', 'block', '_tl_shape',
    '_bx', '_by', '_tl_main', 'bix', 'biy', 'tx', 'ty', '_Y', '_XY', 'T', 'tilelang',
})
DTYPES = {'float64': 'float64', 'int64': 'int64'}


# ───────────────────────── IR（§6） ─────────────────────────

@dataclass(frozen=True)
class ExtentRef:
    tensor: str
    index: int
    dtype: str


@dataclass(frozen=True)
class GuardIR:
    terms: tuple      # (('x','lt',ExtentRef), ('y','lt',ExtentRef))
    args: tuple       # ('x','y')


@dataclass(frozen=True)
class StoreIR:
    component: int
    target: str
    rank: int
    terms: tuple      # (('y',1), ('x',ExtentRef('p_i',1)))
    offset: tuple     # () 或 (ExtentRef('p_i',0), ExtentRef('p_i',1))
    rhs: Expr
    rhs_dtype: str
    store_dtype: str


@dataclass(frozen=True)
class FlatParamIR:
    axes: tuple
    extents: dict
    guard: GuardIR
    stores: tuple
    bindings: tuple           # ((name, Expr), …) 按语句顺序
    consumed: dict            # name -> ('store0.rhs'|'store1.rhs'|'addr0'|'addr1', …)
    residual: tuple
    output: str
    index_dtype: str


# ───────────────────────── 参数级（§3/§5） ─────────────────────────

def validate_args(tensor_types, flat_param, scalar_types, execution, precision,
                  autotune, gemm_policy, scoped_output_tile, scoped_output_interchange,
                  scoped_leaf_policy):
    if type(flat_param) is not dict:
        raise ValueError('flat_param must be a dict')
    if not flat_param:
        raise ValueError('flat_param must not be empty')
    for key, value in flat_param.items():
        if type(key) is not str:
            raise ValueError('flat_param keys must be strings')
        if type(value) is bool or type(value) is not int:
            raise ValueError('flat_param values must be int')
        if value < 0:
            raise ValueError('flat_param values must be non-negative')
    if set(flat_param) != {'x', 'y'} or flat_param != {'x': 0, 'y': 1}:
        raise ValueError("flat_param must be exactly {'x': 0, 'y': 1}")
    if not tensor_types:
        raise ValueError('flat_param requires tensor_types')
    if set(tensor_types) != {'p_i', 'p_f', 'grid'}:
        missing = sorted({'p_i', 'p_f', 'grid'} - set(tensor_types))
        extra = sorted(set(tensor_types) - {'p_i', 'p_f', 'grid'})
        parts = []
        if missing:
            parts.append('缺少 ' + ', '.join(missing))
        if extra:
            parts.append('多出 ' + ', '.join(str(x) for x in extra))
        raise ValueError('tensor_types 形参不匹配（需恰为 p_i/p_f/grid）：' + '；'.join(parts))
    if (tensor_types.get('p_i'), tensor_types.get('p_f'), tensor_types.get('grid')) != \
            ('int64', 'float64', 'float64'):
        raise ValueError('tensor_types must be p_i:int64, p_f:float64, grid:float64')
    if scalar_types is not None:
        raise ValueError('flat_param does not accept scalar_types')
    if execution != 'optimized':
        raise ValueError("flat_param requires execution='optimized'")
    if precision != 'strict':
        raise ValueError("flat_param requires precision='strict'")
    if autotune is not False:
        raise ValueError('flat_param does not accept autotune')
    if gemm_policy != 'tf32' or scoped_output_tile != 1 or scoped_output_interchange is not False \
            or scoped_leaf_policy != 'serial':
        raise ValueError('flat_param does not accept non-default optimization options')


def check_signature(spec, tensor_types):
    """§5：源静态签名与注入 dtype 的逐名一致性（错误里指明名字）。"""
    params = list(getattr(spec, 'params', []) or [])
    declared_tt = dict(tensor_types or {})
    if set(params) != set(WANT_DTYPES):
        raise ValueError('源码张量形参必须恰为 grid, p_i, p_f（实际: %s）' % ', '.join(params))
    missing = sorted(name for name in WANT_DTYPES if name not in declared_tt)
    if missing:
        raise ValueError('tensor_types 缺少形参: ' + ', '.join(missing))
    extra = sorted(name for name in declared_tt if name not in WANT_DTYPES)
    if extra:
        raise ValueError('tensor_types 声明了源码未声明的形参: ' + ', '.join(extra))
    signed = dict(getattr(spec, 'tensor_dtypes', {}) or {})
    for name, want in WANT_DTYPES.items():
        if name in signed and signed[name] != want:
            raise ValueError('tensor_types 与源码签名冲突: %s（源码 %s vs 注入 %s）'
                             % (name, signed[name], want))
    merged = dict(signed)
    for name, dtype in WANT_DTYPES.items():
        merged.setdefault(name, dtype)
    spec.tensor_dtypes = merged
    return merged


# ───────────────────────── 语句工具 ─────────────────────────

def _is_docstring(stmt):
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str))


def _grid_unpack(stmt, axes):
    """`x, y = cuda.grid(2)`（extract_guard 之后仍保留首句）。"""
    return (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Tuple)
            and len(stmt.targets[0].elts) == 2
            and all(isinstance(e, ast.Name) for e in stmt.targets[0].elts)
            and tuple(e.id for e in stmt.targets[0].elts) == tuple(axes)
            and isinstance(stmt.value, ast.Call)
            and ast.unparse(stmt.value).replace(' ', '') == 'cuda.grid(2)')


def _extent(node):
    """`p_i[k]`（k 为字面常量）→ ExtentRef('p_i', k, 'int64')。"""
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            and node.value.id == 'p_i' and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is int):
        return ExtentRef('p_i', int(node.slice.value), 'int64')
    return None



def _reject_float_shadow(tree):
    """收集模块级把名字绑定到 float 的写法：Assign/Import/ImportFrom/def/class/with-as/except-as。"""
    if tree is None:
        return
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                targets.extend(n.id for n in ast.walk(tgt) if isinstance(n, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            targets.extend(a.asname or a.name.split('.')[0] for a in node.names)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            targets.append(node.name)
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars is not None:
                    targets.extend(n.id for n in ast.walk(item.optional_vars)
                                   if isinstance(n, ast.Name))
        elif isinstance(node, ast.Try):
            for handler in node.handlers:
                if handler.name:
                    targets.append(handler.name)
        if 'float' in targets:
            raise Unsupported('内建 float 被重绑定')


def _pf_index(node):
    """`p_f[k]`（k 为字面常量）→ k，否则 None。"""
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            and node.value.id == 'p_f' and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is int):
        return int(node.slice.value)
    return None


def _flatten_and(node, out=None):
    out = [] if out is None else out
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        for value in node.values:
            _flatten_and(value, out)
    else:
        out.append(node)
    return out


def _guard_terms_from_if(stmt, axes):
    """`if not (0<=x and x<p_i[0] and 0<=y and y<p_i[1]): return` → GuardIR。"""
    if not (isinstance(stmt, ast.If) and len(stmt.body) == 1
            and isinstance(stmt.body[0], ast.Return) and stmt.body[0].value is None
            and not stmt.orelse):
        return None
    test = stmt.test
    if not (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)):
        return None
    wanted = {}
    for comp in _flatten_and(test.operand):
        if not (isinstance(comp, ast.Compare) and len(comp.ops) == 1
                and len(comp.comparators) == 1):
            return None
        left, op, right = comp.left, comp.ops[0], comp.comparators[0]
        if isinstance(op, ast.LtE) and isinstance(left, ast.Constant) and left.value == 0 \
                and isinstance(right, ast.Name) and right.id in axes:
            continue                                    # 下界 0<=axis：由 grid 非负保证
        if isinstance(op, ast.Lt) and isinstance(left, ast.Name) and left.id in axes:
            ref = _extent(right)
            if ref is None:
                return None
            axis = left.id
            want_index = 0 if axis == axes[0] else 1
            if ref.index != want_index:
                return None
            if axis in wanted:
                return None
            wanted[axis] = ref
            continue
        return None
    if set(wanted) != set(axes):
        return None
    terms = tuple((axis, 'lt', wanted[axis]) for axis in axes)
    return GuardIR(terms=terms, args=tuple(axes))


def _guard_terms_from_text(text, axes):
    """`spec.guard` 文本形式（extract_guard 已剥离下界）：`x < p_i[0] and y < p_i[1]`。"""
    if not text:
        return None
    try:
        node = ast.parse(text, mode='eval').body
    except SyntaxError:
        return None
    wanted = {}
    for comp in _flatten_and(node):
        if not (isinstance(comp, ast.Compare) and len(comp.ops) == 1
                and len(comp.comparators) == 1):
            return None
        left, op, right = comp.left, comp.ops[0], comp.comparators[0]
        if not (isinstance(op, ast.Lt) and isinstance(left, ast.Name) and left.id in axes):
            return None
        ref = _extent(right)
        if ref is None:
            return None
        want_index = 0 if left.id == axes[0] else 1
        if ref.index != want_index or left.id in wanted:
            return None
        wanted[left.id] = ref
    if set(wanted) != set(axes):
        return None
    return GuardIR(terms=tuple((axis, 'lt', wanted[axis]) for axis in axes), args=tuple(axes))


def _names_used(node):
    """表达式中作为**值**被读取的名字；调用目标名（如内建 float）不算绑定使用。"""
    funcs = {id(n.func) for n in ast.walk(node)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return {n.id for n in ast.walk(node)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and id(n) not in funcs}


def _literal_int(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _parse_address(node, axes):
    """地址表达式 → (terms, offset)；只允许 §8 批准的三类规范化。"""
    terms = {}
    offset = []
    for item in _add_terms(node):
        parsed = _parse_term(item, axes)
        if parsed is None:
            return None
        kind, payload = parsed
        if kind == 'drop':
            continue
        if kind == 'axis':
            axis, factor = payload
            if axis in terms:
                return None
            terms[axis] = factor
        else:
            offset.extend(payload)
    if set(terms) != set(axes):
        return None
    ordered = tuple((axis, terms[axis]) for axis in ('y', 'x'))   # §6 规范顺序
    return ordered, tuple(offset)


def _add_terms(node, out=None):
    out = [] if out is None else out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        _add_terms(node.left, out)
        _add_terms(node.right, out)
    else:
        out.append(node)
    return out


def _mul_factors(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _mul_factors(node.left) + _mul_factors(node.right)
    return [node]


APPROVED_PI_INDEXES = (0, 1)


def _pure_factor(node, axes):
    """§8 批准的纯因子：字面 int / 轴名 / `p_i[0]`/`p_i[1]`。

    723 §5：零乘折叠前必须证明**读取本身合法**——只批准 pi_len>=2 合同下存在的两个元素，
    不能把任意 `p_i[k]`（如 p_i[2]）当作可消去的纯因子。
    """
    if _literal_int(node) is not None:
        return True
    if isinstance(node, ast.Name) and node.id in axes:
        return True
    ref = _extent(node)
    return ref is not None and ref.index in APPROVED_PI_INDEXES


def _parse_term(node, axes):
    """单项：axis / axis*p_i[k] / p_i[k]*axis / p_i[k]*p_i[m] / 字面 0|1 折叠。

    187（C5）：**先证明所有因子都是已批纯表达式**，再做字面 0/1 折叠——
    不得因为乘 0 就消掉调用或其它可能有副作用/未批准形态的因子。
    """
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        factors = _mul_factors(node)
        if not all(_pure_factor(f, axes) for f in factors):
            return None
        zero = [f for f in factors if _literal_int(f) == 0]
        if zero:
            return ('drop', None)
        factors = [f for f in factors if _literal_int(f) != 1]
        if len(factors) == 1:
            return _parse_term(factors[0], axes)
        axis_f = [f for f in factors if isinstance(f, ast.Name) and f.id in axes]
        refs = [r for r in (_extent(f) for f in factors) if r is not None]
        if len(factors) == 2 and len(axis_f) == 1 and refs:
            return ('axis', (axis_f[0].id, refs[0]))
        if len(factors) == 2 and not axis_f and len(refs) == 2:
            # C2：乘序交换在**捕获阶段**规范化为 (p_i[0], p_i[1])，
            # 使交换写法的输入进入同一 IR（lowering 只接受规范顺序）。
            return ('offset', tuple(sorted(refs, key=lambda r: r.index)))
        return None
    if isinstance(node, ast.Name) and node.id in axes:
        return ('axis', (node.id, 1))
    return None


def _expect_terms(terms, axes):
    """期望：y:1 与 x:ExtentRef(p_i,1)。"""
    mapping = dict(terms)
    if set(mapping) != set(axes):
        return False
    if mapping.get('y') != 1:
        return False
    xref = mapping.get('x')
    return isinstance(xref, ExtentRef) and xref.tensor == 'p_i' and xref.index == 1


def _parse_rhs(node, axes, defs, use_index, component):
    """RHS 必须是 `<f_binding> * float(<axis>)`，且 binding 绑定到 p_f[2+component]。"""
    factors = _mul_factors(node) if isinstance(node, ast.BinOp) else [node]
    if len(factors) != 2:
        return None
    axis = axes[component]
    casts = [f for f in factors
             if isinstance(f, ast.Call) and isinstance(f.func, ast.Name)
             and f.func.id == 'float' and len(f.args) == 1 and not f.keywords]
    if len(casts) != 1:
        return None
    cast = casts[0]
    if not (isinstance(cast.args[0], ast.Name) and cast.args[0].id == axis):
        return None
    other = factors[1] if factors[0] is cast else factors[0]
    # ① 经本地绑定（`lsx`）：按**使用处的绑定身份**取值
    if isinstance(other, ast.Name) and other.id in defs:
        def_index, def_value = defs[other.id]
        if def_index > use_index:
            return None
        index = _pf_index(def_value)
        if index != 2 + component:
            return None
        operand = Expr('binding', value=other.id, dtype='float64')
        value = Expr('mul', (operand, Expr('cast',
                                           (Expr('index', value=axis, dtype='int64'),),
                                           dtype='float64')), dtype='float64')
        return value, other.id
    # ② 直接读取 `p_f[k]`
    index = _pf_index(other)
    if index != 2 + component:
        return None
    value = Expr('mul',
                 (Expr('read', value=('p_f', index), dtype='float64'),
                  Expr('cast', (Expr('index', value=axis, dtype='int64'),), dtype='float64')),
                 dtype='float64')
    return value, None


# ───────────────────────── 捕获 ─────────────────────────

def capture(body, spec, meta=None):
    """唯一捕获函数：在既有解析结果上构建 §6 IR（不重解析 src）。"""
    axes = tuple(getattr(spec, 'idx_vars', ()) or ())
    if len(axes) != 2 or axes != ('x', 'y'):
        raise Unsupported('flat_param 仅支持 cuda.grid(2) 的 x, y 轴（实际: %s）' % (axes,))
    params = list(getattr(spec, 'params', []) or [])
    if set(params) != set(WANT_DTYPES):
        raise Unsupported('形参必须恰为 grid, p_i, p_f（实际: %s）' % ', '.join(params))

    if int(getattr(spec, 'grid_dims', 0) or 0) != 2:
        raise Unsupported('flat_param 需要 cuda.grid(2)（grid_dims=%r）'
                          % (getattr(spec, 'grid_dims', None),))
    stmts = [s for s in body if not _is_docstring(s)]
    # 解析管线已把 `x, y = cuda.grid(2)` 取走（记为 spec.idx_vars）；若仍在 body 里则跳过。
    if stmts and _grid_unpack(stmts[0], axes):
        stmts = stmts[1:]

    meta = meta or {}
    # §9：模块级把 `float` 重绑定（含 with-as / except-as）也算遮蔽，必须拒绝。
    _reject_float_shadow(meta.get('module_tree'))
    guard_text = meta.get('guard_text') or getattr(spec, 'guard', '') or ''
    guard = _guard_terms_from_text(guard_text, axes)
    if stmts and isinstance(stmts[0], ast.If):
        if_guard = _guard_terms_from_if(stmts[0], axes)
        if if_guard is None:
            raise Unsupported('guard 必须等价于完整有效域（0<=x<p_i[0] 且 0<=y<p_i[1]）')
        guard = guard or if_guard
        stmts = stmts[1:]
    if guard is None:
        raise Unsupported('缺少完整有效域 guard（0<=x<p_i[0] 且 0<=y<p_i[1]）')
    extents = {term[0]: term[2] for term in guard.terms}

    defs = {}          # name -> (stmt_index, value_ast)
    ordered = []       # ((name, Expr), …)
    stores = []        # (stmt_index, ast.Assign)
    residual = []
    for index, stmt in enumerate(stmts):
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)):
            name = stmt.targets[0].id
            if name in axes or name in WANT_DTYPES:
                raise Unsupported('角色名被重绑定: %s' % name)
            # §9 生成专用名（187：补齐 _Y/_XY/bix/biy/tx/ty 等，不得被源用作绑定；不做自动改名）
            if name in GENERATED_NAMES:
                raise Unsupported('生成专用名与源绑定冲突: %s' % name)
            if name == 'float':
                raise Unsupported('内建 float 被重绑定')
            if name in defs:
                raise Unsupported('绑定名被重复定义: %s（第 %d 条与第 %d 条）'
                                  % (name, defs[name][0], index))
            defs[name] = (index, stmt.value)
            ordered.append((name, stmt.value))
            continue
        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Subscript)):
            stores.append((index, stmt))
            continue
        residual.append(ast.unparse(stmt))
    if residual:
        raise Unsupported('只允许纯标量绑定与两条写回（多余语句: %s）' % residual[0])
    if len(stores) != 2:
        raise Unsupported('必须恰好两条写回（实际 %d 条）' % len(stores))

    # 使用位置检查：每个 Load 名字必须是形参、轴名或已定义绑定（且先定义后使用）
    consumed = {name: [] for name in defs}
    store_ir = []
    for slot, (index, stmt) in enumerate(stores):
        target = stmt.targets[0]
        if not (isinstance(target.value, ast.Name) and target.value.id == 'grid'):
            raise Unsupported('写回目标必须是 grid')
        if isinstance(target.slice, ast.Slice):
            raise Unsupported('写回必须是单下标')
        for node in (target.slice, stmt.value):
            for name in _names_used(node):
                if name in WANT_DTYPES or name in axes:
                    continue
                if name not in defs:
                    raise Unsupported('未定义的名字: %s' % name)
                if defs[name][0] > index:
                    raise Unsupported('先用后定义: %s' % name)
                if name not in consumed:
                    consumed[name] = []
        address = _parse_address(target.slice, axes)
        if address is None:
            raise Unsupported('地址必须为 y + x*p_i[1]（第二条再加 p_i[0]*p_i[1]）')
        terms, offset = address
        if not _expect_terms(terms, axes):
            raise Unsupported('地址项必须为 y 与 x*p_i[1]')
        if (slot == 0 and offset != ()) or (slot == 1 and
                                             not (len(offset) == 2 and
                                                  {r.index for r in offset} == {0, 1})):
            raise Unsupported('第 %d 条写回的偏移不符合 §8' % (slot + 1))
        parsed_rhs = _parse_rhs(stmt.value, axes, defs, index, slot)
        if parsed_rhs is None:
            raise Unsupported('RHS 必须严格为 p_f[%d]*float(%s)（经本地绑定或直接读取）'
                              % (2 + slot, axes[slot]))
        rhs, used_binding = parsed_rhs
        if used_binding is not None:
            consumed[used_binding].append('store%d.rhs' % slot)
        for name in _names_used(target.slice):
            if name in consumed:
                consumed[name].append('addr%d' % slot)
        store_ir.append(StoreIR(component=slot, target='grid', rank=1, terms=terms,
                                offset=offset, rhs=rhs, rhs_dtype='float64',
                                store_dtype='float64'))

    for name, sites in consumed.items():
        if not sites:
            raise Unsupported('纯绑定未被消费: %s' % name)
    bindings = []
    for name, value in ordered:
        index = _pf_index(value)
        if index is None:
            raise Unsupported('纯绑定只允许 p_f[k] 形态: %s' % name)
        bindings.append((name, Expr('read', value=('p_f', index), dtype='float64')))

    return FlatParamIR(axes=axes, extents=extents, guard=guard, stores=tuple(store_ir),
                       bindings=tuple(bindings),
                       consumed={k: tuple(v) for k, v in consumed.items()},
                       residual=(), output='grid', index_dtype='int64')
