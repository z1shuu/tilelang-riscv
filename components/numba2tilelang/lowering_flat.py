# -*- coding: utf-8 -*-
"""S1/S2 lowering（I-21 草稿 v2）：显式**线程绑定**发射，替代两层 T.Parallel。

I-21 问题：188 的发射用两层 `T.Parallel`，后端把外层串行化、内层落 `threadIdx.x`，
`threadIdx.y` 闲置 ⇒ 每地址被 `by` 个线程写同值。
本版改为：`T.Kernel(..., threads=(_bx,_by)) as (bix,biy)` + `T.get_thread_binding(0/1)`，
每个线程直接对应一个 `(x,y)`，无串行展开、无复制；地址/guard/RHS/dtype/factory 合同不变。

仅使用已安装的公开 API：`tilelang.language.get_thread_binding`（`tilelang/language/kernel.py:587`，
183 的 threads 路径已在用）。
"""
from semantic import Unsupported

from flat_param import ExtentRef, FlatParamIR

_GENERATED = frozenset({'shape', 'host_xlen', 'host_ylen', 'pi_len', 'pf_len', 'block',
                        '_tl_shape', '_bx', '_by', '_tl_main', 'bix', 'biy', 'tx', 'ty',
                        '_Y', '_XY', 'T', 'tilelang'})


def _require(cond, message):
    if not cond:
        raise Unsupported('IR 非法: ' + message)


def _check_extent(ref, axis, index):
    return (isinstance(ref, ExtentRef) and ref.tensor == 'p_i'
            and ref.index == index and ref.dtype == 'int64' and axis in ('x', 'y'))


def _binding_index(ir):
    out = {}
    for name, expr in ir.bindings:
        if expr.op != 'read':
            raise Unsupported('IR 非法: 绑定 %s 必须是 read' % name)
        value = expr.value
        if not (isinstance(value, tuple) and len(value) == 2
                and isinstance(value[0], str) and type(value[1]) is int):
            raise Unsupported('IR 非法: 绑定 %s 的 value 必须为 (tensor, int)' % name)
        out[name] = value[1]
    return out


def _check_rhs(expr, slot, binding_index):
    _require(expr.op == 'mul' and len(expr.args) == 2, 'RHS 必须是两因子乘法')
    _require(expr.dtype == 'float64', 'RHS dtype 必须是 float64')
    left, right = expr.args
    _require(right.op == 'cast' and right.dtype == 'float64' and len(right.args) == 1,
             'RHS 必须是 cast(axis)')
    inner = right.args[0]
    _require(inner.op == 'index' and inner.dtype == 'int64'
             and inner.value == ('x', 'y')[slot], 'RHS 轴必须与分量对应（int64）')
    if left.op == 'binding':
        _require(left.value in binding_index, 'RHS 引用了不存在的绑定')
        _require(binding_index[left.value] == 2 + slot,
                 'RHS 绑定 %s 指向 p_f[%s]，与分量 %d 不符'
                 % (left.value, binding_index[left.value], slot))
        _require(left.dtype == 'float64', '绑定 dtype 必须是 float64')
    elif left.op == 'read':
        _require(left.value == ('p_f', 2 + slot), 'RHS 直接读取必须是 p_f[%d]' % (2 + slot))
        _require(left.dtype == 'float64', 'RHS 读取 dtype 必须是 float64')
    else:
        raise Unsupported('IR 非法: RHS 左因子必须是绑定或 p_f 读取')


def validate_ir(ir):
    _require(isinstance(ir, FlatParamIR), '类型不是 FlatParamIR')
    _require(tuple(ir.axes) == ('x', 'y'), '轴必须为 (x, y)')
    _require(ir.output == 'grid', '输出必须是 grid')
    _require(ir.index_dtype == 'int64', 'index_dtype 必须是 int64')
    _require(ir.residual == (), 'residual 必须为空')
    _require(len(ir.guard.terms) == 2, 'guard 必须恰两项')
    seen = {}
    for axis, op, ref in ir.guard.terms:
        _require(op == 'lt', 'guard 比较必须为 <')
        _require(_check_extent(ref, axis, 0 if axis == 'x' else 1), 'guard extent 不符')
        _require(axis not in seen, 'guard 轴重复')
        seen[axis] = ref
    _require(set(seen) == {'x', 'y'}, 'guard 轴必须恰为 x/y')
    _require(tuple(ir.guard.args) == ('x', 'y'), 'GuardIR.args 必须为 (x, y)')
    _require(dict(ir.extents) == seen, 'extents 与 guard 不一致')
    _require(len(ir.stores) == 2, '必须恰两条写回')
    for slot, store in enumerate(ir.stores):
        _require(store.component == slot, 'component 顺序不符')
        _require(store.target == ir.output, '写回目标必须为 grid')
        _require(store.rank == 1, '写回 rank 必须为 1')
        _require(store.store_dtype == 'float64', 'store_dtype 必须是 float64')
        _require(store.rhs_dtype == 'float64', 'rhs_dtype 必须是 float64')
        terms = tuple(store.terms)
        _require(len(terms) == 2 and terms[0] == ('y', 1) and terms[1][0] == 'x'
                 and isinstance(terms[1][1], ExtentRef) and terms[1][1].index == 1
                 and terms[1][1].tensor == 'p_i' and terms[1][1].dtype == 'int64',
                 '地址项必须为 (y, x*p_i[1])')
        if slot == 0:
            _require(store.offset == (), '第 1 条写回不得有 offset')
        else:
            _require(len(store.offset) == 2, '第 2 条写回 offset 必须是两个 extent 之积')
            for pos, ref in enumerate(store.offset):
                _require(isinstance(ref, ExtentRef) and ref.tensor == 'p_i'
                         and ref.dtype == 'int64' and ref.index == pos,
                         '第 2 条写回 offset 第 %d 个 extent 不符' % (pos + 1))
        _check_rhs(store.rhs, slot, _binding_index(ir))
    names = [name for name, _ in ir.bindings]
    _require(len(names) == len(set(names)), '绑定名重复')
    _require(set(ir.consumed) == set(names), 'consumed 未覆盖全部绑定')
    expected = {name: [] for name in names}
    for slot, store in enumerate(ir.stores):
        left = store.rhs.args[0] if store.rhs.op == 'mul' else None
        if left is not None and left.op == 'binding':
            expected.setdefault(left.value, []).append('store%d.rhs' % slot)
    for name in expected:
        expected[name] = tuple(sorted(expected[name]))
    got = {name: tuple(sorted(sites)) for name, sites in ir.consumed.items()}
    _require(got == expected, 'consumed 必须与实际引用逐项相等')
    for name, expr in ir.bindings:
        _require(name not in _GENERATED, 'IR 非法: 绑定名 %s 与生成专用名冲突' % name)
        _require(expr.op == 'read' and expr.dtype == 'float64', '绑定必须是 p_f 只读')
        _require(expr.args == () and expr.offsets == () and expr.scales == ()
                 and expr.indirect is False, 'IR 非法: 绑定 Expr 的附加字段必须为空')
        _require(isinstance(expr.value, tuple) and len(expr.value) == 2
                 and expr.value[0] == 'p_f' and expr.value[1] in (2, 3),
                 '绑定只允许读取 p_f[2]/p_f[3]')
    return True


def _render_expr(expr, bindings):
    if expr.op == 'read':
        tensor, index = expr.value
        return '%s[%d]' % (tensor, index)
    if expr.op == 'binding':
        if expr.value not in bindings:
            raise Unsupported('IR 非法: 未定义绑定 %s' % expr.value)
        return expr.value
    if expr.op == 'index':
        return str(expr.value)
    if expr.op == 'cast':
        return 'T.cast(%s, "%s")' % (_render_expr(expr.args[0], bindings), expr.dtype)
    if expr.op == 'mul':
        return '%s * %s' % (_render_expr(expr.args[0], bindings),
                            _render_expr(expr.args[1], bindings))
    raise Unsupported('IR 非法: 不支持的表达式 op=%r' % (expr.op,))


def _render_guard(ir):
    return ' and '.join('%s < %s[%d]' % (axis, ref.tensor, ref.index)
                        for axis, _op, ref in ir.guard.terms)


FACTORY_HEAD = '''# 由 numba2tilelang 自动生成（flat_param S1/S2 窄通道；IR 驱动；线程绑定发射 v2）
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[], target="cuda",
              pass_configs={"tl.disable_warp_specialized": True},
              compile_flags=["--fmad=false"])
def create_grid_kernel(shape, host_xlen, host_ylen, pi_len, pf_len, block=(16, 16)):
    if type(shape) is not tuple or len(shape) != 1:
        raise ValueError("shape must be a 1-element tuple")
    _tl_shape = tuple(shape)
    if type(_tl_shape[0]) is not int or type(_tl_shape[0]) is bool or _tl_shape[0] <= 0:
        raise ValueError("shape[0] must be a positive int")
    if type(block) is not tuple or len(block) != 2:
        raise ValueError("block must be a 2-element tuple")
    _bx, _by = block
    for _name, _v in (("block[0]", _bx), ("block[1]", _by),
                      ("host_xlen", host_xlen), ("host_ylen", host_ylen)):
        if type(_v) is not int or type(_v) is bool or _v <= 0:
            raise ValueError("%s must be a positive int" % _name)
    for _name, _v in (("pi_len", pi_len), ("pf_len", pf_len)):
        if type(_v) is not int or type(_v) is bool:
            raise ValueError("%s must be an int" % _name)
    if pi_len < 2:
        raise ValueError("pi_len must be >= 2")
    if pf_len < 4:
        raise ValueError("pf_len must be >= 4")
    if _tl_shape[0] != 2 * host_xlen * host_ylen:
        raise ValueError("shape[0] must equal 2*host_xlen*host_ylen")
    _int64_max = (1 << 63) - 1
    if 2 * host_xlen * host_ylen > _int64_max:
        raise ValueError("2*host_xlen*host_ylen overflows int64")
    for _name, _v in (("host_xlen", host_xlen), ("host_ylen", host_ylen),
                      ("shape[0]", _tl_shape[0]), ("pi_len", pi_len), ("pf_len", pf_len)):
        if _v > _int64_max:
            raise ValueError("%s exceeds int64" % _name)

    @T.prim_func
    def _tl_main(grid: T.Tensor((_tl_shape[0],), "float64"),
                 p_i: T.Tensor((pi_len,), "int64"),
                 p_f: T.Tensor((pf_len,), "float64")):
        with T.Kernel(T.ceildiv(host_xlen, _bx), T.ceildiv(host_ylen, _by),
                      threads=(_bx, _by)) as (bix, biy):
            tx = T.get_thread_binding(0)
            ty = T.get_thread_binding(1)
            x = T.cast(bix, "int64") * T.cast(_bx, "int64") + T.cast(tx, "int64")
            y = T.cast(biy, "int64") * T.cast(_by, "int64") + T.cast(ty, "int64")
            if %GUARD%:
'''


def lower_flat_param(ir):
    """唯一发射入口：IR → 源码文本（线程绑定版）。"""
    validate_ir(ir)
    bindings = {name for name, _ in ir.bindings}
    head = FACTORY_HEAD.replace('%GUARD%', _render_guard(ir))
    lines = [head[:-1] if head.endswith(chr(10)) else head]
    indent = ' ' * 16
    lines.append(indent + '_Y = p_i[1]')
    lines.append(indent + '_XY = T.cast(p_i[0], "int64") * T.cast(p_i[1], "int64")')
    for name, expr in ir.bindings:
        lines.append(indent + '%s = %s' % (name, _render_expr(expr, bindings)))
    for store in ir.stores:
        address = 'y + x * _Y' + (' + _XY' if store.offset else '')
        rhs = _render_expr(store.rhs, bindings)
        lines.append(indent + '%s[%s] = T.cast(%s, "%s")'
                     % (store.target, address, rhs, store.rhs_dtype))
    lines.append('    return _tl_main')
    return '\n'.join(lines) + '\n'
