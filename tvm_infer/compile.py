import ctypes
import os
import hashlib
import logging
from functools import lru_cache
from pathlib import Path

import tvm
from tvm.script import tirx as T


def load_runtime():
    directory = Path(os.environ['VMAMBA_TVM_LIBDIR'])
    for library in ('libtvm_runtime_cuda12.so', 'libtvm_cublas12.so'):
        ctypes.CDLL(str(directory / library), ctypes.RTLD_GLOBAL)
    if not tvm.cuda(0).exist:
        raise RuntimeError('TVM CUDA runtime unavailable')
    return tvm.get_global_func('tvm.contrib.cublas.matmul'), tvm.get_global_func('tvm.contrib.cublas.batch_matmul')


def compile_kernel(func):
    target = tvm.target.Target({'kind': 'cuda', 'arch': 'sm_120'})
    name = str(func.attrs['global_symbol'])
    ex = tvm.compile(tvm.IRModule({name: func}), target=target)
    source = ex.mod.imports[0].inspect_source('cuda')
    lines = [s.strip() for s in source.splitlines() if '__global__' in s or 'acc[' in s or 'nearbyint' in s]
    logging.info('CUDA source %s sha256=%s\n%s', name, hashlib.sha256(source.encode()).hexdigest(),
                 '\n'.join(lines[:5]))
    return ex[name]


def encode(value, scale, zp):
    ratio = T.call_pure_extern('float32', '__fdiv_rn', value, scale)
    q = T.Cast('uint8', T.min(T.max(T.nearbyint(ratio) + T.float32(zp), 0.0), 255.0))
    return T.int8(T.int32(q) - 128)


@lru_cache(None)
def pack_kernel(kernel, stride, pad, src, integer, flat=False, strides=None, shape=None, quant=None):
    fixed_scale, fixed_zp = quant if quant is not None else (1.0, 0)
    dtype = 'int8' if integer else 'float16'
    h, w, c, oh, ow, k = shape or tuple(tvm.tirx.Var(name, 'int32') for name in ('h', 'w', 'c', 'oh', 'ow', 'k'))

    lanes = 4 if integer and strides is None and shape and c % 4 == 0 and k % 4 == 0 else 1
    chunks = k // lanes

    @T.prim_func
    def pack(x: T.handle, y: T.handle, scale: T.float32, zp: T.int32):
        sx = T.meta_var(T.float32(fixed_scale) if quant is not None else scale)
        zero = T.meta_var(T.int32(fixed_zp) if quant is not None else zp)
        b = T.int32()
        X = T.match_buffer(x, (b, oh, ow, k) if flat else (b, h, w, c), src, strides=strides)
        Y = T.match_buffer(y, (b, oh, ow, k), dtype)
        for block in T.thread_binding(T.ceildiv(b * oh * ow * chunks, 256), thread='blockIdx.x'):
            for lane in T.thread_binding(256, thread='threadIdx.x'):
                i = block * 256 + lane
                if i < b * oh * ow * chunks:
                    n, row, col = i // (oh * ow * chunks), i // (ow * chunks) % oh, i // chunks % ow
                    base = (i % chunks) * lanes
                    values = T.alloc_local((lanes,), src)
                    packed = T.alloc_local((lanes,), dtype)
                    if flat:
                        for j in T.vectorized(lanes):
                            values[j] = X[n, row, col, base + j]
                    else:
                        ih = row * stride + base // (kernel * c) - pad
                        iw = col * stride + base // c % kernel - pad
                        for j in T.vectorized(lanes):
                            values[j] = T.if_then_else(
                                base < kernel * kernel * c and 0 <= ih and ih < h and 0 <= iw and iw < w,
                                X[n, ih, iw, base % c + j], T.Cast(src, 0))
                    # Vectorize only the memory traffic; encode rounds each FP32 division separately.
                    for j in T.unroll(lanes):
                        if integer:
                            packed[j] = encode(T.float32(values[j]), sx, zero)
                        else:
                            packed[j] = T.float16(T.float32(values[j]))
                    for j in T.vectorized(lanes):
                        Y[n, row, col, base + j] = packed[j]
    return compile_kernel(pack)


@lru_cache(None)
def output_kernel(integer, shape=None, reverse=False):
    dtype = 'int32' if integer else 'float32'

    g, n, padded = shape or tuple(tvm.tirx.Var(name, 'int32') for name in ('g', 'n', 'padded'))

    lanes = 4 if integer and shape and n % 4 == 0 and padded % 4 == 0 else 1
    chunks = n // lanes

    @T.prim_func
    def finish(acc: T.handle, corr: T.handle, scale: T.handle, bias: T.handle, y: T.handle):
        m = T.int32()
        A = T.match_buffer(acc, (g, m, padded), dtype)
        C = T.match_buffer(corr, (g, n), 'int32')
        S = T.match_buffer(scale, (g, n), 'float32')
        B = T.match_buffer(bias, (g, n), 'float32')
        Y = T.match_buffer(y, (g, m, n), 'float16')
        for block in T.thread_binding(T.ceildiv(g * m * chunks, 256), thread='blockIdx.x'):
            for lane in T.thread_binding(256, thread='threadIdx.x'):
                bx = T.meta_var(T.ceildiv(g * m * chunks, 256) - 1 - block if reverse else block)
                i = T.meta_var(bx * 256 + lane)
                if i < g * m * chunks:
                    group = T.meta_var(i // (m * chunks))
                    row = T.meta_var(i // chunks % m)
                    base = T.meta_var((i % chunks) * lanes)
                    for j in T.vectorized(lanes):
                        if integer:
                            Y[group, row, base + j] = T.float16(T.float32(A[group, row, base + j] + C[group, base + j])
                                                          * S[group, base + j] + B[group, base + j])
                        else:
                            Y[group, row, base + j] = T.float16(A[group, row, base + j] + B[group, base + j])
    return compile_kernel(finish)


@lru_cache(None)
def scan_pack_kernel(groups, channels, padded, length, src, aligned=False, quant=None):
    fixed_scale, fixed_zp = quant if quant is not None else (1.0, 0)
    vector_tile = aligned and channels == padded and channels % 4 == 0 and length % 4 == 0

    @T.prim_func
    def scan_pack(x: T.handle, y: T.handle, scale: T.float32, zp: T.int32):
        sx = T.meta_var(T.float32(fixed_scale) if quant is not None else scale)
        zero = T.meta_var(T.int32(fixed_zp) if quant is not None else zp)
        batch = T.int32()
        X = T.match_buffer(x, (batch, groups, channels, length), src)
        Y = T.match_buffer(y, (groups, batch, length, padded), 'int8')
        for bg in T.thread_binding(batch * groups, thread='blockIdx.z'):
            for tile_c in T.thread_binding(T.ceildiv(padded, 32), thread='blockIdx.y'):
                for tile_l in T.thread_binding(T.ceildiv(length, 32), thread='blockIdx.x'):
                    tile = T.alloc_buffer((32, 36 if vector_tile else 33), 'int8', scope='shared')
                    for ty in T.thread_binding(8, thread='threadIdx.y'):
                        for tx in T.thread_binding(32, thread='threadIdx.x'):
                            b, g = bg // groups, bg % groups
                            if vector_tile:
                                row, col = ty * 4 + tx // 8, (tx % 8) * 4
                                ch, pos = tile_c * 32 + row, tile_l * 32 + col
                                if ch < channels and pos < length:
                                    values = T.alloc_local((4,), src)
                                    for v in T.vectorized(4):
                                        values[v] = X[b, g, ch, pos + v]
                                    for v in T.unroll(4):
                                        tile[row, col + v] = encode(T.float32(values[v]), sx, zero)
                                T.tvm_storage_sync('shared')
                                pos_out, ch_out = tile_l * 32 + row, tile_c * 32 + col
                                if pos_out < length and ch_out < channels:
                                    for v in T.vectorized(4):
                                        Y[g, b, pos_out, ch_out + v] = tile[col + v, row]
                            else:
                                for j in T.unroll(4):
                                    pos, ch = tile_l * 32 + tx, tile_c * 32 + ty + j * 8
                                    if pos < length:
                                        v = T.if_then_else(ch < channels, T.float32(X[b, g, ch, pos]), T.float32(0))
                                        tile[ty + j * 8, tx] = encode(v, sx, zero)
                                T.tvm_storage_sync('shared')
                                for j in T.unroll(4):
                                    pos, ch = tile_l * 32 + ty + j * 8, tile_c * 32 + tx
                                    if pos < length and ch < padded:
                                        Y[g, b, pos, ch] = tile[tx, ty + j * 8]
    return compile_kernel(scan_pack)


@lru_cache(None)
def scan_output_kernel(groups, channels, padded, length, channel_major=False, reverse=False):
    if channel_major:
        @T.prim_func
        def scan_finish(acc: T.handle, corr: T.Buffer((groups, channels), 'int32'),
                        scale: T.Buffer((groups, channels), 'float32'),
                        bias: T.Buffer((groups, channels), 'float32'), y: T.handle):
            batch = T.int32()
            A = T.match_buffer(acc, (groups, padded, batch, length), 'int32')
            Y = T.match_buffer(y, (batch, groups, channels, length), 'float16')
            for by in T.thread_binding(batch * groups, thread='blockIdx.y'):
                for bx in T.thread_binding(T.ceildiv(channels * length // 4, 256), thread='blockIdx.x'):
                    for tx in T.thread_binding(256, thread='threadIdx.x'):
                        bg = T.meta_var(batch * groups - 1 - by if reverse else by)
                        block = T.meta_var(T.ceildiv(channels * length // 4, 256) - 1 - bx if reverse else bx)
                        i = T.meta_var((block * 256 + tx) * 4)
                        if i < channels * length:
                            b, g = T.meta_var(bg // groups), T.meta_var(bg % groups)
                            ch, pos = T.meta_var(i // length), T.meta_var(i % length)
                            for j in T.vectorized(4):
                                Y[b, g, ch, pos + j] = T.float16(
                                    T.float32(A[g, ch, b, pos + j] + corr[g, ch]) * scale[g, ch] + bias[g, ch])
        return compile_kernel(scan_finish)

    vector_tile = channels >= 32 and channels % 4 == 0 and length % 4 == 0 and padded % 4 == 0

    @T.prim_func
    def scan_finish(acc: T.handle, corr: T.Buffer((groups, channels), 'int32'),
                    scale: T.Buffer((groups, channels), 'float32'),
                    bias: T.Buffer((groups, channels), 'float32'), y: T.handle):
        batch = T.int32()
        A = T.match_buffer(acc, (groups, batch, length, padded), 'int32')
        Y = T.match_buffer(y, (batch, groups, channels, length), 'float16')
        for bg in T.thread_binding(batch * groups, thread='blockIdx.z'):
            for tile_c in T.thread_binding(T.ceildiv(channels, 32), thread='blockIdx.y'):
                for tile_l in T.thread_binding(T.ceildiv(length, 32), thread='blockIdx.x'):
                    tile = T.alloc_buffer((32, 36 if vector_tile else 33), 'float16', scope='shared')
                    for ty in T.thread_binding(8, thread='threadIdx.y'):
                        for tx in T.thread_binding(32, thread='threadIdx.x'):
                            b, g = bg // groups, bg % groups
                            # Each warp covers four rows of eight aligned four-element segments.
                            if vector_tile:
                                row, col = ty * 4 + tx // 8, (tx % 8) * 4
                                pos, ch = tile_l * 32 + row, tile_c * 32 + col
                                if pos < length and ch < channels:
                                    for v in T.vectorized(4):
                                        tile[row, col + v] = T.float16(
                                            T.float32(A[g, b, pos, ch + v] + corr[g, ch + v])
                                            * scale[g, ch + v] + bias[g, ch + v])
                                T.tvm_storage_sync('shared')
                                ch_out, pos_out = tile_c * 32 + row, tile_l * 32 + col
                                if ch_out < channels and pos_out < length:
                                    for v in T.vectorized(4):
                                        Y[b, g, ch_out, pos_out + v] = tile[col + v, row]
                            else:
                                # cuBLAS writes [group, batch, length, channel]; scan consumes length-contiguous rows.
                                for j in T.unroll(4):
                                    pos, ch = tile_l * 32 + ty + j * 8, tile_c * 32 + tx
                                    if pos < length and ch < channels:
                                        tile[ty + j * 8, tx] = T.float16(
                                            T.float32(A[g, b, pos, ch] + corr[g, ch]) * scale[g, ch] + bias[g, ch])
                                T.tvm_storage_sync('shared')
                                for j in T.unroll(4):
                                    pos, ch = tile_l * 32 + tx, tile_c * 32 + ty + j * 8
                                    if pos < length and ch < channels:
                                        Y[b, g, ch, pos] = tile[tx, ty + j * 8]
    return compile_kernel(scan_finish)


@lru_cache(None)
def transpose_kernel(rows, cols, dtype):
    @T.prim_func
    def transpose(x: T.handle, y: T.handle):
        b = T.int32()
        X = T.match_buffer(x, (b, rows, cols), dtype)
        Y = T.match_buffer(y, (b, cols, rows), dtype)
        for batch in T.thread_binding(b, thread='blockIdx.z'):
            for by in T.thread_binding(T.ceildiv(rows, 32), thread='blockIdx.y'):
                for bx in T.thread_binding(T.ceildiv(cols, 32), thread='blockIdx.x'):
                    tile = T.alloc_buffer((32, 33), dtype, scope='shared')
                    for ty in T.thread_binding(8, thread='threadIdx.y'):
                        for tx in T.thread_binding(32, thread='threadIdx.x'):
                            for j in T.unroll(4):
                                r, c = by * 32 + ty + j * 8, bx * 32 + tx
                                if r < rows and c < cols:
                                    tile[ty + j * 8, tx] = X[batch, r, c]
                            T.tvm_storage_sync('shared')
                            for j in T.unroll(4):
                                r, c = by * 32 + tx, bx * 32 + ty + j * 8
                                if r < rows and c < cols:
                                    Y[batch, c, r] = tile[tx, ty + j * 8]
    return compile_kernel(transpose)


@lru_cache(None)
def depthwise_kernel(integer, shape=None):
    dtype = 'int8' if integer else 'float16'
    accum_dtype = 'int32' if integer else 'float32'

    h, w, c = shape or tuple(tvm.tirx.Var(name, 'int32') for name in ('h', 'w', 'c'))
    lanes = 4 if integer and shape and c % 4 == 0 else 1

    @T.prim_func
    def depthwise(x: T.handle, weight: T.handle, scale: T.handle, bias: T.handle, y: T.handle, zp: T.int32):
        b = T.int32()
        X = T.match_buffer(x, (b, h, w, c), dtype)
        W = T.match_buffer(weight, (3, 3, c), dtype)
        S = T.match_buffer(scale, (c,), 'float32')
        B = T.match_buffer(bias, (c,), 'float32')
        Y = T.match_buffer(y, (b, h, w, c), 'float16')
        for block in T.thread_binding(T.ceildiv(b * h * w * (c // lanes), 256), thread='blockIdx.x'):
            for lane in T.thread_binding(256, thread='threadIdx.x'):
                i = T.meta_var((block * 256 + lane) * lanes)
                if i < b * h * w * c:
                    n, row = T.meta_var(i // (h * w * c)), T.meta_var(i // (w * c) % h)
                    col, ch = T.meta_var(i // c % w), T.meta_var(i % c)
                    acc = T.alloc_local((lanes,), accum_dtype)
                    for j in T.vectorized(lanes):
                        acc[j] = T.Cast(accum_dtype, 0)
                    for ky in T.unroll(3):
                        for kx in T.unroll(3):
                            iy, ix = row + ky - 1, col + kx - 1
                            if 0 <= iy and iy < h and 0 <= ix and ix < w:
                                for j in T.vectorized(lanes):
                                    if integer:
                                        acc[j] += (T.int32(X[n, iy, ix, ch + j]) + 128 - zp) * T.int32(W[ky, kx, ch + j])
                                    else:
                                        acc[j] += T.float32(X[n, iy, ix, ch + j]) * T.float32(W[ky, kx, ch + j])
                    for j in T.vectorized(lanes):
                        Y[n, row, col, ch + j] = T.float16(T.float32(acc[j]) * S[ch + j] + B[ch + j])
    return compile_kernel(depthwise)


@lru_cache(None)
def lut_kernel(dtype):
    @T.prim_func
    def gelu_lut(x: T.handle, table: T.Buffer((1024,), 'float32'), lo: T.Buffer((), 'float32'),
                 hi: T.Buffer((), 'float32'), step: T.Buffer((), 'float32'), y: T.handle):
        n = T.int32()
        X = T.match_buffer(x, (n,), dtype)
        Y = T.match_buffer(y, (n,), dtype)
        for block in T.thread_binding(T.ceildiv(n, 256), thread='blockIdx.x'):
            for lane in T.thread_binding(256, thread='threadIdx.x'):
                i = block * 256 + lane
                if i < n:
                    value = T.float32(X[i])
                    distance = T.min(T.max(value, lo[()]), hi[()]) - lo[()]
                    ratio = T.call_pure_extern('float32', '__fdiv_rn', distance, step[()])
                    r = T.min(T.max(ratio, 0.0), 1023.0)
                    idx = T.min(T.int32(T.floor(r)), 1022)
                    frac = r - T.float32(idx)
                    # Match the two separately rounded FP32 products in the existing LUT.
                    left = T.call_pure_extern('float32', '__fmul_rn', 1.0 - frac, table[idx])
                    right = T.call_pure_extern('float32', '__fmul_rn', frac, table[idx + 1])
                    Y[i] = T.Cast(dtype, T.if_then_else(value >= hi[()], table[1023], left + right))
    return compile_kernel(gelu_lut)
