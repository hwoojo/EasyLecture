"""TensorRT 8.5 static/dynamic inference using the CUDA Runtime API.

Compatible with the Python 3.8 bindings shipped with JetPack 5.
"""
import ctypes
import ctypes.util
from pathlib import Path

import numpy as np
import tensorrt as trt


class TensorRTModel:
    def __init__(self, engine_path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError('TensorRT could not deserialize the engine')
        self.context = self.engine.create_execution_context()
        self.cuda = ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.11.0')
        self.cuda.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.cuda.cudaFree.argtypes = [ctypes.c_void_p]
        self.cuda.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.cuda.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.cuda.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.cuda.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                             ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        self.stream = ctypes.c_void_p()
        self._check(self.cuda.cudaStreamCreate(ctypes.byref(self.stream)))
        self.current_shape = None
        self.buffers = [None] * self.engine.num_bindings
        self.pointers = [None] * self.engine.num_bindings
        self.capacity = [0] * self.engine.num_bindings
        self.storage = [None] * self.engine.num_bindings
        self.inputs = [index for index in range(self.engine.num_bindings)
                       if self.engine.binding_is_input(index)]
        try:
            if len(self.inputs) != 1:
                raise ValueError('Expected one image input')
            self.input_shape = tuple(self.engine.get_binding_shape(self.inputs[0]))
            self.dynamic = any(size <= 0 for size in self.input_shape)
            self.profile = self.engine.get_profile_shape(0, self.inputs[0]) if self.dynamic else None
            if not self.dynamic:
                self._prepare(self.input_shape)
        except Exception:
            self.close()
            raise

    def supports(self, shape):
        if not self.dynamic:
            return tuple(shape) == self.input_shape
        minimum, _, maximum = self.profile
        return len(shape) == len(minimum) and all(low <= size <= high for size, low, high
                                                in zip(shape, minimum, maximum))

    def _prepare(self, shape):
        shape = tuple(shape)
        if self.current_shape == shape:
            return
        if not self.supports(shape):
            raise ValueError('Input shape is outside the engine profile')
        if self.dynamic and not self.context.set_binding_shape(self.inputs[0], tuple(shape)):
            raise ValueError('TensorRT rejected the input shape')
        for index in range(self.engine.num_bindings):
            binding_shape = tuple(self.context.get_binding_shape(index))
            if any(size <= 0 for size in binding_shape):
                raise ValueError('An output shape could not be resolved')
            dtype = trt.nptype(self.engine.get_binding_dtype(index))
            count = int(np.prod(binding_shape))
            size = count * np.dtype(dtype).itemsize
            if size > self.capacity[index]:
                pointer = ctypes.c_void_p()
                self._check(self.cuda.cudaMalloc(ctypes.byref(pointer), size))
                if self.pointers[index] is not None:
                    self._check(self.cuda.cudaFree(self.pointers[index]))
                self.pointers[index] = pointer.value
                self.capacity[index] = size
                self.storage[index] = np.empty(count, dtype=dtype)
            self.buffers[index] = self.storage[index][:count].reshape(binding_shape)
        self.current_shape = shape

    @staticmethod
    def _check(code):
        if code != 0:
            raise RuntimeError('CUDA Runtime error {}'.format(code))

    def __call__(self, tensor):
        index = self.inputs[0]
        self._prepare(tensor.shape)
        target = self.buffers[index]
        np.copyto(target, tensor, casting='same_kind')
        self._check(self.cuda.cudaMemcpyAsync(self.pointers[index], target.ctypes.data,
                                              target.nbytes, 1, self.stream))
        if not self.context.execute_async_v2(self.pointers, self.stream.value):
            raise RuntimeError('TensorRT execution failed')
        outputs = []
        for index, array in enumerate(self.buffers):
            if index in self.inputs:
                continue
            self._check(self.cuda.cudaMemcpyAsync(array.ctypes.data, self.pointers[index],
                                                  array.nbytes, 2, self.stream))
            outputs.append(array)
        self._check(self.cuda.cudaStreamSynchronize(self.stream))
        return [array.copy() for array in outputs]

    def close(self):
        for pointer in getattr(self, 'pointers', []):
            if pointer is not None:
                self.cuda.cudaFree(pointer)
        self.pointers = []
        if getattr(self, 'stream', None) and self.stream.value:
            self.cuda.cudaStreamDestroy(self.stream)
            self.stream = ctypes.c_void_p()


def build_engine(onnx_path, engine_path, fp16=True, profile=None, ctc=False):
    """Engines must be built on the target Jetson/TensorRT version."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if ctc:
        probabilities = network.get_output(0)
        top = network.add_topk(probabilities, trt.TopKOperation.MAX, 1, 1 << 2)
        if top is None:
            raise RuntimeError('TensorRT could not add CTC top-1 reduction')
        network.unmark_output(probabilities)
        for index, name in enumerate(('ctc_scores', 'ctc_indices')):
            tensor = top.get_output(index)
            tensor.name = name
            network.mark_output(tensor)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024 * 1024 * 1024)
    if profile is not None:
        shape_profile = builder.create_optimization_profile()
        shape_profile.set_shape(network.get_input(0).name, *profile)
        config.add_optimization_profile(shape_profile)
    if fp16:
        if not builder.platform_has_fast_fp16:
            raise RuntimeError('This GPU does not provide fast FP16')
        config.set_flag(trt.BuilderFlag.FP16)
    else:
        config.clear_flag(trt.BuilderFlag.TF32)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError('TensorRT engine build failed')
    destination = Path(engine_path)
    temporary = destination.with_suffix(destination.suffix + '.tmp')
    temporary.write_bytes(bytes(engine))
    temporary.replace(destination)


def device_signature():
    """Record the CUDA runtime and GPU architecture used for engine compatibility."""
    cuda = ctypes.CDLL(ctypes.util.find_library('cudart') or 'libcudart.so.11.0')
    major = ctypes.c_int()
    minor = ctypes.c_int()
    version = ctypes.c_int()
    TensorRTModel._check(cuda.cudaDeviceGetAttribute(ctypes.byref(major), 75, 0))
    TensorRTModel._check(cuda.cudaDeviceGetAttribute(ctypes.byref(minor), 76, 0))
    TensorRTModel._check(cuda.cudaRuntimeGetVersion(ctypes.byref(version)))
    return dict(compute_capability='{}.{}'.format(major.value, minor.value),
                cuda_runtime=version.value)
