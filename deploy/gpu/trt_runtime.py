"""TensorRT 8.5 static-shape inference using the CUDA Runtime API.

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
        self.buffers = []
        self.pointers = []
        self.inputs = []
        try:
            for index in range(self.engine.num_bindings):
                shape = tuple(self.engine.get_binding_shape(index))
                if any(size <= 0 for size in shape):
                    raise ValueError('Export a static-shape ONNX model for this runtime')
                array = np.empty(shape, dtype=trt.nptype(self.engine.get_binding_dtype(index)))
                pointer = ctypes.c_void_p()
                self._check(self.cuda.cudaMalloc(ctypes.byref(pointer), array.nbytes))
                self.buffers.append(array)
                self.pointers.append(pointer.value)
                if self.engine.binding_is_input(index):
                    self.inputs.append(index)
            if len(self.inputs) != 1:
                raise ValueError('Expected one image input')
        except Exception:
            self.close()
            raise

    @staticmethod
    def _check(code):
        if code != 0:
            raise RuntimeError('CUDA Runtime error {}'.format(code))

    def __call__(self, tensor):
        index = self.inputs[0]
        target = self.buffers[index]
        if tensor.shape != target.shape:
            raise ValueError('Input shape {} does not match {}'.format(tensor.shape, target.shape))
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
            self.cuda.cudaFree(pointer)
        self.pointers = []
        if getattr(self, 'stream', None) and self.stream.value:
            self.cuda.cudaStreamDestroy(self.stream)
            self.stream = ctypes.c_void_p()


def build_engine(onnx_path, engine_path, fp16=True):
    """Engines must be built on the target Jetson/TensorRT version."""
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024 * 1024 * 1024)
    if fp16:
        if not builder.platform_has_fast_fp16:
            raise RuntimeError('This GPU does not provide fast FP16')
        config.set_flag(trt.BuilderFlag.FP16)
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
