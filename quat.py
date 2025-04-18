import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

model_fp32 = 'models/slim.onnx'
model_quant = 'models/dynamic_quat.onnx'
quantized_model = quantize_dynamic(model_fp32, model_quant, weight_type=QuantType.QUInt8, nodes_to_exclude=[])