import onnx
import numpy as np

# 加载原始 ONNX 模型
model = onnx.load(R"models\slim.onnx")

# 遍历模型的每一层
for tensor in model.graph.initializer:
    # 如果权重是 float32 类型
    if tensor.data_type == onnx.TensorProto.FLOAT:
        # 将权重数据从 float32 转换为 float16
        tensor.raw_data = np.array(onnx.numpy_helper.to_array(tensor), dtype=np.float16).tobytes()
        tensor.data_type = onnx.TensorProto.FLOAT16

# 保存转换后的模型
onnx.save(model, R"models\slim_float16.onnx")