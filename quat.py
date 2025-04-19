import onnxruntime
import onnxruntime.quantization as quat
from PIL import Image
import numpy as np
import os
import time
from tqdm import tqdm
import pandas as pd

model_fp32 = 'models/slim.onnx'
tag_filename = 'assets/selected_tags.csv'

def preprocess(filename: str, target_width: int, target_height: int):
	# 打开图像
	image = Image.open(filename)
	
	# 获取图像的原始宽度和高度
	original_width, original_height = image.size
	
	# 计算目标尺寸的宽高比
	target_ratio = target_width / target_height
	
	# 计算原始图像的宽高比
	image_ratio = original_width / original_height
	
	# 根据宽高比调整图像的缩放比例
	if image_ratio > target_ratio:
		new_width = target_width
		new_height = int(target_width / image_ratio)
	else:
		new_height = target_height
		new_width = int(target_height * image_ratio)
	
	# 缩放图像
	image = image.resize((new_width, new_height), Image.BICUBIC)
	
	# 创建一个白色背景的新图像
	new_image = Image.new("RGB", (target_width, target_height), (255, 255, 255))
	
	# 计算填充的位置，将缩放后的图像粘贴到新图像的中心
	paste_x = (target_width - new_width) // 2
	paste_y = (target_height - new_height) // 2
	new_image.paste(image, (paste_x, paste_y))
	
	# Convert to numpy array
	image_array = np.asarray(new_image, dtype=np.float32)

	# Convert PIL-native RGB to BGR
	image_array = image_array[:, :, ::-1]

	return image_array

def decode(output: np.ndarray, tags: list[str], thresh = 0.3485) -> list[str]:
	assert output.shape[0] == len(tags)

	idx = output.argsort()[::-1]

	idx = idx[output[idx] > thresh]

	return [tags[i] for i in idx]

class DatasetReader(quat.CalibrationDataReader):
	def __init__(self, folder: str):
		self.image_folder = folder
		self.enum_data = None

		# Use inference session to get input shape.
		session = onnxruntime.InferenceSession(model_fp32, None)
		(_, self.height, self.width, _) = session.get_inputs()[0].shape
		print('Input shape(hxw): ', self.height, self.width)

		# Convert image to input data
		self.filename_list = [x for x in os.listdir(folder) if not x.endswith('.txt')]
		self.nhwc_data_list = [
			np.expand_dims(preprocess(os.path.join(folder, x), self.width, self.height), axis=0) for x in self.filename_list
		]
		self.label_list = [
			self.read_label(os.path.join(folder, os.path.splitext(x)[0] + ".txt")) for x in self.filename_list
		]
		self.input_name = session.get_inputs()[0].name
		self.datasize = len(self.nhwc_data_list)
		print('Dataset size: ', self.datasize)
		print("Input node name: ", self.input_name)

		# 去掉表头，假设表头的第一行已经包含在文件的第一行中
		df = pd.read_csv(tag_filename)

		# 提取列名为 'name' 的列，假设 'name' 是表头的一部分
		self.tags = df["name"].values  # 假设 'name' 列是第一列
		print('Loaded tags: ', len(self.tags))

	def read_label(self, filename: str):
		with open(filename, 'r', encoding='utf-8') as f:
			return [x.strip() for x in f.readlines()]

	def get_next(self):
		if self.enum_data is None:
			self.enum_data = iter(
				[{self.input_name: nhwc_data} for nhwc_data in self.nhwc_data_list]
			)
		return next(self.enum_data, None)

	def rewind(self):
		self.enum_data = None

	def __len__(self):
		return self.datasize
	
	def GetWidth(self):
		return self.width
	def GetHeight(self):
		return self.height
	def GetItem(self, idx) -> tuple[np.ndarray, list[str]]:
		return self.nhwc_data_list[idx], self.label_list[idx]
	
	def Decode(self, data: np.ndarray):
		return decode(data.squeeze(), self.tags)

def benchmark(model_path: str, dr: DatasetReader):
	session = onnxruntime.InferenceSession(model_path)
	input_name = session.get_inputs()[0].name

	# Warming up
	input_data = np.zeros((1, dr.GetHeight(), dr.GetWidth(), 3), np.float32)
	_ = session.run([], {input_name: input_data})

	accuracy_total = 0
	time_total = 0
	for i in tqdm(range(len(dr))):
		nhwc_data, label = dr.GetItem(i)

		start = time.perf_counter()
		output = session.run([], {input_name: nhwc_data})[0]
		duration = (time.perf_counter() - start) * 1000
		time_total += duration

		target_label = dr.Decode(output)

		accuracy = sum([1 for lbl in target_label if lbl in label]) / len(target_label)
		accuracy_total += accuracy

	print(f"Accuracy: {accuracy_total / len(dr):.2f}")
	print(f"Avg time: {time_total / len(dr):.2f}ms")

def dynamic_quantization():
	model_quant = 'models/dynamic_quat.onnx'
	quat.quantize_dynamic(
		model_fp32, 
		model_quant, 
		weight_type=quat.QuantType.QUInt8, 
		nodes_to_exclude=[]
	)


dr = DatasetReader(R"D:\GITHUB\SW-CV-ModelZoo\danbooru2022\package")
def static_quantization():
	model_quant = 'models/static_quat_qdqci8.onnx'
	quat.quantize_static(
		model_fp32, 
		model_quant, 
		dr, 
		quat.QuantFormat.QDQ,
		per_channel=True,
		weight_type=quat.QuantType.QInt8
	)

if __name__ == '__main__':
	# static_quantization()
	print("==== Sim quat ====")
	benchmark("models/slim.onnx", dr)