import onnxruntime
import numpy as np
import pandas as pd
import argparse
import os
from PIL import Image
import time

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

def is_image_file(filename):
	"""
	判断文件是否为常见图片文件格式。
	"""
	IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tiff', '.webp')
	return filename.lower().endswith(IMAGE_EXTENSIONS)

def main(args):
	if not os.path.isdir(args.dataset):
		print(f"提供的路径无效：{args.dataset}")
		return
	
	# 去掉表头，假设表头的第一行已经包含在文件的第一行中
	df = pd.read_csv(args.tags)

	# 提取列名为 'name' 的列，假设 'name' 是表头的一部分
	tags = df["name"].values  # 假设 'name' 列是第一列
	print('Loaded tags: ', len(tags))
	
	# Use inference session to get input shape.
	session = onnxruntime.InferenceSession(args.model)
	input_name = session.get_inputs()[0].name
	(_, height, width, _) = session.get_inputs()[0].shape
	print('Input shape(hxw): ', height, width)

	for filename in os.listdir(args.dataset):
		filepath = os.path.join(args.dataset, filename)

		if os.path.isfile(filepath) and is_image_file(filename):
			try:
				input_tensor = preprocess(filepath, width, height)
				start = time.perf_counter()
				output = session.run([], {input_name: np.expand_dims(input_tensor, axis=0)})[0]
				duration = (time.perf_counter() - start)

				result_text = ', '.join([ x.replace('_', ' ') for x in decode(output.squeeze(), tags, 0.2)])

				# 生成 .txt 文件路径
				base_name = os.path.splitext(filename)[0]
				txt_path = os.path.join(args.dataset, f"{base_name}.txt")

				# 写入结果文本
				with open(txt_path, 'w', encoding='utf-8') as f:
					f.write(result_text)
				
				print(f"处理完成({duration}s)：{filename} -> {txt_path}")

			except Exception as e:
				print(f"处理失败：{filename}，错误：{e}")

if __name__ == '__main__':
	parser = argparse.ArgumentParser(description="处理文件夹内的所有图片，输出结果到文本文件。")
	parser.add_argument('--dataset', type=str, help='图片所在的文件夹路径')
	parser.add_argument('--model', type=str, default="models/slim.onnx", help='预训练模型的路径')
	parser.add_argument("--tags", type=str, default="assets/selected_tags.csv", help="标签文件")
	args = parser.parse_args()

	main(args)
