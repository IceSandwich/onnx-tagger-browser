async function NewTensorFromImageURL(imageURL, targetWidth, targetHeight) {
	const img = new Image();
	// 当图像加载完成时执行
	const floatArray = await new Promise((resolve, reject) => {
		img.onload = function () {
			// 动态创建 canvas 元素
			const cacheCanvas = document.createElement('canvas');
			const ctx = cacheCanvas.getContext('2d');

			// 设置 canvas 尺寸为图像的尺寸
			const imgWidth = img.width;
			const imgHeight = img.height;
			cacheCanvas.width = targetWidth;
			cacheCanvas.height = targetHeight;

			// 计算图像的宽高比
			const imgRatio = imgWidth / imgHeight;
			const targetRatio = targetWidth / targetHeight;

			let scaleWidth, scaleHeight, offsetX = 0, offsetY = 0;

			if (imgRatio > targetRatio) {
				// 图像比目标宽，按宽度缩放，垂直居中
				scaleWidth = targetWidth;
				scaleHeight = targetWidth / imgRatio;
				offsetY = (targetHeight - scaleHeight) / 2; // 上下填充
			} else {
				// 图像比目标高，按高度缩放，水平居中
				scaleHeight = targetHeight;
				scaleWidth = targetHeight * imgRatio;
				offsetX = (targetWidth - scaleWidth) / 2; // 左右填充
			}

			// 填充背景色（白色）
			ctx.fillStyle = 'white';
			ctx.fillRect(0, 0, targetWidth, targetHeight);

			// 将图像绘制到 canvas 上，并根据计算好的缩放和偏移来确保 letterbox
			ctx.drawImage(img, 0, 0, imgWidth, imgHeight, offsetX, offsetY, scaleWidth, scaleHeight);

			// 获取图像的像素数据
			const imageData = ctx.getImageData(0, 0, targetWidth, targetHeight);

			// 获取像素数据的数组 (每个像素有4个值：R, G, B, A)
			const data = imageData.data;

			// 创建一个 Float32Array 来存储 RGB 数据
			const floatArray = new Float32Array(targetWidth * targetHeight * 3); // 每个像素3个值 (R, G, B)

			// 遍历像素数据并转换为 float 类型的 RGB 数据
			let index = 0;
			for (let i = 0; i < data.length; i += 4) {
				const r = data[i];
				const g = data[i + 1];
				const b = data[i + 2];

				// 将 BGR 值存储到 Float32Array 中
				floatArray[index++] = b;
				floatArray[index++] = g;
				floatArray[index++] = r;
			}

			// 输出 Float32Array 内容
			// console.log(floatArray);
			resolve(floatArray);
		};
		img.src = imageURL;
	});

	return floatArray;
}