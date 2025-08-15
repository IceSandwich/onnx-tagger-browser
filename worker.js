importScripts("https://cdn.jsdelivr.net/npm/@tensorflow/tfjs/dist/tf.min.js")
// importScripts("https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-tflite@0.0.1-alpha.6/dist/tf-tflite.min.js")
importScripts("https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.js")
// ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@dev/dist/';
// ort.env.logLevel = 'verbose';
// ort.env.trace = true;
// ort.env.wasm.proxy = true;

class TagManager {
	constructor(tag_filename) {
		this.tag_filename = tag_filename;
	}

	async LoadTags() {
		const tagDataset = tf.data.csv(this.tag_filename, {
			hasHeader: true,
		})
		this.tagDataset = await tagDataset.toArray();
		console.log(`Loaded ${this.tagDataset.length} tags.`);
	}

	GetTopKClasses(values, topK) {
		const valuesAndIndices = [];
		for (let i = 0; i < values.length; i++) {
			valuesAndIndices.push({ value: values[i], index: i });
		}
		valuesAndIndices.sort((a, b) => {
			return b.value - a.value;
		});
		const topkValues = new Float32Array(topK);
		const topkIndices = new Int32Array(topK);
		for (let i = 0; i < topK; i++) {
			topkValues[i] = valuesAndIndices[i].value;
			topkIndices[i] = valuesAndIndices[i].index;
		}

		const topClassesAndProbs = [];
		for (let i = 0; i < topkIndices.length; i++) {
			topClassesAndProbs.push({
				className: this.tagDataset[topkIndices[i]].name,
				probability: topkValues[i]
			})
		}
		return topClassesAndProbs;
	}

	GetOverThresh(values, thresh = 0.3485) {
		const valuesAndIndices = [];
		for (let i = 0; i < values.length; i++) {
			valuesAndIndices.push({ value: values[i], index: i });
		}
		valuesAndIndices.sort((a, b) => {
			return b.value - a.value;
		});

		const ret = [];
		valuesAndIndices.forEach(item => {
			if (item.value < thresh) return;
			ret.push({
				tag: this.tagDataset[item.index].name,
				prob: item.value
			})
		})

		return ret;
	}
}

class ONNXModel {
	constructor(model_path, input_shape, output_shape, opts = {}) {
		this.model_path = model_path;
		this.input_shape = input_shape;
		this.output_shape = output_shape;

		// ort.env.wasm.numThreads = 4;
		if (opts.wasmPaths) {
			console.info(`Set wasm path: ${opts.wasmPaths}`)
			ort.env.wasm.wasmPaths = opts.wasmPaths;
		}
		this.opt = {
			executionProviders: [{
				name: "wasm",
				preferredLayout: "NHWC"
			}],
			graphOptimizationLevel: 'all',
			// enableProfiling: true,
			// enableMemPattern: false,
			// enableCpuMemArena: false,        
			// extra: {
			// 	session: {
			// 		disable_prepacking: "1",
			// 		use_device_allocator_for_initializers: "1",
			// 		use_ort_model_bytes_directly: "1",
			// 		use_ort_model_bytes_for_initializers: "1",
			// 		disable_cpu_ep_fallback: "0",
			// 	}
			// },
			// freeDimensionOverrides: { batch_size: 1, },
		};

		console.log("Using onnx runtime.");
	}

	async LoadModel(shouldWarmup) {
		console.error("Model loading...");
		let ret = {
			loadDuration: null,
			warmupDuration: null
		}

		let startTime = performance.now();
		const session = await ort.InferenceSession.create(this.model_path, this.opt);
		let endTime = performance.now();
		ret.loadDuration = endTime - startTime;

		this.session = session;
		console.log("Loaded model done.");

		if (shouldWarmup) {
			console.log("Warm up...");
			startTime = performance.now();
			const inputData = new Float32Array(this.input_shape[0] * this.input_shape[1] * this.input_shape[2] * this.input_shape[3]);
			await this.Predict(inputData);
			endTime = performance.now();
			ret.warmupDuration = endTime - startTime;
		}

		return ret;
	}

	async Predict(inputData) {
		const tensor = new ort.Tensor('float32', inputData, this.input_shape);
		let feeds = {}
		feeds[model.session.inputNames[0]] = tensor

		// let startTime = performance.now();
		const output = await this.session.run(feeds);
		// let endTime = performance.now();
		// let duration = endTime - startTime;
		// console.log(`模型执行耗时: ${duration} 毫秒`);

		// console.log("Got: ", output);

		return output.predictions_sigmoid.cpuData;
	}

}

let model = null;
let tags = null;
let workerId = null;

// 模型加载逻辑
let initPromise = null;

function PostMessage(type, data, time) {
	self.postMessage({
		type: type,
		data: data,
		time: time,
		worker_id: workerId
	})
}

self.onmessage = async (e) => {
	const {type, data, worker_id} = e.data;

	if (type === 'init') {
		workerId = worker_id;
		model = new ONNXModel(data.model, data.input_shape, data.output_shape, data.model_opts);
		tags = new TagManager(data.tag_filename);
		initPromise = Promise.all([model.LoadModel(true), tags.LoadTags()]).then((values) => {
			console.log('[Worker] 模型已加载');
		
			PostMessage('init', null, values[0]);
		})
	}

	if (type === 'infer') {
		console.log(`[Worker] 开始推理`);
		// 确保模型已加载
		await initPromise;

		let startTime = performance.now();
		const pred = await model.Predict(data);
		let endTime = performance.now();
		let duration = endTime - startTime;
		console.log(`[Worker] 模型推理耗时: ${duration} 毫秒`);

		let ret = tags.GetOverThresh(pred);
		PostMessage('infer', ret, duration);
	}
}
