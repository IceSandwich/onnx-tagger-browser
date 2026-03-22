class WorkerGroup {
	constructor(workerUrl, poolSize) {
		this.workerUrl = workerUrl;
		this.poolSize = poolSize;

		this.workers = [];
		this.workerData = [];
		this.taskQueue = [];

		const that = this;
		for (let i = 0; i < poolSize; i++) {
			const worker = new Worker(workerUrl);
			const workerId = i;
			worker.onmessage = (e) => that.handleOnMessage(that, workerId, e);
			this.workers.push(worker);
			this.workerData.push(null);
		}
	}

	GetPoolSize() {
		return this.poolSize;
	}

	Init(initData, callback) {
		this.initCallback = callback;
		this.workers.forEach((worker) => {
			worker.postMessage({
				type: 'init',
				data: initData
			})
		})
	}

	handleOnMessage(wg, idx, e) {
		const {type, data, time} = e.data;
		switch (type) {
			case 'init':
				wg.initCallback(time);
				break;
			case 'infer':
				console.log(`Got infer ${idx}`, wg.workerData[idx]);
				wg.workerData[idx].resolve(e.data);
				wg.workerData[idx] = null;
				wg._next();
				break;
		}
	}

	AddInferTask(data) {
		console.log("Got task");
		return new Promise((resolve) => {
			this.taskQueue.push({ 
				msg: {
					type: 'infer',
					data: data
				},
				resolve: resolve
			});
			this._next();
		});
	}

	getFreeWorker() {
		for (var i = 0; i < this.workerData.length; i++) {
			if (this.workerData[i] === null) {
				return i;
			}
		}
		return -1;
	}

	_next() {
		const freeWorker = this.getFreeWorker();
		if (this.taskQueue.length === 0 || freeWorker === -1) return;

		const task = this.taskQueue.shift();
		this.workerData[freeWorker] = task;
		console.log("Send task");
		this.workers[freeWorker].postMessage(task.msg);
	}

	Destroy() {
		for (const worker of this.workers) {
			worker.terminate();
		}
		this.workers = [];
		this.freeWorkers = [];
		this.taskQueue = [];
	}
}
