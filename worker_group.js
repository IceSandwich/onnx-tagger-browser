class WorkerGroup {
	constructor(script_filename, count, initData, initCallback) {
		this.count = count;
		this.initCallback = initCallback;
		this.workers = [];
		this.workerIsWorking = [];
		this.workerDoneCallback = [];
		this.initTimes = [];
		for (let i = 0; i < this.count; ++i) {
			const worker = new Worker(script_filename);
			worker.postMessage({
				type: 'init',
				data: initData,
				worker_id: i,
			});
			let that = this;
			worker.onmessage = (e) => {
				const {type, data, time, worker_id} = e.data;
		
				switch (type) {
					case 'init':
						that.initTimes.push(time);
						if (that.initTimes.length === that.count && that.initCallback!== null) {
							that.initCallback(that.initTimes);
						}
						break;
					case 'infer':
						that.workerDoneCallback[worker_id](e.data);
						that.workerIsWorking[worker_id] = false;
						that.workerDoneCallback[worker_id] = null;
						break;
				}
			}
			this.workers.push(worker);
			this.workerIsWorking.push(false);
			this.workerDoneCallback.push(null);
		}

	}

	AddInferTask(data, callback) {
		for (let i = 0; i < this.count; ++i) {
			if (!this.workerIsWorking[i]) {
				this.workerIsWorking[i] = true;
				this.workerDoneCallback[i] = callback;
				this.workers[i].postMessage({
					type: 'infer',
					data: data,
				});
				return;
			}
		}
		console.error("no empty slot");
	}
}