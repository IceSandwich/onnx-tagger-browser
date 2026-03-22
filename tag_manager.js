// importScripts("https://cdn.jsdelivr.net/npm/@tensorflow/tfjs/dist/tf.min.js")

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