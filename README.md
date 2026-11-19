# Classifying a spoken digit from a short recording

Each clip becomes a 300-number vector at the default setting. The extractor computes 20 MFCCs, their first and second differences, then summarizes each coefficient by its mean, standard deviation and three quartiles. A scaler and a linear SVM take that vector as input. The smaller fixed-width input is convenient for a microphone demo, although pooling discards the order of frames. [Feature extraction](features.py) · [Training](train.py)

On the supplied FSDD split, the classifier got 294 of 300 held-out recordings right. All ten digits had 30 test clips each. It missed two recordings of “two” and one each of “one”, “three”, “six” and “eight”. Five-fold cross-validation on the 2,700 training recordings averaged 97.0% accuracy. [Run record, confusion matrix and source checksums](evidence/fsdd-reference.json)

## Train and check a model

From the repository root in an activated Python 3.11 environment:

```bash
python -m pip install -r requirements.txt
python train.py --out_dir artifacts
python eval.py --artifacts artifacts
python infer.py --model artifacts/model.joblib --wav path/to/digit.wav
```

For the local microphone and upload interface, run `python app.py --model artifacts/model.joblib` after training. The WAV command and the interface use the same mono conversion, resampling and feature extraction path. The UI timer includes loading the model and extracting features.

Training downloads the provided clips, cross-validates on the training split and evaluates the final fit on the test split. The upstream dataset card lists 2,700 training clips and 300 test clips. The evaluation does not test whether the speakers in the two sets are distinct. [FSDD dataset card](https://huggingface.co/datasets/mteb/free-spoken-digit-dataset/blob/c34455c99604d35cb8d27328c267be1478efc903/README.md)

The training run writes `model.joblib`, test features and labels, and `results.json` with cross-validation and test metrics. Re-running `eval.py` loads that saved model and the same test features. Only load model files from a trusted source.

To reproduce the recorded run from downloaded Parquet shards, add `--dataset_dir path/to/shards` to the training command. The file hashes are in the run record. Three audio input regressions can also be run with `python -m unittest -v test_audio_inputs`, covering short recordings, stereo input and non-default feature counts.

## LLM Collaboration (what I recorded)
1. Draft repo plan and file skeletons.
2. Ask LLM for MFCC pooling choices + latency trade-offs.
3. Code templates for HF datasets + Gradio mic.
4. Debug feature dimensions, add CV, and write results to JSON.
5. Brainstorm quick robustness checks (noise, shifts).

[Design prompts](DEVLOG_PROMPTS.md)

**Author:** Vedant Thaker
