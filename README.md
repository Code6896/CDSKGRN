# CDSKGRN

```bash
python -m pip install -r requirements.txt
python train.py --out results
```

Training defaults to CUDA with at least 4 GiB free on GPU 0, otherwise CPU. Override with `--device cpu` or `--device cuda:0`. A new output directory receives `metrics.json` and `predictions.npz`.

Run `python train.py --smoke --device cpu` for a short end-to-end check only. It uses the full dataset with a shortened training schedule.
