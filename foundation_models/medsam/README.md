# MedSAM + TRACE

Based on [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM) (see [`LICENSE`](LICENSE)). Main files for TRACE:

| File | Content |
|---|---|
| `train_one_gpu.py` | training of MedSAM and MedSAM + TRACE |
| `test_ref_finetune.py` | evaluation on the test slices |
| `My_utils.py` | datasets with a reference slice, baseline MedSAM, TRACE module |
| `vit_seg_configs.py` | model configuration |

See the [main README](../../README.md) for installation and commands.

## Citation

```
@article{MedSAM,
  title={Segment Anything in Medical Images},
  author={Ma, Jun and He, Yuting and Li, Feifei and Han, Lin and You, Chenyu and Wang, Bo},
  journal={Nature Communications},
  volume={15},
  pages={654},
  year={2024}
}
```
