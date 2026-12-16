# MedSAM2 + TRACE

Based on [bowang-lab/MedSAM2](https://github.com/bowang-lab/MedSAM2) (see [`LICENSE`](LICENSE)). Main files for TRACE:

| File | Content |
|---|---|
| `train_medsam2_2d.py` | training of MedSAM2 and MedSAM2 + TRACE |
| `test_medsam2_2d.py` | evaluation on the test slices |
| `training/dataset/medsam2_2d_dataset.py` | dataset with a reference slice |
| `training/model/trace.py`, `training/model/medsam2_with_trace.py` | TRACE module and its combination with MedSAM2 |
| `_prompt_util2.py` | prompt encoding with or without a box |

See the [main README](../../README.md) for installation and [`README_TRAINING.md`](README_TRAINING.md) for commands.

## Citation

```
@article{MedSAM2,
    title={MedSAM2: Segment Anything in 3D Medical Images and Videos},
    author={Ma, Jun and Yang, Zongxin and Kim, Sumin and Chen, Bihui and Baharoon, Mohammed and Fallahpour, Adibvafa and Asakereh, Reza and Lyu, Hongwei and Wang, Bo},
    journal={arXiv preprint arXiv:2504.03600},
    year={2025}
}

@inproceedings{SAM2,
title={{SAM} 2: Segment Anything in Images and Videos},
    author={Nikhila Ravi and Valentin Gabeur and Yuan-Ting Hu and Ronghang Hu and Chaitanya Ryali and Tengyu Ma and Haitham Khedr and Roman R{\"a}dle and Chloe Rolland and Laura Gustafson and Eric Mintun and Junting Pan and Kalyan Vasudev Alwala and Nicolas Carion and Chao-Yuan Wu and Ross Girshick and Piotr Dollar and Christoph Feichtenhofer},
    booktitle={International Conference on Learning Representations},
    year={2025}
}

@article{xiong2024efficienttam,
    title={Efficient Track Anything},
    author={Yunyang Xiong, Chong Zhou, Xiaoyu Xiang, Lemeng Wu, Chenchen Zhu, Zechun Liu, Saksham Suri, Balakrishnan Varadarajan, Ramya Akula, Forrest Iandola, Raghuraman Krishnamoorthi, Bilge Soran, Vikas Chandra},
    journal={preprint arXiv:2411.18933},
    year={2024}
}
```
