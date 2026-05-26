# Landmark-Detection 

```
A deep learning (ml) pipeline for large‑scale landmark recognition, built on a subset of the **Google Landmark Dataset** (GLDv2).  

> ⚠️ **Note**: The code is intended for use in a Google Colab environment with the dataset stored at `/content/images_000`.  
---

##  Overview :

Landmark recognition is a fine‑grained visual classification task. This project:
- Filters ~18k images covering ~13.5k different landmarks.
- Builds a **VGG19‑based** model (no pre‑trained weights) for training from scratch.
- Uses **batch loading**, **label encoding**, and a **custom training loop** with RMSprop.
- Aims to handle extreme class imbalance (many classes have only 1–2 samples).

---

##  Dataset :

The original dataset is the **Google Landmark Dataset v2** (GLDv2).  
A subset is created by keeping only image IDs starting with `'00'`, `'b1'`, or `'7d'`.

| Split   | # Images | # Classes |
|---------|----------|-----------|
| Training| 14,656   | 13,484    |
| Validation| 3,665   | (same)    |

> 99% of classes have ≤5 images; the most frequent class appears 88 times.

---

##  Repository Structure :
```
.
├── Landmark_Detection_1stop.ipynb   # Main notebook
├── README.md                        # This file
└── (optional) requirements.txt      # Not provided – see below
```

### Dependencies :
The notebook uses the following libraries:

- `numpy`, `pandas`
- `opencv-python` (cv2)
- `matplotlib`
- `scikit‑learn`
- `tensorflow` / `keras`
- `PIL`

Install with:
```bash
pip install numpy pandas opencv-python matplotlib scikit-learn tensorflow pillow
```

##  How to Run :

1. Download the notebook and place it in a Google Colab environment.
2. Upload a subset of the Google Landmark Dataset to `/content/images_000` with the correct nested folder structure.
3. Run all cells sequentially.

> If you want to train on a different dataset, adjust the `base_path` variable and the image loading logic in `get_image_from_number()`.
